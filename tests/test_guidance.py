import unittest
from pathlib import Path

import numpy as np

from src.common import guidance as gd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["재활용-종이", "재활용-종이팩", "재활용-종이컵", "재활용-캔", "재활용-유리병", "재활용-페트",
           "재활용-플라스틱", "재활용-비닐", "일반쓰레기-종이", "일반쓰레기-종이컵", "일반쓰레기-캔",
           "일반쓰레기-유리병", "일반쓰레기-페트", "일반쓰레기-플라스틱", "일반쓰레기-비닐",
           "별도배출-스티로폼", "별도배출-건전지"]
I = {c: i for i, c in enumerate(CLASSES)}


def probs(rows):
    """rows: [(클래스, 확률)] 한 개씩 → p17(나머지 균등), pv(판정 합)."""
    p17 = np.full((len(rows), len(CLASSES)), 0.0)
    for r, (c, p) in enumerate(rows):
        p17[r] = (1 - p) / (len(CLASSES) - 1)
        p17[r, I[c]] = p
    c2v = np.array([gd.VERDICTS.index(c.split("-")[0]) for c in CLASSES])
    pv = np.stack([p17[:, c2v == v].sum(1) for v in range(3)], 1)
    return p17, pv


class GuidanceTest(unittest.TestCase):
    def setUp(self):
        self.cfg = gd.load_guidance(ROOT / "configs" / "guidance_v1.json")

    def test_config_classes_match_labels(self):
        import json
        classes = json.loads((ROOT / "configs" / "labels_71385.json").read_text(encoding="utf-8"))["classes"]
        self.assertEqual(classes, CLASSES)
        items = {c.split("-", 1)[1] for c in classes if c.startswith("일반쓰레기")}
        self.assertTrue(set(self.cfg["fixable_items"]) <= items)

    def test_tiers(self):
        t = dict(zip(CLASSES, gd.class_tiers(CLASSES, self.cfg)))
        self.assertEqual(t["재활용-페트"], "재활용")
        self.assertEqual(t["일반쓰레기-페트"], "손질 후 재활용")
        self.assertEqual(t["일반쓰레기-종이컵"], "손질 후 재활용")
        self.assertEqual(t["일반쓰레기-종이"], "일반쓰레기")
        self.assertEqual(t["일반쓰레기-비닐"], "일반쓰레기")
        self.assertEqual(t["별도배출-건전지"], "별도배출")
        for c, tier in t.items():
            self.assertIn("{item}", self.cfg["tiers"][tier])
            self.assertIn(c.split("-", 1)[1], gd.guidance_text(c, tier, self.cfg))

    def test_predicted_item_within_verdict(self):
        # 17종 최고는 일반쓰레기-페트(0.4)지만 판정 합은 재활용이 크다 → 재활용 중 최고 품목
        p17 = np.zeros((1, 17)); p17[0, I["일반쓰레기-페트"]] = 0.4
        p17[0, I["재활용-페트"]] = 0.35; p17[0, I["재활용-캔"]] = 0.25
        c2v = np.array([gd.VERDICTS.index(c.split("-")[0]) for c in CLASSES])
        pv = np.stack([p17[:, c2v == v].sum(1) for v in range(3)], 1)
        pred, shown = gd.predict_guidance(p17, pv, CLASSES)
        self.assertEqual(CLASSES[pred[0]], "재활용-페트")
        self.assertTrue(shown[0])

    def test_metrics_split_state_gap_and_severe(self):
        rows = [("재활용-페트", 0.9),    # 실제 일반-페트 → 같은 품목 재활용: 상태 차이
                ("재활용-종이팩", 0.9),  # 실제 일반-종이컵 → 다른 품목: 심각 오안내
                ("재활용-종이", 0.9),    # 실제 일반-종이(손질 불가) → 같은 품목이어도 심각
                ("일반쓰레기-캔", 0.9),  # 실제 일반-캔 → 맞음
                ("재활용-캔", 0.9),      # 실제 재활용-캔 → 재활용 안내
                ("재활용-비닐", 0.5)]    # 실제 재활용-비닐, 확신 낮음
        y = np.array([I[c] for c in ["일반쓰레기-페트", "일반쓰레기-종이컵", "일반쓰레기-종이", "일반쓰레기-캔",
                                     "재활용-캔", "재활용-비닐"]])
        p17, pv = probs(rows)
        m = gd.guidance_metrics(p17, pv, y, CLASSES, self.cfg)
        self.assertEqual(m["n_general"], 4)
        self.assertEqual(m["severe_misguide"], 0.5)
        self.assertEqual(m["state_gap"], 0.25)
        self.assertEqual(m["general_to_recycle_all"], 0.75)
        self.assertEqual(m["recycle_coverage"], 1.0)
        self.assertEqual(m["hold_rate"], 0.0)
        g = gd.guidance_metrics(p17, pv, y, CLASSES, self.cfg, tau=0.0, tau_recycle=0.8)
        self.assertEqual(g["recycle_coverage"], 0.5)          # 비닐(0.5+)은 보류
        self.assertAlmostEqual(g["hold_rate"], round(1 / 6, 4))
        self.assertEqual(g["severe_misguide"], m["severe_misguide"])

    def test_report_has_guidance(self):
        from src.models import resnet18 as rn
        rng = np.random.default_rng(0)
        y = rng.integers(0, 17, 400)
        logits = rng.normal(size=(400, 17)); logits[np.arange(400), y] += 2
        c2v = rn.class_to_verdict(CLASSES)
        cal = rn.calibrate({"logits": logits, "y": y}, c2v, rn.Config())
        rep = rn.report({"logits": logits, "y": y}, c2v, CLASSES, cal)
        self.assertIn("all", rep["guidance"])
        self.assertEqual(rep["guidance"]["all"]["n"], 400)
        if cal["tau"].get("tau") is not None:
            self.assertEqual(rep["guidance"]["at_tau"]["tau_recycle"], cal["tau_recycle"])


class RecycleRuleTest(unittest.TestCase):
    def setUp(self):
        from src.models import resnet18 as rn
        self.rn = rn
        rng = np.random.default_rng(1)
        self.y = rng.integers(0, 17, 1500)
        self.logits = rng.normal(size=(1500, 17))
        self.logits[np.arange(1500), self.y] += 2.5
        self.c2v = rn.class_to_verdict(CLASSES)

    def test_auto_picks_smallest_r_meeting_target(self):
        rn = self.rn
        cal = rn.calibrate({"logits": self.logits, "y": self.y}, self.c2v, rn.Config(target_misguide=0.05))
        self.assertEqual(cal["decision_rule"], "guidance_v1")
        self.assertEqual(cal["tau"]["tau"], 0.0)
        r = cal["tau_recycle"]
        curve = rn.recycle_curve({"logits": self.logits, "y": self.y}, self.c2v, cal["T"], cal["T_verdict"],
                                 rn.Config().recycle_grid)
        if cal["tau"]["met_target"]:
            self.assertLessEqual(cal["recycle_choice"]["severe_misguide"], 0.05)
            smaller = curve[curve["tau_recycle"] < r]
            self.assertTrue((smaller["severe_misguide"] > 0.05).all())
        # 기준을 올리면 재활용 안내가 줄거나 같다
        self.assertTrue((np.diff(curve["recycle_coverage"].to_numpy()) <= 1e-12).all())
        rep = rn.report({"logits": self.logits, "y": self.y}, self.c2v, CLASSES, cal)
        self.assertEqual(rep["guidance"]["at_tau"]["tau_recycle"], r)
        self.assertEqual(rep["guidance"]["at_tau"]["severe_misguide"], cal["recycle_choice"]["severe_misguide"])

    def test_fixed_and_invalid(self):
        rn = self.rn
        cal = rn.calibrate({"logits": self.logits, "y": self.y}, self.c2v, rn.Config(tau_recycle=np.float32(0.8)))
        self.assertEqual(cal["decision_rule"], "fixed_tau_recycle")
        self.assertIs(type(cal["tau_recycle"]), float)
        with self.assertRaises(ValueError):
            rn.calibrate({"logits": self.logits, "y": self.y}, self.c2v, rn.Config(tau_recycle="0.8"))
        with self.assertRaises(ValueError):   # 빈 후보
            rn.choose_tau_recycle({"logits": self.logits, "y": self.y}, self.c2v, 1.0, 1.0, 0.05, ())
        with self.assertRaises(ValueError):   # c2v 순서가 클래스 설정과 다름
            rn.recycle_curve({"logits": self.logits, "y": self.y}, self.c2v[::-1].copy(), 1.0, 1.0, (0.5,))

    def test_all_hold_model_is_not_met(self):
        # 언제나 '재활용'으로 확신하는 기준선 같은 모델: 전부 보류해야만 오안내 0 → met_target=False
        rn = self.rn
        logits = np.zeros((300, 17)); logits[:, 0] = 5.0
        y = np.array([CLASSES.index("일반쓰레기-종이")] * 150 + [0] * 150)
        rec = rn.choose_tau_recycle({"logits": logits, "y": y}, self.c2v, 1.0, 1.0, 0.05, rn.Config().recycle_grid)
        self.assertFalse(rec["met_target"])
        self.assertIsInstance(rec["n_general"], int)
        import json
        json.dumps(rec, allow_nan=False)
        cal = rn.calibrate({"logits": logits, "y": y}, self.c2v, rn.Config())
        self.assertFalse(cal["tau"]["met_target"])
        lines = []
        rn.log_calibration("B", cal, lines.append)
        self.assertEqual(len(lines), 2)
        self.assertIn("재활용 기준 r", lines[0])


if __name__ == "__main__":
    unittest.main()
