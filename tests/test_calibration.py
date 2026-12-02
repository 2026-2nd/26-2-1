"""src/models/resnet18.py 보정 함수 테스트 (2단계 보정: 17개 클래스 T → 판정 온도 T_verdict). 합성 데이터만 사용."""
import unittest

import numpy as np

from src.models import resnet18 as rn

# 17개 클래스: 재활용 8, 일반쓰레기 7, 별도배출 2 (configs/labels_71385.json과 같은 비율)
C2V = np.array([0] * 8 + [1] * 7 + [2] * 2)
CLASSES = [f"재활용-r{i}" for i in range(8)] + [f"일반쓰레기-g{i}" for i in range(7)] + ["별도배출-스티로폼", "별도배출-건전지"]


def _logits(n=600, seed=0, scale=3.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 17, n)
    z = rng.normal(0, 1, (n, 17))
    z[np.arange(n), y] += scale
    return z, y


class TwoStageCalibrationTest(unittest.TestCase):
    def test_verdict_temperature_keeps_verdict(self):
        z, _ = _logits()
        _, pv1 = rn.verdict_probs_calibrated(z, C2V, T=1.3)
        for tv in (0.5, 2.0, 5.0):
            _, pv = rn.verdict_probs_calibrated(z, C2V, T=1.3, T_verdict=tv)
            np.testing.assert_array_equal(pv.argmax(1), pv1.argmax(1))
            np.testing.assert_allclose(pv.sum(1), 1.0, atol=1e-9)

    def test_t_verdict_one_is_old_behaviour(self):
        z, y = _logits()
        _, pv = rn.verdict_probs_calibrated(z, C2V, T=1.7, T_verdict=1.0)
        np.testing.assert_allclose(pv, rn.verdict_probs(rn.softmax(z, 1.7), C2V))
        old_cal = {"T": 1.7, "tau": {"tau": None}}            # 예전 형식 (T_verdict 없음)
        r = rn.report({"logits": z, "y": y}, C2V, CLASSES, old_cal)
        self.assertEqual(r["T_verdict"], 1.0)
        self.assertEqual(r["calibrated"]["verdict_macro_f1"], rn.public(rn.evaluate(z, y, C2V, 1.7))["verdict_macro_f1"])

    def test_large_class_temperature_collapses_separate_but_given_T_does_not(self):
        """큰 17개 클래스 T는 별도배출(2개 클래스) 판정을 없애지만, T를 B 값으로 고정하고 판정 온도만 맞추면 판정이 그대로다."""
        z, y = _logits(2000, seed=1, scale=2.0)
        cfg = rn.Config(tau_grid=(0.5,), min_gen_auto=1)
        flat = rn.evaluate(z, y, C2V, T=20.0)
        self.assertLess(flat["separate_recall"], 0.05)
        cal = rn.calibrate({"logits": z, "y": y}, C2V, cfg, T_class=1.0)
        self.assertEqual(cal["T"], 1.0)
        self.assertEqual(cal["T_class_from"], "given")
        rep = rn.report({"logits": z, "y": y}, C2V, CLASSES, cal)
        self.assertEqual(rep["calibrated"]["verdict_macro_f1"], rep["raw"]["verdict_macro_f1"])

    def test_fit_verdict_temperature_recovers_overconfidence(self):
        """판정 로짓을 3배로 부풀린(과신) 데이터에서 판정 온도는 약 3을 찾는다."""
        rng = np.random.default_rng(2)
        n = 20000
        u = rng.normal(0, 1.5, (n, 3))                       # 참 판정 로짓
        pu = np.exp(u - u.max(1, keepdims=True)); pu /= pu.sum(1, keepdims=True)
        yv = (pu.cumsum(1) > rng.random((n, 1))).argmax(1)   # 참 확률에서 정답을 뽑는다
        y = np.array([np.flatnonzero(C2V == v)[0] for v in yv])
        lg = np.full((n, 17), -50.0)                         # 판정마다 클래스 하나에만 확률을 둔다
        for v in range(3):
            lg[:, np.flatnonzero(C2V == v)[0]] = 3.0 * u[:, v]
        self.assertAlmostEqual(rn.fit_verdict_temperature(lg, y, C2V), 3.0, delta=0.15)

    def test_abstain_curve_columns_and_asymmetric_rule(self):
        z, y = _logits(800, seed=3)
        sym = rn.abstain_curve(z, y, C2V, 1.0, [0.6])
        asym = rn.abstain_curve(z, y, C2V, 1.0, [0.6], tau_recycle=0.99)
        for col in ("recycle_coverage", "recycle_fdr", "separate_coverage"):
            self.assertIn(col, sym.columns)
        self.assertLessEqual(asym["recycle_coverage"].iloc[0], sym["recycle_coverage"].iloc[0])
        self.assertLessEqual(asym["n_auto"].iloc[0], sym["n_auto"].iloc[0])

    def test_separate_coverage_counts_only_correct_separate(self):
        """separate_coverage는 실제 별도배출을 '별도배출'로 맞게 안내한 비율 (틀린 판정으로 안내한 것은 제외)."""
        y = np.array([15, 16, 15, 0])                      # 별도배출 3개, 재활용 1개
        z = np.zeros((4, 17))
        z[0, 15] = z[1, 0] = z[2, 15] = z[3, 0] = 20.0     # 별도배출 3개 중 1개는 재활용으로 자신 있게 틀림
        row = rn.abstain_curve(z, y, C2V, 1.0, [0.5]).iloc[0]
        self.assertAlmostEqual(row["separate_coverage"], 2 / 3, places=4)

    def test_nan_logits_do_not_look_calibrated(self):
        z, y = _logits(100)
        z[0, 0] = np.nan
        _, pv = rn.verdict_probs_calibrated(z, C2V)
        self.assertTrue(np.isnan(rn.ece_one_vs_rest(pv, C2V[y], 2)))

    def test_verdict_nll_matches_fit_objective(self):
        """evaluate의 verdict_nll은 판정 온도 적합에 쓰는 식과 같다 (확률을 잘라내지 않음)."""
        z, y = _logits(300, seed=4)
        z[0] = -60.0; z[0, (y[0] + 9) % 17] = 60.0         # 아주 자신 있게 틀린 표본
        tv = 0.5
        got = rn.evaluate(z, y, C2V, T=1.0, T_verdict=tv)["verdict_nll"]
        want = rn.nll(rn.verdict_log_probs(z, C2V, 1.0), C2V[y], tv)
        self.assertAlmostEqual(got, round(want, 4), places=4)
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                rn.verdict_probs_calibrated(z, C2V, T=bad)
            with self.assertRaises(ValueError):
                rn.verdict_probs_calibrated(z, C2V, T_verdict=bad)
        with self.assertRaises(ValueError):
            rn.calibrate({"logits": z, "y": y}, C2V, rn.Config(), T_class=0.0)

    def test_ece_one_vs_rest(self):
        y = np.array([2, 2, 0, 1])
        perfect = np.eye(3)[y]
        self.assertAlmostEqual(rn.ece_one_vs_rest(perfect, y, 2), 0.0)
        under = np.full((4, 3), 1 / 3)
        self.assertAlmostEqual(rn.ece_one_vs_rest(under, y, 2), abs(0.5 - 1 / 3))


if __name__ == "__main__":
    unittest.main()
