"""기준선 — 사진을 보지 않고 학습 데이터의 클래스 비율만으로 예측한다 (17개 클래스 = 판정×품목).

from src.models import baseline as bl
clf = bl.fit(df, bl.Config(seed=42), n_classes=17)
val = bl.predict(clf, df[df.split == "val"], n_classes=17)   # ResNet18과 같은 형식 {"logits", "y", "object_id"}

무엇을 하나
- sklearn DummyClassifier(strategy="prior"). 모든 사진에 똑같이 "train의 클래스 비율"을 확률로 낸다.
  가장 확률이 높은 클래스(= train에 가장 많은 클래스)를 고르므로 기획서의 "다수 클래스 예측"과 같다.
- 판정 확률은 다른 모델처럼 같은 판정 클래스 확률의 합이다. 재활용 클래스가 8개로 가장 많아
  판정은 항상 '재활용'이 된다 → 일반쓰레기를 전부 재활용으로 안내하는 셈이라 오안내율이 100%가 된다.
- 이 점수가 "사진을 전혀 보지 않아도 나오는 점수"다. 다른 모델은 이보다 얼마나 나은지로 판단하고,
  오안내율 목표치를 정할 때의 바닥선으로 쓴다(기획서 7장: 목표치는 기준선 결과를 보고 정한다).
- 사진·특징 파일을 읽지 않으므로 GPU가 필요 없고 몇 초면 끝난다.
- 온도 보정 T는 아무 값이나 나올 수 있다(실측: B 0.504, 휴대폰 20). 모든 사진에 같은 확률을 내므로 T를 바꿔도 예측이 그대로라 의미가 없다.

누수 방지
- 클래스 비율은 train으로만 센다(MIX_PHONE_TRAIN이면 phone_train 포함). 온도·τ는 val/phone_tune으로만.
  test·phone_final은 통합 노트북 최종 평가 셀에서 한 번만 예측한다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

PROB_FLOOR = 1e-6   # train에 한 장도 없는 클래스가 있어도 log가 -inf가 되지 않게


# ───────────────────────── 설정 ─────────────────────────
@dataclass
class Config:
    seed: int = 42
    strategy: str = "prior"        # DummyClassifier 전략. "prior" = 클래스 비율을 확률로 (가장 많은 클래스를 예측)
    mix_phone_train: bool = False  # True면 phone_train도 비율 계산에 넣는다 (통합 노트북 MIX_PHONE_TRAIN과 맞춤)

    def to_dict(self) -> dict:
        return asdict(self)


# ───────────────────────── 학습·예측 ─────────────────────────
def train_rows(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """클래스 비율을 셀 행: train (+ phone_train)."""
    splits = ["train"] + (["phone_train"] if cfg.mix_phone_train else [])
    rows = df[df["split"].isin(splits)]
    if rows.empty:
        raise ValueError(f"{splits} 행이 없습니다. 공통 데이터(df)를 확인하세요.")
    return rows


def fit(df: pd.DataFrame, cfg: Config, n_classes: int):
    """train의 클래스 비율만 배운다. 입력 특징은 쓰지 않으므로 0으로 채운 한 열을 넣는다."""
    from sklearn.dummy import DummyClassifier
    rows = train_rows(df, cfg)
    y = rows["class_id"].to_numpy()
    if y.min() < 0 or y.max() >= n_classes:
        raise ValueError("class_id가 0~n_classes-1 범위를 벗어났습니다.")
    clf = DummyClassifier(strategy=cfg.strategy, random_state=cfg.seed)
    clf.fit(np.zeros((len(y), 1)), y)
    clf.n_train_ = len(y)
    return clf


def predict(clf, rows: pd.DataFrame, n_classes: int) -> dict:
    """ResNet18과 같은 형식. logits = log(clip(확률, PROB_FLOOR)). train에 없던 클래스 열은 PROB_FLOOR."""
    p = clf.predict_proba(np.zeros((len(rows), 1))).astype(np.float64)
    full = np.full((len(rows), n_classes), PROB_FLOOR)
    full[:, clf.classes_] = np.clip(p, PROB_FLOOR, 1.0)
    return {"logits": np.log(full), "y": rows["class_id"].to_numpy(), "object_id": rows["object_id"].tolist()}


def describe(clf, classes: list[str], c2v: np.ndarray) -> dict:
    """기준선이 무엇을 예측하는지 (보고서·확인용)."""
    from src.models import resnet18 as rn
    prior = np.full(len(classes), 0.0)
    prior[clf.classes_] = clf.class_prior_
    pv = rn.verdict_probs(prior[None, :], c2v)[0]
    return {
        "n_train": int(getattr(clf, "n_train_", 0)),
        "predicted_class": classes[int(prior.argmax())],
        "predicted_class_prob": round(float(prior.max()), 4),
        "verdict_probs": {v: round(float(x), 4) for v, x in zip(rn.VERDICTS, pv)},
        "predicted_verdict": rn.VERDICTS[int(pv.argmax())],
    }


def calibrate_and_report(clf, rows_fn, c2v, classes, cal_cfg, use_phone: bool = False, log=print):
    """다른 모델과 같은 절차로 온도 T·보류 기준 τ를 정하고 지표를 낸다.
    rows_fn(split) → 그 split의 df 행. 돌려주는 값: (pred, cal, tune) — RESULTS 등록 형식.
    기준선은 모든 사진에 같은 확률을 내므로 τ를 바꿔도 '전부 안내' 또는 '전부 보류'뿐이다."""
    from src.models import resnet18 as rn
    n = len(classes)
    pred = {"val": predict(clf, rows_fn("val"), n)}
    cal = {"B": rn.calibrate(pred["val"], c2v, cal_cfg)}
    tune = {"val": rn.report(pred["val"], c2v, classes, cal["B"])}
    if use_phone:
        pred["phone_tune"] = predict(clf, rows_fn("phone_tune"), n)
        cal["phone"] = rn.calibrate(pred["phone_tune"], c2v, cal_cfg, T_class=cal["B"]["T"])  # 2단계 보정: 17개 클래스 T는 B 값
        tune["phone_tune"] = rn.report(pred["phone_tune"], c2v, classes, cal["phone"])
        tune["phone_tune_with_B_cal"] = rn.report(pred["phone_tune"], c2v, classes, cal["B"])
    for name, c in cal.items():
        log(f"[{name}] T = {c['T']:.3f}, 판정 온도 T_v = {c['T_verdict']:.3f}, τ = {c['tau']}")
        if not c["tau"].get("met_target"):
            log(f"  ⚠️ [{name}] 목표 오안내율을 만족하는 τ가 없습니다 (기준선은 정상). 위 τ는 대안입니다.")
    return pred, cal, tune
