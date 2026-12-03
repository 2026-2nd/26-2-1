"""로지스틱 회귀 — 수작업 특징 기반 모델 (17개 클래스 = 판정×품목).

from src.models import logreg as lg
feats = {s: lg.load_features(rows[rows.split == s], FEAT_DIR) for s in ("train", "val")}
clf, history = lg.train(feats["train"], feats["val"], c2v, lg.Config(seed=42), n_classes=17)
val = lg.predict(clf, feats["val"], n_classes=17)   # ResNet18과 같은 형식 {"logits", "y", "object_id"}

무엇을 하나
- 입력 특징: preprocess 브랜치의 수작업 특징(`src/preprocess/hand_features.py`,
  노트북 `notebooks/1_preprocess/hand_features.ipynb`)이 Drive `processed/hand_features/<버전>/<split>.npz`에
  저장한 것을 읽기만 한다. 특징 정의·추출은 전처리 일이므로 이 파일에 두지 않는다 (docs/COLLABORATION.md 2-1).
- 행 선택(오류·중복 제거)은 통합 노트북의 공통 manifest(df)를 그대로 따르고, 특징은 split/path 키로 맞춘다.
- 모델: StandardScaler(train에만 fit) + 다항 로지스틱 회귀. C는 val 판정 Macro-F1로 고른다
  (동점이면 val NLL이 낮은 쪽; ResNet18의 에폭 선택과 같은 기준).
- 출력 logits = decision_function 값. 소프트맥스하면 predict_proba와 같으므로 rn.calibrate()·rn.report()를 그대로 쓴다.

누수 방지
- 스케일러·모델은 train으로만 fit. C 선택·온도·τ는 val로만. test는 노트북 최종 평가에서 한 번만.

전제: 모델은 품목(+깨끗함/오염 클래스)을 사진으로 분류할 뿐, 라벨 제거 여부 같은 상태 판별 기능은 따로 없다.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_VERSION = "hand_v1"  # 읽을 특징 버전 (preprocess의 hand_features.FEATURE_VERSION과 같아야 함)


# ───────────────────────── 설정 ─────────────────────────
@dataclass
class Config:
    seed: int = 42
    Cs: tuple = (0.01, 0.1, 1.0)  # 후보 정규화 강도 (작을수록 강한 규제). val로 하나 고른다
    max_iter: int = 2000
    max_per_class: int | None = None  # 빠른 확인용 split·클래스마다 최대 개수 (None=전부)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["Cs"] = [float(c) for c in self.Cs]
        d["feature_version"] = FEATURE_VERSION
        return d


# ───────────────────────── 특징 불러오기 ─────────────────────────
def load_features(rows: pd.DataFrame, feat_dir) -> dict:
    """manifest 행(rows 순서)에 맞춰 Drive의 특징 파일을 읽는다. 특징은 split/path 키로 맞춘다."""
    feat_dir = Path(feat_dir)
    meta_path = feat_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} 가 없습니다. preprocess 브랜치의 "
                                "notebooks/1_preprocess/hand_features.ipynb를 먼저 실행해 특징을 만드세요.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_version") != FEATURE_VERSION:
        raise ValueError(f"특징 버전이 다릅니다: 파일 {meta.get('feature_version')} / 코드 {FEATURE_VERSION}")
    keys = [f"{s}/{p}" for s, p in zip(rows["split"], rows["path"])]
    X = np.zeros((len(rows), int(meta["n_features"])), dtype=np.float32)
    for s in sorted(set(rows["split"])):
        f = feat_dir / f"{s}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} 가 없습니다. hand_features 노트북에서 '{s}' split도 만드세요.")
        z = np.load(f)
        pos = {k: i for i, k in enumerate(z["keys"].tolist())}
        idx = [i for i, k in enumerate(keys) if k.startswith(s + "/")]
        missing = [keys[i] for i in idx if keys[i] not in pos]
        if missing:
            raise KeyError(f"[{s}] 특징 파일에 없는 행 {len(missing)}개 (예: {missing[0]}). "
                           "crop 표가 바뀌었다면 특징을 다시 만드세요.")
        X[idx] = z["X"][[pos[keys[i]] for i in idx]]
    return {"X": X, "y": rows["class_id"].to_numpy(), "object_id": rows["object_id"].tolist()}


# ───────────────────────── 학습·예측 ─────────────────────────
def build(C: float, cfg: Config):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=cfg.max_iter, random_state=cfg.seed))


def predict(clf, feats: dict, n_classes: int) -> dict:
    """ResNet18과 같은 형식. logits는 decision_function 값(소프트맥스하면 predict_proba와 같다).
    train에 없던 클래스 열은 매우 낮은 값으로 채운다."""
    d = clf.decision_function(feats["X"]).astype(np.float64)
    cls = clf[-1].classes_
    logits = np.full((len(d), n_classes), d.min() - 50.0 if d.size else -50.0)
    logits[:, cls] = d
    return {"logits": logits, "y": np.asarray(feats["y"]), "object_id": feats["object_id"]}


def train(train_feats: dict, val_feats: dict, c2v: np.ndarray, cfg: Config, n_classes: int, log=print):
    """Cs마다 학습하고 val 판정 Macro-F1이 가장 높은(동점이면 val NLL이 낮은) 모델을 돌려준다."""
    from src.models import resnet18 as rn  # 공통 평가 함수
    history, best = [], {"key": None, "clf": None, "C": None}
    for C in cfg.Cs:
        t0 = time.time()
        clf = build(C, cfg).fit(train_feats["X"], train_feats["y"])
        v = predict(clf, val_feats, n_classes)
        m = rn.evaluate(v["logits"], v["y"], c2v)
        pub = rn.public(m)
        row = {"C": float(C), "val_loss": pub["nll"], "val_verdict_macro_f1": pub["verdict_macro_f1"],
               "val_class_macro_f1": pub["class_macro_f1"], "val_misguide": pub["general_to_recycle"],
               "n_iter": int(np.max(clf[-1].n_iter_)), "sec": round(time.time() - t0, 1)}
        history.append(row)
        log(row)
        key = (m["_verdict_macro_f1_raw"], -m["_nll_raw"])
        if best["key"] is None or key > best["key"]:
            best = {"key": key, "clf": clf, "C": float(C)}
    log(f"선택한 C: {best['C']} (val 판정 Macro-F1 {best['key'][0]:.4f})")
    return best["clf"], history


def calibrate_and_report(clf, feats_fn, c2v, classes, cal_cfg, use_phone: bool = False, log=print):
    """조정 세트로 온도 T·보류 기준 τ를 정하고 지표를 낸다 (ResNet18 섹션과 같은 절차).
    feats_fn(split) → load_features 결과. 돌려주는 값: (pred, cal, tune) — RESULTS 등록 형식."""
    from src.models import resnet18 as rn
    n = len(classes)
    pred = {"val": predict(clf, feats_fn("val"), n)}
    cal = {"B": rn.calibrate(pred["val"], c2v, cal_cfg)}
    tune = {"val": rn.report(pred["val"], c2v, classes, cal["B"])}
    if use_phone:
        pred["phone_tune"] = predict(clf, feats_fn("phone_tune"), n)
        cal["phone"] = rn.calibrate(pred["phone_tune"], c2v, cal_cfg, T_class=cal["B"]["T"])  # 2단계 보정: 17개 클래스 T는 B 값
        tune["phone_tune"] = rn.report(pred["phone_tune"], c2v, classes, cal["phone"])
        tune["phone_tune_with_B_cal"] = rn.report(pred["phone_tune"], c2v, classes, cal["B"])
    for name, c in cal.items():
        log(f"[{name}] T = {c['T']:.3f}, 판정 온도 T_v = {c['T_verdict']:.3f}, τ = {c['tau']}")
        if not c["tau"].get("met_target"):
            log(f"  ⚠️ [{name}] 목표 오안내율을 만족하는 τ가 없습니다. 위 τ는 대안입니다.")
    return pred, cal, tune


def save_model(clf, model_dir, name: str = "latest.joblib"):
    """학습한 모델을 Drive(paths.models_dir()/logreg)에 저장한다. Git에는 올리지 않는다."""
    import joblib
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_dir / name)
    return model_dir / name
