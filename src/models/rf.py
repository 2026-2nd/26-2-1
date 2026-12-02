"""랜덤포레스트 — 수작업 특징 기반 비선형 모델 (17개 클래스 = 판정×품목).

from src.models import rf
feats = {s: rf.load_features(rows[rows.split == s], FEAT_DIR) for s in ("train", "val")}
clf, history = rf.train(feats["train"], feats["val"], c2v, rf.Config(seed=42), n_classes=17)
val = rf.predict(clf, feats["val"], n_classes=17)   # ResNet18과 같은 형식 {"logits", "y", "object_id"}

무엇을 하나
- 입력 특징: preprocess 브랜치의 수작업 특징(`src/preprocess/hand_features.py`)이 Drive
  `processed/hand_features/<버전>/<split>.npz`에 저장한 것을 읽기만 한다 (특징 만들기는 전처리 일, COLLABORATION 2-1).
  로지스틱 회귀(model/logreg)와 같은 특징·같은 행이므로 두 모델을 그대로 비교할 수 있다.
- 행 선택(오류·중복 제거)은 통합 노트북의 공통 manifest(df)를 따르고, 특징은 split/path 키로 맞춘다.
- 모델: RandomForestClassifier (트리는 스케일링이 필요 없음). 후보 설정(PARAM_GRID) 중
  val 판정 Macro-F1이 가장 높은 것(동점이면 val NLL이 낮은 쪽)을 고른다 — ResNet18의 에폭 선택과 같은 기준.
- 출력 logits = log(clip(predict_proba, 1e-6)). 트리 확률은 0이 많아 그대로 log를 취하면 -inf가 되므로 자른다.
  이후 rn.calibrate()의 온도 보정이 과신을 줄인다.
- 특징 중요도(불순도 감소 기준)를 특징 그룹별로 합쳐 보고서용 그래프로 쓴다.

누수 방지
- 모델은 train으로만 fit. 설정 선택·온도·τ는 val로만. test는 노트북 최종 평가에서 한 번만.

전제: 모델은 품목(+깨끗함/오염 클래스)을 사진으로 분류할 뿐, 라벨 제거 여부 같은 상태 판별 기능은 따로 없다.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_VERSION = "hand_v1"  # 읽을 특징 버전 (preprocess의 hand_features.FEATURE_VERSION과 같아야 함)
PROB_FLOOR = 1e-6


# ───────────────────────── 설정 ─────────────────────────
@dataclass
class Config:
    seed: int = 42
    n_estimators: int = 300
    max_features: str = "sqrt"
    # 후보 설정: 트리 깊이와 잎 최소 표본 수 (과적합 정도를 바꾼다). val로 하나 고른다
    param_grid: list = field(default_factory=lambda: [
        {"max_depth": 12, "min_samples_leaf": 1},
        {"max_depth": None, "min_samples_leaf": 1},
        {"max_depth": None, "min_samples_leaf": 3},
    ])
    n_jobs: int = -1
    max_per_class: int | None = None  # 빠른 확인용 split·클래스마다 최대 개수 (None=전부)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["feature_version"] = FEATURE_VERSION
        return d


# ───────────────────────── 특징 불러오기 ─────────────────────────
def _meta(feat_dir) -> dict:
    meta_path = Path(feat_dir) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} 가 없습니다. preprocess 브랜치의 "
                                "notebooks/1_preprocess/hand_features.ipynb를 먼저 실행해 특징을 만드세요.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_version") != FEATURE_VERSION:
        raise ValueError(f"특징 버전이 다릅니다: 파일 {meta.get('feature_version')} / 코드 {FEATURE_VERSION}")
    return meta


def load_features(rows: pd.DataFrame, feat_dir) -> dict:
    """manifest 행(rows 순서)에 맞춰 Drive의 특징 파일을 읽는다. 특징은 split/path 키로 맞춘다."""
    feat_dir = Path(feat_dir)
    meta = _meta(feat_dir)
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
def build(params: dict, cfg: Config):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=cfg.n_estimators, max_features=cfg.max_features,
                                  n_jobs=cfg.n_jobs, random_state=cfg.seed, **params)


def predict(clf, feats: dict, n_classes: int) -> dict:
    """ResNet18과 같은 형식. logits = log(clip(확률, PROB_FLOOR)). train에 없던 클래스 열은 PROB_FLOOR."""
    p = clf.predict_proba(feats["X"]).astype(np.float64)
    full = np.full((len(p), n_classes), PROB_FLOOR)
    full[:, clf.classes_] = np.clip(p, PROB_FLOOR, 1.0)
    return {"logits": np.log(full), "y": np.asarray(feats["y"]), "object_id": feats["object_id"]}


def train(train_feats: dict, val_feats: dict, c2v: np.ndarray, cfg: Config, n_classes: int, log=print):
    """param_grid마다 학습하고 val 판정 Macro-F1이 가장 높은(동점이면 val NLL이 낮은) 모델을 돌려준다."""
    from src.models import resnet18 as rn  # 공통 평가 함수
    history, best = [], {"key": None, "clf": None, "params": None}
    for params in cfg.param_grid:
        t0 = time.time()
        clf = build(params, cfg).fit(train_feats["X"], train_feats["y"])
        v = predict(clf, val_feats, n_classes)
        m = rn.evaluate(v["logits"], v["y"], c2v)
        pub = rn.public(m)
        row = {**{k: (v_ if v_ is not None else "None") for k, v_ in params.items()},
               "val_loss": pub["nll"], "val_verdict_macro_f1": pub["verdict_macro_f1"],
               "val_class_macro_f1": pub["class_macro_f1"], "val_misguide": pub["general_to_recycle"],
               "mean_depth": round(float(np.mean([e.get_depth() for e in clf.estimators_])), 1),
               "sec": round(time.time() - t0, 1)}
        history.append(row)
        log(row)
        key = (m["_verdict_macro_f1_raw"], -m["_nll_raw"])
        if best["key"] is None or key > best["key"]:
            best = {"key": key, "clf": clf, "params": params}
        else:
            del clf  # 메모리 절약 (무료 Colab)
    log(f"선택한 설정: {best['params']} (val 판정 Macro-F1 {best['key'][0]:.4f})")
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


# ───────────────────────── 해석·저장 ─────────────────────────
def group_importance(clf, feat_dir) -> pd.DataFrame:
    """특징 중요도(불순도 감소)를 특징 그룹별로 합친다. 그룹·순서는 특징 파일의 meta.json을 따른다.
    합계 = 그룹 전체의 기여, 평균 = 특징 하나당 기여 (HOG처럼 차원이 많은 그룹은 합계가 커지기 쉽다)."""
    groups = _meta(feat_dir)["feature_groups"]
    imp = clf.feature_importances_
    rows, start = [], 0
    for name, dims in groups:
        seg = imp[start:start + dims]
        rows.append({"group": name, "dims": dims, "importance_sum": float(seg.sum()), "importance_mean": float(seg.mean())})
        start += dims
    return pd.DataFrame(rows).sort_values("importance_sum", ascending=False).reset_index(drop=True)


def save_model(clf, model_dir, name: str = "latest.joblib"):
    """학습한 모델을 Drive(paths.models_dir()/rf)에 저장한다. Git에는 올리지 않는다."""
    import joblib
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_dir / name, compress=3)
    return model_dir / name
