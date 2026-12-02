"""ResNet18 특징(고정) + 로지스틱·SVM·랜덤포레스트 — 기획서 7장 "팀원 제안" 줄 (17개 클래스 = 판정×품목).

from src.models import resnet_feat as rnf
feats = {s: rnf.load_features(rows[rows.split == s], FEAT_DIR) for s in ("train", "val")}
# 분류기는 이미 main에 있는 logreg.py · svm.py · rf.py의 train / predict / calibrate_and_report를 그대로 쓴다.

무엇을 하나
- 입력 특징: preprocess의 `src/preprocess/resnet_features.py`가 Drive `processed/resnet_features/resnet18_v1/<split>.npz`에
  저장한 512차원 특징(사전학습 ResNet18, 학습 안 함)을 읽기만 한다.
- 수작업 특징(hand_v1)과 행·키(split/path)·파일 형식이 같다. 그래서 같은 분류기 코드(로지스틱·SVM·RF)에 특징만 바꿔
  넣으면 "수작업 특징 vs ResNet18 특징"을 같은 조건으로 비교할 수 있다 (기획서 핵심 실험).
- 분류기 코드를 새로 만들지 않고 재사용하므로, 설정 고르기·확률 보정·온도 T·τ 절차가 수작업 특징 모델과 완전히 같다.
- 기록(config)의 feature_version은 tag_config()로 "resnet18_v1"로 바꿔 적는다 (재사용한 분류기 Config는 hand_v1로 적기 때문).
- previous_results(): Git에 올라간 실험 기록에서 수작업 특징 모델·기준선의 마지막 결과를 불러와 나란히 비교한다
  (다시 학습하지 않음).

누수 방지
- 특징 추출은 학습이 없다. 스케일러·분류기·확률 보정은 train으로만, 설정 선택·온도·τ는 val(+phone_tune)로만.
  test·phone_final은 통합 노트북 최종 평가 셀에서 한 번만.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_VERSION = "resnet18_v1"   # preprocess의 resnet_features.FEATURE_VERSION과 같아야 함
N_FEATURES = 512


def _meta(feat_dir) -> dict:
    meta_path = Path(feat_dir) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} 가 없습니다. preprocess 브랜치의 "
                                "notebooks/1_preprocess/resnet_features.ipynb를 먼저 실행해 특징을 만드세요.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_version") != FEATURE_VERSION:
        raise ValueError(f"특징 버전이 다릅니다: 파일 {meta.get('feature_version')} / 코드 {FEATURE_VERSION}")
    return meta


def load_features(rows: pd.DataFrame, feat_dir) -> dict:
    """manifest 행(rows 순서)에 맞춰 Drive의 특징 파일을 읽는다. 특징은 split/path 키로 맞춘다 (수작업 특징과 같은 방식)."""
    feat_dir = Path(feat_dir)
    meta = _meta(feat_dir)
    keys = [f"{s}/{p}" for s, p in zip(rows["split"], rows["path"])]
    X = np.zeros((len(rows), int(meta["n_features"])), dtype=np.float32)
    for s in sorted(set(rows["split"])):
        f = feat_dir / f"{s}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} 가 없습니다. resnet_features 노트북에서 '{s}' split도 만드세요.")
        z = np.load(f)
        pos = {k: i for i, k in enumerate(z["keys"].tolist())}
        idx = [i for i, k in enumerate(keys) if k.startswith(s + "/")]
        missing = [keys[i] for i in idx if keys[i] not in pos]
        if missing:
            raise KeyError(f"[{s}] 특징 파일에 없는 행 {len(missing)}개 (예: {missing[0]}). "
                           "crop 표가 바뀌었다면 특징을 다시 만드세요.")
        X[idx] = z["X"][[pos[keys[i]] for i in idx]]
    return {"X": X, "y": rows["class_id"].to_numpy(), "object_id": rows["object_id"].tolist()}


def tag_config(cfg_dict: dict, classifier: str) -> dict:
    """재사용한 분류기 Config 기록에 이 모델의 특징 정보를 덮어 적는다."""
    return {**cfg_dict, "classifier": classifier, "feature_version": FEATURE_VERSION,
            "features": "사전학습 ResNet18(IMAGENET1K_V1) avgpool 512차원, 학습 안 함"}


def previous_results(experiments_dir, names=("baseline", "logreg", "rf", "svm")) -> dict:
    """Git에 올라간 실험 기록(record.json)에서 모델마다 가장 최근 결과(tuning)를 꺼낸다. {이름: tuning}"""
    out = {}
    for p in sorted(Path(experiments_dir).glob("*/record.json")):
        models = json.loads(p.read_text(encoding="utf-8")).get("models", {})
        for n in names:
            if n in models and models[n].get("tuning"):
                out[n] = {"tuning": models[n]["tuning"], "record": p.parent.name}
    return out


def _metric(tune: dict, split: str, kind: str, key: str):
    try:
        return tune[split][kind][key]
    except (KeyError, TypeError):
        return np.nan


def comparison_table(new: dict, old: dict) -> pd.DataFrame:
    """분류기 × 특징(수작업/ResNet18)별 val·phone_tune 지표 표.
    new: {"logreg": tune, ...} (이번에 학습한 ResNet18 특징 모델), old: previous_results() 결과."""
    rows = []
    for clf in ("logreg", "svm", "rf"):
        for feat, tune in (("hand_v1", old.get(clf, {}).get("tuning")), (FEATURE_VERSION, new.get(clf))):
            if tune is None:
                continue
            rows.append({"분류기": clf, "특징": feat,
                         "val 판정 Macro-F1 (보정 전)": _metric(tune, "val", "raw", "verdict_macro_f1"),
                         "val 판정 Macro-F1 (보정 후)": _metric(tune, "val", "calibrated", "verdict_macro_f1"),
                         "val 오안내율 (보정 전)": _metric(tune, "val", "raw", "general_to_recycle"),
                         "val 클래스 정확도": _metric(tune, "val", "raw", "class_acc"),
                         "val 건전지 재현율": _metric(tune, "val", "raw", "battery_recall"),
                         "phone_tune 판정 Macro-F1 (보정 전)": _metric(tune, "phone_tune", "raw", "verdict_macro_f1"),
                         "phone_tune 오안내율 (보정 전)": _metric(tune, "phone_tune", "raw", "general_to_recycle"),
                         "phone_tune 클래스 정확도": _metric(tune, "phone_tune", "raw", "class_acc")})
    base = old.get("baseline", {}).get("tuning")
    if base:
        rows.append({"분류기": "baseline", "특징": "-",
                     "val 판정 Macro-F1 (보정 전)": _metric(base, "val", "raw", "verdict_macro_f1"),
                     "val 판정 Macro-F1 (보정 후)": _metric(base, "val", "calibrated", "verdict_macro_f1"),
                     "val 오안내율 (보정 전)": _metric(base, "val", "raw", "general_to_recycle"),
                     "val 클래스 정확도": _metric(base, "val", "raw", "class_acc"),
                     "val 건전지 재현율": _metric(base, "val", "raw", "battery_recall"),
                     "phone_tune 판정 Macro-F1 (보정 전)": _metric(base, "phone_tune", "raw", "verdict_macro_f1"),
                     "phone_tune 오안내율 (보정 전)": _metric(base, "phone_tune", "raw", "general_to_recycle"),
                     "phone_tune 클래스 정확도": _metric(base, "phone_tune", "raw", "class_acc")})
    return pd.DataFrame(rows)
