"""SVM — 수작업 특징 기반 비선형 모델 (17개 클래스 = 판정×품목).

from src.models import svm
feats = {s: svm.load_features(rows[rows.split == s], FEAT_DIR) for s in ("train", "val")}
clf, history = svm.train(feats["train"], feats["val"], c2v, svm.Config(seed=42), n_classes=17)
val = svm.predict(clf, feats["val"], n_classes=17)   # ResNet18과 같은 형식 {"logits", "y", "object_id"}

무엇을 하나
- 입력 특징: preprocess 브랜치의 수작업 특징(`src/preprocess/hand_features.py`)이 Drive
  `processed/hand_features/<버전>/<split>.npz`에 저장한 것을 읽기만 한다 (특징 만들기는 전처리 일, COLLABORATION 2-1).
  로지스틱 회귀(model/logreg)·랜덤포레스트(model/rf)와 같은 특징·같은 행이므로 세 분류기를 그대로 비교할 수 있다.
- 모델: StandardScaler(train에만 fit) → (선택) PCA → RBF 커널 SVC.
  SVM은 확률을 내지 않으므로 CalibratedClassifierCV(sigmoid, 기획서 7장)로 확률을 만든다.
  확률을 만들 때 train을 cv조각으로 나눠 "자기가 안 본 조각"의 점수로 보정하므로 train에 과신하지 않는다.
- 설정 고르기: C(틀린 것을 얼마나 봐주지 않나)와 γ(경계가 얼마나 구불구불한가)의 조합 중
  val 판정 Macro-F1이 가장 높은 것(동점이면 val NLL이 낮은 쪽)을 고른다 — 다른 모델과 같은 기준.
  조합이 많고 SVM은 학습 시간이 사진 수의 제곱에 가깝게 늘어서, 후보 비교는 train에서 클래스당 search_per_class장만
  뽑아 하고(seed 고정), 고른 설정으로 train 전체에 다시 학습한다.
- γ는 sklearn 기본값 "scale"(= 1 / (특징 수 × 분산))에 배수(gamma_mults)를 곱해 후보를 만든다.
- 기록(history)에 train 정확도도 남긴다. train과 val 점수 차이가 크면 과적합이다(보고서의 과적합 분석용).
- 개선 실험(2026-12-01~): search()로 조합을 더 재고(round 번호로 구분, 같은 seed라 라운드끼리 비교 가능),
  best_setting()으로 모든 라운드 중 가장 좋은 조합을 고르고, 바뀌었으면 refit()으로 train 전체에 다시 학습한다.
  1차 결과: 9가지 중 C=10·γ×0.5가 가장 좋았고 표의 구석이라, 2차에 C {10, 30, 100} × γ {×0.25, ×0.5}를 더 쟀다.
- 출력 logits = log(clip(predict_proba, 1e-6)). 이후 rn.calibrate()의 온도 보정이 한 번 더 맞춘다.

누수 방지
- 스케일러·PCA·SVM·확률 보정은 train으로만 fit. 설정 선택·온도·τ는 val로만. test는 노트북 최종 평가에서 한 번만.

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
PROB_FLOOR = 1e-6


# ───────────────────────── 설정 ─────────────────────────
@dataclass
class Config:
    seed: int = 42
    Cs: tuple = (1.0, 3.0, 10.0)           # 후보 C (클수록 train을 더 정확히 맞추려 함 → 과적합 위험)
    gamma_mults: tuple = (0.5, 1.0, 2.0)   # 후보 γ = "scale" 값 × 배수 (클수록 경계가 구불구불 → 과적합 위험)
    pca: int | None = None                 # PCA로 줄일 차원 수 (None = 쓰지 않음). 개선 실험용
    cv: int = 3                            # 확률 보정(CalibratedClassifierCV)에 쓸 train 조각 수
    search_per_class: int | None = 300     # 후보 비교에 쓸 train 클래스당 장수 (None = 전부, 느림)
    cache_mb: int = 1000                   # SVC 커널 캐시 (MB). 클수록 빠름
    max_per_class: int | None = None       # 빠른 확인용 split·클래스마다 최대 개수 (None=전부)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["Cs"] = [float(c) for c in self.Cs]
        d["gamma_mults"] = [float(g) for g in self.gamma_mults]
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
def _subsample(feats: dict, per_class: int | None, seed: int) -> dict:
    """클래스마다 최대 per_class개를 무작위로(seed 고정) 고른다. None이면 그대로."""
    if per_class is None:
        return feats
    rng = np.random.default_rng(seed)
    y = np.asarray(feats["y"])
    idx = np.sort(np.concatenate([rng.permutation(np.where(y == c)[0])[:per_class] for c in np.unique(y)]))
    return {"X": feats["X"][idx], "y": y[idx], "object_id": [feats["object_id"][i] for i in idx]}


def build(C: float, gamma_mult: float, n_features: int, cfg: Config):
    """StandardScaler → (PCA) → SVC(RBF)를 CalibratedClassifierCV(sigmoid)로 감싼다.
    표준화 후 특징 분산이 약 1이므로 "scale" γ ≈ 1 / 특징 수 (PCA를 쓰면 PCA 차원 수 기준)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    dims = cfg.pca or n_features
    gamma = gamma_mult / dims
    steps = [StandardScaler()]
    if cfg.pca:
        steps.append(PCA(n_components=cfg.pca, random_state=cfg.seed))
    steps.append(SVC(kernel="rbf", C=C, gamma=gamma, cache_size=cfg.cache_mb, random_state=cfg.seed))
    return CalibratedClassifierCV(make_pipeline(*steps), method="sigmoid", cv=cfg.cv, ensemble=False), gamma


def predict(clf, feats: dict, n_classes: int) -> dict:
    """ResNet18과 같은 형식. logits = log(clip(확률, PROB_FLOOR)). train에 없던 클래스 열은 PROB_FLOOR."""
    p = clf.predict_proba(feats["X"]).astype(np.float64)
    full = np.full((len(p), n_classes), PROB_FLOOR)
    full[:, clf.classes_] = np.clip(p, PROB_FLOOR, 1.0)
    return {"logits": np.log(full), "y": np.asarray(feats["y"]), "object_id": feats["object_id"]}


def _n_sv(clf) -> int:
    """보정 안의 SVC가 고른 서포트 벡터 수 (경계를 정하는 데 쓰인 train 사진 수). 많을수록 경계가 복잡."""
    try:
        return int(clf.calibrated_classifiers_[0].estimator[-1].n_support_.sum())
    except Exception:
        return -1


def _row(stage: str, C, gm, gamma, n_train, tr: dict, pub: dict, n_sv: int, sec: float, round_: int) -> dict:
    return {"stage": stage, "round": int(round_), "C": float(C), "gamma_mult": float(gm), "gamma": float(gamma),
            "n_train": int(n_train), "train_class_acc": tr["class_acc"], "val_class_acc": pub["class_acc"],
            "val_loss": pub["nll"], "val_verdict_macro_f1": pub["verdict_macro_f1"],
            "val_class_macro_f1": pub["class_macro_f1"], "val_misguide": pub["general_to_recycle"],
            "n_sv": int(n_sv), "sec": round(float(sec), 1)}


def search(train_feats: dict, val_feats: dict, c2v: np.ndarray, cfg: Config, n_classes: int,
           round_: int = 1, log=print) -> list[dict]:
    """(C, γ 배수) 조합마다 train 일부(클래스당 search_per_class장, seed 고정)로 학습해 val로 잰다.
    조합별 train·val 점수 행(list[dict], stage="search")을 돌려준다. 모델은 남기지 않는다.
    round_: 몇 번째 비교인지 (1 = 처음 9가지, 2 = 범위를 넓힌 개선 실험 …). 같은 seed라 라운드끼리 바로 비교된다."""
    from src.models import resnet18 as rn  # 공통 평가 함수
    n_feat = train_feats["X"].shape[1]
    sub = _subsample(train_feats, cfg.search_per_class, cfg.seed)
    log(f"[{round_}차 비교] train {len(sub['y']):,}장 (클래스당 최대 {cfg.search_per_class}), "
        f"조합 {len(cfg.Cs) * len(cfg.gamma_mults)}개, 특징 {cfg.pca or n_feat}차원")
    rows = []
    for C in cfg.Cs:
        for gm in cfg.gamma_mults:
            t0 = time.time()
            clf, gamma = build(C, gm, n_feat, cfg)
            clf.fit(sub["X"], sub["y"])
            tr = rn.public(rn.evaluate(predict(clf, sub, n_classes)["logits"], sub["y"], c2v))
            v = predict(clf, val_feats, n_classes)
            pub = rn.public(rn.evaluate(v["logits"], v["y"], c2v))
            rows.append(_row("search", C, gm, gamma, len(sub["y"]), tr, pub, _n_sv(clf), time.time() - t0, round_))
            log(rows[-1])
            del clf
    return rows


def best_setting(history: list[dict]) -> dict:
    """비교 행(stage="search", 모든 라운드) 중 val 판정 Macro-F1이 가장 높은 (C, γ 배수).
    동점이면 val NLL이 낮은 쪽 — 다른 모델과 같은 기준. 같은 조합을 여러 번 쟀으면 처음 값을 쓴다."""
    h = pd.DataFrame([r for r in history if r.get("stage") == "search"])
    if h.empty:
        raise ValueError("비교 기록(stage='search')이 없습니다.")
    h = h.drop_duplicates(["C", "gamma_mult"], keep="first")
    b = h.sort_values(["val_verdict_macro_f1", "val_loss"], ascending=[False, True]).iloc[0]
    return {"C": float(b["C"]), "gamma_mult": float(b["gamma_mult"]),
            "val_verdict_macro_f1": float(b["val_verdict_macro_f1"]), "round": int(b.get("round", 1))}


def refit(train_feats: dict, val_feats: dict, c2v: np.ndarray, cfg: Config, C: float, gamma_mult: float,
          n_classes: int, round_: int = 1, log=print):
    """고른 (C, γ 배수)로 train 전체에 다시 학습한다. (모델, 기록 행 stage="final")을 돌려준다."""
    from src.models import resnet18 as rn
    n_feat = train_feats["X"].shape[1]
    t0 = time.time()
    clf, gamma = build(C, gamma_mult, n_feat, cfg)
    clf.fit(train_feats["X"], train_feats["y"])
    v = predict(clf, val_feats, n_classes)
    pub = rn.public(rn.evaluate(v["logits"], v["y"], c2v))
    tr_eval = _subsample(train_feats, cfg.search_per_class or 300, cfg.seed + 1)   # train 점수는 일부로만 잰다 (예측이 느려서)
    tr = rn.public(rn.evaluate(predict(clf, tr_eval, n_classes)["logits"], tr_eval["y"], c2v))
    row = _row("final", C, gamma_mult, gamma, len(train_feats["y"]), tr, pub, _n_sv(clf), time.time() - t0, round_)
    log(row)
    return clf, row


def train(train_feats: dict, val_feats: dict, c2v: np.ndarray, cfg: Config, n_classes: int, log=print):
    """처음 학습: search(조합 비교) → best_setting(가장 좋은 조합) → refit(train 전체에 다시 학습).
    (모델, history)를 돌려준다. history에 조합별 train·val 점수와 최종 학습 행이 들어간다."""
    history = search(train_feats, val_feats, c2v, cfg, n_classes, round_=1, log=log)
    best = best_setting(history)
    log(f"선택한 설정: C={best['C']}, γ 배수={best['gamma_mult']} (비교 val 판정 Macro-F1 {best['val_verdict_macro_f1']:.4f})")
    clf, row = refit(train_feats, val_feats, c2v, cfg, best["C"], best["gamma_mult"], n_classes, round_=1, log=log)
    return clf, history + [row]


def load_previous(models_dir, experiments_dir, name: str = "latest.joblib"):
    """Drive에 저장한 SVM 모델과, Git에 올린 가장 최근 실험 기록(record.json)의 SVM history를 불러온다.
    다시 학습(약 2시간)하지 않고 이어서 개선 실험을 할 때 쓴다."""
    import joblib
    path = Path(models_dir) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} 가 없습니다. SVM_RETRAIN = True로 처음부터 학습하세요.")
    recs = []
    for p in sorted(Path(experiments_dir).glob("*/record.json")):
        m = json.loads(p.read_text(encoding="utf-8")).get("models", {})
        if "svm" in m and m["svm"].get("history"):
            recs.append((p, m["svm"]))
    if not recs:
        raise FileNotFoundError(f"{experiments_dir} 에 SVM 기록이 있는 record.json이 없습니다.")
    p, m = recs[-1]
    history = [dict(r, round=r.get("round", 1)) for r in m["history"]]
    return joblib.load(path), history, m.get("config"), p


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
    """학습한 모델을 Drive(paths.models_dir()/svm)에 저장한다. Git에는 올리지 않는다."""
    import joblib
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_dir / name, compress=3)
    return model_dir / name
