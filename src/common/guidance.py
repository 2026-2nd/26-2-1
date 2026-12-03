"""세 단계 배출 안내 (재활용 / 손질 후 재활용 / 일반쓰레기 + 별도배출, 보류) — 2026-12-03 팀 확정.

규칙표: configs/guidance_v1.json
- 재활용-<품목>     → "재활용"
- 일반쓰레기-<품목> → 품목이 fixable_items에 있으면 "손질 후 재활용", 아니면 "일반쓰레기"
- 별도배출-<품목>   → "별도배출"
- 판정 확신도가 기준(τ, 재활용은 max(τ, tau_recycle))보다 낮으면 "보류"

왜: AI Hub 라벨의 일반쓰레기는 '찍힌 상태 그대로는 재활용 불가'(이물질·다중포장재)라는 뜻이다.
이물질은 사진에 잘 보이지 않아 모델이 가리기 어렵고, 사용자는 내용물이 남았는지 스스로 안다.
그래서 같은 품목의 상태 차이는 안내 문구로 넘기고, 품목 자체를 틀려 재활용으로 안내한 경우를 오안내로 본다.

지표 (guidance_metrics, 분모는 해당 정답 사진 전체 — 보류는 오안내가 아님)
- severe_misguide: 실제 일반쓰레기 중 '재활용'으로 안내했고, 예측 품목이 실제 품목과 다르거나
  실제가 손질해도 재활용이 안 되는 품목(fixable이 아닌 일반쓰레기)인 비율  ← 새 오안내 기준
- state_gap: 실제 일반쓰레기(fixable 품목) 중 같은 품목의 '재활용'으로 안내한 비율 (문구로 보완되는 상태 차이)
- general_to_recycle_all: 둘의 합 (예전 abstain_curve의 같은 이름 지표와 같은 정의)
- recycle_coverage: 실제 재활용 중 '재활용'으로 안내한 비율
- hold_rate(전체 사진 중 보류), tier_accuracy(보류하지 않고 안내한 사진 중 안내 단계가 정답 단계와 같은 비율)
- n_severe·n_state_gap·n_said_recycle: 위 비율의 분자 (반올림 전 비교용)

이 모듈은 numpy만 쓴다. 확률은 2단계 보정 후 값을 넣는다 (resnet18.verdict_probs_calibrated).
품목 분류가 맞았다는 결과를 물건의 상태까지 검증한 성능으로 보고하지 않는다 (docs/CONTRACTS.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VERDICTS = ["재활용", "일반쓰레기", "별도배출"]   # src/models/resnet18.py의 VERDICTS와 같은 순서
TIERS = ["재활용", "손질 후 재활용", "일반쓰레기", "별도배출"]
HOLD = "보류"


def load_guidance(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [t for t in TIERS + [HOLD] if t not in cfg.get("tiers", {})]
    if missing:
        raise ValueError(f"{path}에 안내 문구가 없는 단계: {missing}")
    return cfg


def _split(name: str) -> tuple[str, str]:
    verdict, item = name.split("-", 1)
    if verdict not in VERDICTS:
        raise ValueError(f"알 수 없는 판정: {name}")
    return verdict, item


def class_tiers(classes: list[str], cfg: dict) -> list[str]:
    """클래스 번호 순서대로 안내 단계."""
    fixable = set(cfg.get("fixable_items", []))
    out = []
    for c in classes:
        verdict, item = _split(c)
        if verdict == "일반쓰레기":
            out.append("손질 후 재활용" if item in fixable else "일반쓰레기")
        else:
            out.append(verdict)
    return out


def predict_guidance(p17: np.ndarray, pv: np.ndarray, classes: list[str], tau: float | None = None,
                     tau_recycle: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """판정 = pv 최고, 품목 = 그 판정에 속한 클래스 중 p17 최고. 반환: (예측 클래스 번호, 안내함 여부).
    tau가 None이면 0으로 본다(모든 판정 안내). 재활용 판정은 max(tau, tau_recycle) 이상일 때만 안내하므로
    tau=None, tau_recycle=0.8이면 재활용에만 0.8 기준이 걸린다 (abstain_curve와 같은 규칙)."""
    p17, pv = np.asarray(p17, float), np.asarray(pv, float)
    c2v = np.array([VERDICTS.index(_split(c)[0]) for c in classes])
    v = pv.argmax(1)
    masked = np.where(c2v[None, :] == v[:, None], p17, -np.inf)
    pred = masked.argmax(1)
    conf = pv.max(1)
    t = 0.0 if tau is None else float(tau)
    t_rec = t if tau_recycle is None else max(t, float(tau_recycle))
    shown = np.where(v == 0, conf >= t_rec, conf >= t)
    return pred, shown


def guidance_text(class_name: str, tier: str, cfg: dict) -> str:
    item = _split(class_name)[1]
    return cfg["tiers"][tier].format(item=item) + " " + cfg.get("premise", "")


def guidance_metrics(p17, pv, y, classes: list[str], cfg: dict, tau: float | None = None,
                     tau_recycle: float | None = None) -> dict:
    """세 단계 안내 기준 지표 (위 모듈 설명). 값은 소수 4자리, 분모가 0이면 None."""
    y = np.asarray(y)
    pred, shown = predict_guidance(p17, pv, classes, tau, tau_recycle)
    tiers = np.array(class_tiers(classes, cfg))
    verdict = np.array([_split(c)[0] for c in classes])
    item = np.array([_split(c)[1] for c in classes])
    t_true, t_pred = tiers[y], tiers[pred]
    gen, rec = verdict[y] == "일반쓰레기", verdict[y] == "재활용"
    said_rec = shown & (t_pred == "재활용")
    same_item = item[pred] == item[y]
    severe = gen & said_rec & (~same_item | (t_true == "일반쓰레기"))
    state = gen & said_rec & same_item & (t_true == "손질 후 재활용")
    rate = lambda m, d: round(float(m.sum() / d.sum()), 4) if d.any() else None
    return {
        "guidance_version": cfg.get("version"), "tau": tau, "tau_recycle": tau_recycle,
        "n": int(len(y)), "n_general": int(gen.sum()), "n_recycle": int(rec.sum()),
        "n_severe": int(severe.sum()), "n_state_gap": int(state.sum()), "n_said_recycle": int(said_rec.sum()),
        "severe_misguide": rate(severe, gen),
        "state_gap": rate(state, gen),
        "general_to_recycle_all": rate(gen & said_rec, gen),
        "recycle_coverage": rate(rec & said_rec, rec),
        "hold_rate": round(float((~shown).mean()), 4) if len(y) else None,
        "tier_accuracy": rate(shown & (t_pred == t_true), shown),
    }
