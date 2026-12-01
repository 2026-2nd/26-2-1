"""수작업 특징 추출 — crop 사진 1장을 수치 특징 벡터로 바꾼다 (로지스틱 회귀·SVM·랜덤포레스트 공용).

from src.preprocess import hand_features as hf
info = hf.build(paths.processed_dir() / "crops", zip_dir, paths.processed_dir() / "hand_features")

입력: crop 전처리 결과 `processed/crops/crops_final.csv.gz`와 `<split>.zip`(224×224 crop).
출력: `processed/hand_features/<split>.npz` (Drive. Git에 올리지 않음)
      keys = split/path(행 고유 키), object_id, class_id, X (n × N_FEATURES, float32)
      + `meta.json` (특징 버전·그룹·차원·입력 표 해시·행 수)

특징 (docs/CONTRACTS.md의 계획: RGB·HSV 통계, 색상 히스토그램, 밝기·대비·선명도·에지 밀도·HOG)
- 사진을 64×64로 줄인 뒤 FEATURE_GROUPS 순서대로 이어 붙인다 (합계 1,832차원).
   1 RGB 평균·표준편차(6)  2 HSV 평균·표준편차(6)  3 H 히스토그램(18)  4 S·V 히스토그램(8+8)
   5 밝기 분위수(5)+대비(1)  6 경계 강도·경계 밀도·선명도(3)  7 HOG(1764)  8 LBP 히스토그램(10)
   9 색채도 colorfulness(1)  10 중앙−가장자리 밝기·채도 차(2)
- 사진 한 장만 보고 계산하며 학습하는 단계가 없다. 스케일링처럼 train에 맞춰야 하는 처리는 각 모델에서 train에만 fit한다.
- 오류 행(error)·경로 없는 행만 뺀다. 중복 제거(dup_removed) 같은 사용 행 선택은 모델 쪽 manifest 규칙을 따른다.
- 특징 정의를 바꾸면 FEATURE_VERSION을 올리고 다른 폴더에 저장한다 (예전 결과를 덮지 않음).
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_VERSION = "hand_v1"
IMG_SIZE = 64
# (그룹 이름, 차원) — image_features()가 이어 붙이는 순서와 같다
FEATURE_GROUPS = [("rgb_mean_std", 6), ("hsv_mean_std", 6), ("hue_hist", 18), ("sat_hist", 8), ("val_hist", 8),
                  ("gray_percentiles", 5), ("contrast", 1), ("edge_sharpness", 3), ("hog", 1764),
                  ("lbp_hist", 10), ("colorfulness", 1), ("center_minus_border", 2)]
N_FEATURES = sum(d for _, d in FEATURE_GROUPS)
MAIN_SPLITS = ("train", "val", "test")
PHONE_SPLITS = ("phone_tune", "phone_final", "phone_train")


def _hist(x: np.ndarray, bins: int) -> np.ndarray:
    h, _ = np.histogram(x, bins=bins, range=(0.0, 1.0))
    return h / max(h.sum(), 1)


def image_features(img) -> np.ndarray:
    """PIL 이미지 1장 → 1차원 특징 벡터 (float32)."""
    from PIL import Image
    from skimage.feature import hog, local_binary_pattern
    from skimage.filters import laplace, sobel

    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    f = []
    # 1·2 색 통계
    f += [rgb.reshape(-1, 3).mean(0), rgb.reshape(-1, 3).std(0)]
    f += [hsv.reshape(-1, 3).mean(0), hsv.reshape(-1, 3).std(0)]
    # 3·4 HSV 히스토그램 (색상은 채도가 낮은 픽셀은 의미가 없어 채도>0.15인 픽셀만)
    hh = h[s > 0.15]
    f.append(_hist(hh, 18) if hh.size else np.zeros(18))
    f += [_hist(s, 8), _hist(v, 8)]
    # 5 밝기 분위수 + 대비(밝기 표준편차)
    f.append(np.percentile(gray, [5, 25, 50, 75, 95]))
    f.append(np.array([gray.std()]))
    # 6 경계·선명도 (Sobel 평균·경계 밀도, 라플라시안 분산)
    edge = sobel(gray)
    f.append(np.array([edge.mean(), (edge > 0.1).mean(), laplace(gray).var()]))
    # 7 HOG (64×64, 8px 셀, 2×2 블록, 9방향 → 1764차원)
    f.append(hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True))
    # 8 LBP (uniform, P=8, R=1 → 값 0~9)
    lbp = local_binary_pattern((gray * 255).astype(np.uint8), P=8, R=1, method="uniform")
    lh, _ = np.histogram(lbp, bins=10, range=(0, 10))
    f.append(lh / max(lh.sum(), 1))
    # 9 색채도 (Hasler & Süsstrunk, 2003)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    f.append(np.array([np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())]))
    # 10 중앙 vs 가장자리 (물체가 가운데에 있어 배경과의 차이를 본다)
    q = IMG_SIZE // 4
    center = np.zeros_like(gray, dtype=bool)
    center[q:-q, q:-q] = True
    f.append(np.array([v[center].mean() - v[~center].mean(), s[center].mean() - s[~center].mean()]))

    return np.concatenate([np.ravel(x) for x in f]).astype(np.float32)


def row_keys(rows: pd.DataFrame) -> list[str]:
    """행 고유 키 split/path (특징 파일과 모델의 manifest 행을 맞추는 데 쓴다)."""
    return [f"{s}/{p}" for s, p in zip(rows["split"], rows["path"])]


def load_rows(crops_dir, splits=MAIN_SPLITS) -> pd.DataFrame:
    """crops_final.csv.gz에서 특징을 뽑을 행 (오류 없고 crop 경로가 있는 행)."""
    df = pd.read_csv(Path(crops_dir) / "crops_final.csv.gz", keep_default_na=False,
                     dtype={"dhash": str, "path": str, "error": str})
    df = df[df["split"].isin(splits) & (df["error"] == "") & (df["path"] != "")].copy()
    df["class_id"] = df["class_id"].astype(int)
    return df.sort_values(["split", "class_id", "object_id"], kind="mergesort").reset_index(drop=True)


def _sha256(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def local_copy(src, work_dir) -> Path:
    """Drive의 zip을 로컬 디스크로 복사한다(읽기가 훨씬 빠름). 크기가 같으면 다시 복사하지 않는다."""
    src, dst = Path(src), Path(work_dir) / Path(src).name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy(src, dst)
    return dst


def extract_split(rows: pd.DataFrame, zip_path, log=print, every: int = 2000) -> np.ndarray:
    """한 split의 행(rows 순서)에 대해 특징 행렬을 만든다."""
    from PIL import Image
    X = np.zeros((len(rows), N_FEATURES), dtype=np.float32)
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        for n, p in enumerate(rows["path"], 1):
            X[n - 1] = image_features(Image.open(io.BytesIO(zf.read(p))))
            if n % every == 0:
                log(f"  {n}/{len(rows)}  ({time.time() - t0:.0f}초)")
    return X


def build(crops_dir, work_dir, out_dir, splits=MAIN_SPLITS, max_per_class: int | None = None,
          seed: int = 42, overwrite: bool = False, log=print) -> dict:
    """split마다 특징을 뽑아 out_dir/<split>.npz와 meta.json에 저장한다.
    max_per_class: 빠른 확인용 (split·클래스마다 최대 개수). 이때는 out_dir 이름에 _partial을 붙여 전체 결과와 섞지 않는다."""
    out_dir = Path(out_dir)
    if max_per_class:
        out_dir = out_dir.with_name(out_dir.name + f"_partial{max_per_class}")
    out_dir = out_dir / FEATURE_VERSION
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_rows(crops_dir, splits)
    if max_per_class:
        df = pd.concat([g.sample(n=min(len(g), max_per_class), random_state=seed)
                        for _, g in df.groupby(["split", "class_id"], sort=True)]).reset_index(drop=True)
    meta = {"feature_version": FEATURE_VERSION, "img_size": IMG_SIZE, "n_features": N_FEATURES,
            "feature_groups": FEATURE_GROUPS, "source": "processed/crops/crops_final.csv.gz",
            "crops_final_sha256": _sha256(Path(crops_dir) / "crops_final.csv.gz"),
            "max_per_class": max_per_class, "seed": seed, "splits": {}}
    for s in splits:
        rows = df[df["split"] == s]
        dst = out_dir / f"{s}.npz"
        if rows.empty:
            log(f"[{s}] 행이 없어 건너뜀")
            continue
        if dst.exists() and not overwrite:
            log(f"[{s}] 이미 있음 → 건너뜀 ({dst}). 다시 만들려면 overwrite=True")
        else:
            log(f"[{s}] {len(rows)}장 특징 추출")
            zp = local_copy(Path(crops_dir) / f"{s}.zip", work_dir)
            X = extract_split(rows, zp, log=log)
            np.savez(dst, keys=np.array(row_keys(rows)), object_id=rows["object_id"].astype(str).to_numpy(),
                     class_id=rows["class_id"].to_numpy(), X=X)
            log(f"  저장: {dst}  {X.shape}")
        meta["splits"][s] = int(len(rows))
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"out_dir": out_dir, **meta}

