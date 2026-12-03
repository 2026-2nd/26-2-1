"""ResNet18 미세조정 — 1차 메인 모델 (17개 클래스 = 판정×품목).

    from src.models import resnet18 as m
    classes = m.load_classes(paths.configs_dir() / "labels_71385.json")
    df = m.load_manifest(paths.processed_dir() / "crops", classes=classes)
    loaders = m.make_loaders(df, zip_dir, cfg)
    model, history, best_epoch = m.train(loaders, cfg, classes)
    val = m.predict(model, loaders["val"], cfg.device)

무엇을 하나
- 입력: 전처리 결과 `processed/crops/<split>.zip`(224×224 crop)과 `crops_final.csv.gz`.
- 모델: ImageNet 사전학습 ResNet18의 분류층을 17개 클래스로 바꾸고,
  1단계(head_epochs)는 분류층만, 2단계(ft_epochs)는 layer4(+선택 시 layer3)까지 학습한다.
- 판정 확률 = 같은 판정에 속한 클래스 확률의 합. 판정·품목·이유가 서로 어긋나지 않는다.
- 학습 후: val로 온도(temperature) 보정 → val로 보류 기준 τ 선택. test는 노트북에서 마지막에 한 번만.

누수 방지
- train/val/test는 전처리에서 촬영 묶음(group) 단위로 나뉘어 있다. 여기서는 그 split 열을 그대로 쓴다.
- 증강은 train에만. 에폭 선택·온도·τ는 모두 val로만 정한다. test 함수는 따로 부른다.
- `dup_removed=True`(세트 간 거의 같은 사진으로 판정된 행)는 제외한다.

평가 구조 (도메인 차이를 분리해 보기 위함)
- 분류기 test(B): 같은 환경 성능. 온도·τ는 B val로 맞춘 값을 쓴다.
- 휴대폰 phone_tune: 휴대폰용 온도·τ를 맞추는 조정용. phone_final: 끝까지 손대지 않는 최종 평가용.
  phone_train: '휴대폰 사진을 학습에 섞으면 얼마나 오르는가' 실험에서만 train에 더한다 (Config.mix_phone_train).
- 휴대폰 세트의 분할 기준(기기×날짜 묶음, 25:50:25, 클래스당 300/500/300, seed 42)은 전처리
  (src/preprocess/make_split.py)에서 모델 실행 전에 고정됐다. 모델 결과를 보고 세트를 다시 고르지 않는다.

휴대폰 crop 버전 (2026-12-01)
- 예전 휴대폰 crop은 EXIF 회전을 하지 않아 대부분 바닥·벽이 잘려 있었다. preprocess 브랜치(e2bd44f)에서
  "회전 정보가 있으면 항상 돌린 뒤 자른다"로 고치고 휴대폰 세트 3개를 다시 잘랐다. 그래서 use_phone 기본값은 True다.
- 예전 버전을 실수로 쓰지 않도록 두 겹으로 막는다.
  1) load_manifest: 휴대폰 세트의 orient 열에서 EXIF 회전(exif2~8) 비율이 PHONE_EXIF_MIN 미만이면 멈춘다
     (새 버전 97~99%, 예전 버전 거의 0%).
  2) verify_zip_crops: zip 안 사진의 dHash를 표의 dhash와 대조한다. 표는 새것인데 zip만 예전 것인 경우를 잡는다
     (실측 해밍 거리: 새 zip 중앙값 0·최대 3, 예전 zip 중앙값 32).
- 실내형분류기(train/val/test)·선별장 세트는 이 수정의 영향을 받지 않았다(행·이미지 동일).

보정 방식 — 2단계 보정 two_stage_v1 (2026-12-02 팀 합의)
- 문제: 17개 클래스 로짓 하나의 온도 T를 phone_tune으로 맞추면(T≈2.3) 확률이 평평해지고, 판정별 합이
  클래스 개수 비율(재활용 8 : 일반 7 : 별도배출 2)로 끌려가 별도배출 판정이 사라진다(ResNet18 특징+SVM:
  폰 판정 Macro-F1 0.639→0.403, 별도배출 재현율 0.71→0.02). 보정이 확신도만이 아니라 답까지 바꾼 것.
- 해결(calibrate의 T_class 인자):
  1단계 T_class — 17개 클래스 온도. 같은 환경(B val)에서만 맞춘다. 휴대폰용 보정도 B의 값을 그대로 쓴다.
  2단계 T_verdict — 판정 3개의 확률(합)에 거는 온도. 조정 세트(val 또는 phone_tune)의 판정 NLL로 맞춘다.
  판정을 합친 *뒤에* 거는 온도라 판정(답)은 1단계 결과와 같고, 보류(τ)에 쓰는 판정 확신도만 그 환경에 맞춰진다.
- calibrate(pred, c2v, cfg)처럼 T_class 없이 부르면 1단계를 그 데이터로 맞춘다(예전 동작 + 2단계).
  휴대폰용은 calibrate(pred["phone_tune"], c2v, cfg, T_class=cal["B"]["T"])로 불러야 위 문제가 사라진다.
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

VERDICTS = ["재활용", "일반쓰레기", "별도배출"]
RECYCLE, GENERAL, SEPARATE = 0, 1, 2
BATTERY = "별도배출-건전지"
MAIN_SPLITS = ("train", "val", "test")
PHONE_SPLITS = ("phone_tune", "phone_final", "phone_train")
PHONE_EXIF_MIN = 0.90      # 휴대폰 세트에서 EXIF 회전 처리된 행의 최소 비율 (새 crop 97~99%, 예전 버그 crop ≈ 0%)
DHASH_MAX_MEDIAN = 4       # zip 사진 dHash와 표 dhash의 해밍 거리 중앙값 상한 (실측: 새 zip 0, 예전 zip 32)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ───────────────────────── 설정 ─────────────────────────
@dataclass
class Config:
    seed: int = 42
    batch_size: int = 64
    num_workers: int = 2
    head_epochs: int = 2          # 1단계: 분류층만
    ft_epochs: int = 8            # 2단계: layer4(+layer3)까지
    head_lr: float = 1e-3
    ft_lr: float = 1e-4           # 미세조정 층의 학습률 (분류층은 ×10)
    weight_decay: float = 1e-4
    unfreeze_layer3: bool = False
    pretrained: bool = True
    device: str = "cuda"               # GPU가 없으면 resolve_device()가 cpu로 바꾼다
    amp: bool = True                   # 학습에만 사용. 평가는 항상 FP32
    crop_scale: tuple = (0.85, 1.0)    # RandomResizedCrop 면적 범위. crop이 이미 빡빡해(여백 10%) 많이 자르지 않는다
    blur_p: float = 0.2                # 흐림 증강 확률 (휴대폰 사진의 초점·흔들림 대비). 0이면 끔
    use_phone: bool = True             # 휴대폰 세트 사용 (2026-12-01 EXIF 수정 crop 기준. B만 빨리 볼 때 False)
    mix_phone_train: bool = False      # phone_train을 train에 더함 (도메인 적응 실험용, use_phone 필요)
    max_per_class: int | None = None   # 빠른 확인용으로 split·클래스마다 최대 개수 (None=전부)
    target_misguide: float = 0.05      # τ 선택 기준(잠정): 자동 안내 중 일반쓰레기→재활용 비율 상한. 팀 결정 필요
    min_gen_auto: int = 30             # τ 선택 시 자동 안내된 실제 일반쓰레기가 최소 이만큼은 있어야 함 (소표본 우연 방지)
    # '재활용' 판정은 판정 확률이 max(τ, 이 값) 이상일 때만 안내. "auto"(기본, guidance_v1 2026-12-03) = 조정 세트에서
    # 세 단계 안내 기준 severe_misguide ≤ target_misguide인 가장 작은 값을 고르고 τ는 0(보류는 재활용에만).
    # 숫자를 주면 그 값으로 고정하고 τ는 예전처럼 choose_tau로 고른다(0.8 = 2026-12-02 합의값). None이면 예전 대칭 규칙
    tau_recycle: float | str | None = "auto"
    recycle_grid: tuple = tuple(np.round(np.arange(0.0, 0.991, 0.01), 2))
    tau_grid: tuple = tuple(np.round(np.arange(0.30, 0.951, 0.01), 2))
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tau_grid"] = [float(t) for t in self.tau_grid]
        d["recycle_grid"] = [float(t) for t in self.recycle_grid]
        d["crop_scale"] = list(self.crop_scale)
        return d


def resolve_device(requested: str) -> str:
    import torch
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ───────────────────────── 데이터 ─────────────────────────
def load_label_config(labels_json) -> dict:
    return json.loads(Path(labels_json).read_text(encoding="utf-8"))


def load_classes(labels_json) -> list[str]:
    """configs/labels_71385.json의 17개 클래스 순서 (class_id 순서와 같다)."""
    return load_label_config(labels_json)["classes"]


def class_to_verdict(classes: list[str]) -> np.ndarray:
    """클래스 번호 → 판정 번호 (예: '일반쓰레기-페트' → 1)."""
    return np.array([VERDICTS.index(c.split("-")[0]) for c in classes], dtype=int)


def load_manifest(crops_dir, splits=MAIN_SPLITS, classes: list[str] | None = None,
                  manifest_path=None) -> pd.DataFrame:
    """crops_final.csv.gz에서 쓸 행만 고른다 (오류·중복 제거 행 제외).
    manifest_path를 주면 그 파일(예: 로컬에 복사해 해시를 잰 사본)을 읽는다.
    휴대폰 세트를 읽을 때는 EXIF 회전 수정 이후의 crop인지 orient 열로 확인한다."""
    splits = tuple(splits)
    path = Path(manifest_path) if manifest_path else Path(crops_dir) / "crops_final.csv.gz"
    df = pd.read_csv(path, keep_default_na=False, low_memory=False,
                     dtype={"dhash": str, "path": str, "error": str, "orient": str})
    df = df[df["split"].isin(splits)]
    df = df[(df["error"] == "") & (df["path"] != "")]
    if "dup_removed" in df.columns:
        df = df[~df["dup_removed"].astype(str).str.lower().eq("true")]
    missing = [s for s in splits if not (df["split"] == s).any()]
    if missing:
        raise ValueError(f"crops_final.csv.gz에 쓸 수 있는 행이 없는 split: {missing}")
    if not df["object_id"].is_unique:
        raise ValueError("crops_final.csv.gz에 같은 object_id가 여러 번 있습니다. 전처리 결과를 확인하세요.")
    check_phone_orient(df)
    df = df.copy()
    df["class_id"] = df["class_id"].astype(int)
    if classes is not None:   # 표의 class17과 설정 파일의 클래스 순서가 같은지 확인
        bad = df[df["class17"] != df["class_id"].map(dict(enumerate(classes)))]
        if len(bad):
            raise ValueError(f"class_id와 class17이 설정 파일 순서와 다른 행 {len(bad)}개")
    return df.sort_values(["split", "class_id", "object_id"], kind="mergesort").reset_index(drop=True)


def check_phone_orient(df: pd.DataFrame, min_ratio: float = PHONE_EXIF_MIN) -> dict:
    """휴대폰 세트가 EXIF 회전 수정(2026-12-01) 이후 crop인지 확인하고 split별 orient 분포를 돌려준다.
    새 crop.py는 회전한 사진을 'exif<번호>'(+'_size_mismatch')로 적는다. 예전 버그 crop은 거의 전부 'as_is'다."""
    phone = [s for s in PHONE_SPLITS if (df["split"] == s).any()]
    if not phone:
        return {}
    if "orient" not in df.columns:
        raise ValueError("crops_final.csv.gz에 orient 열이 없어 휴대폰 crop의 EXIF 회전 수정 여부를 확인할 수 없습니다.")
    counts = {}
    for s in phone:
        ori = df.loc[df["split"] == s, "orient"].astype(str)
        ratio = float(ori.str.fullmatch(r"exif[2-8](_size_mismatch)?").mean())
        counts[s] = {k: int(v) for k, v in ori.value_counts().items()}
        if ratio < min_ratio:
            raise ValueError(f"[{s}] EXIF 회전 처리 비율 {ratio:.1%} < {min_ratio:.0%} (분포 {counts[s]}). "
                             "EXIF 버그가 있던 예전 crop(old_exif_bug/ 등)일 수 있습니다. "
                             "preprocess 브랜치의 수정된 crop.py로 만든 crops_final.csv.gz인지 확인하세요.")
    return counts


def subsample(df: pd.DataFrame, max_per_class: int | None, seed: int) -> pd.DataFrame:
    if not max_per_class or df.empty:
        return df
    keep = [g.sample(n=min(len(g), max_per_class), random_state=seed).index
            for _, g in df.groupby(["split", "class_id"], sort=True)]
    return df.loc[np.concatenate(keep)].reset_index(drop=True)


class ZipCropDataset:
    """split zip 안의 crop JPEG를 읽는다. 행마다 자기 split의 zip(<zip_dir>/<split>.zip)에서 읽으므로
    phone_train을 train에 섞을 수 있다. 프로세스마다 zip을 따로 연다(fork·spawn 모두 안전)."""

    def __init__(self, rows: pd.DataFrame, zip_dir, transform):
        self.paths = rows["path"].tolist()
        self.zips = [str(Path(zip_dir) / f"{s}.zip") for s in rows["split"]]
        self.labels = rows["class_id"].to_numpy()
        self.object_ids = rows["object_id"].tolist()
        self.transform = transform
        self._zf, self._pid = {}, None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        if self._pid != os.getpid():                 # fork로 상속된 핸들은 쓰지 않는다
            self._zf, self._pid = {}, os.getpid()
        zf = self._zf.get(self.zips[i]) or self._zf.setdefault(self.zips[i], zipfile.ZipFile(self.zips[i]))
        img = Image.open(io.BytesIO(zf.read(self.paths[i]))).convert("RGB")
        return self.transform(img), int(self.labels[i]), i   # i: 예측과 object_id를 맞추는 데 쓴다

    def __getstate__(self):          # spawn으로 복사될 때 열린 zip은 넘기지 않는다
        s = self.__dict__.copy()
        s["_zf"], s["_pid"] = {}, None
        return s


def transforms(train: bool, crop_scale=(0.85, 1.0), blur_p: float = 0.2):
    from torchvision import transforms as T
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose(norm)
    # crop은 위에서 내려다본 물건이라 상하·좌우 반전과 회전이 모두 자연스럽다.
    # 색·밝기 변화는 수집 환경(배경·조명) 차이에 덜 민감하게 하려는 것이다. 이물질 대비를 지우지 않도록 약하게 둔다.
    return T.Compose([
        T.RandomResizedCrop(224, scale=tuple(crop_scale), ratio=(0.85, 1.18)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation(20)], p=0.5),
        T.ColorJitter(0.2, 0.2, 0.15, 0.02),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=blur_p),   # 휴대폰 사진의 흐림·흔들림 대비
        *norm,
    ])


def local_copy(src, work_dir) -> Path:
    """Drive 파일을 로컬 디스크로 복사한다(무작위 읽기가 훨씬 빠름).
    원본의 크기·수정 시각을 옆 파일(.stamp)에 적어 두고, 둘 중 하나라도 바뀌면 다시 복사한다
    (크기만 비교하면 예전 crop zip이 남아 있을 때 못 알아챌 수 있다). 임시 파일로 복사한 뒤 바꿔 끼워
    중간에 끊겨도 반쪽 파일이 남지 않는다."""
    import shutil
    src, dst = Path(src), Path(work_dir) / Path(src).name
    stamp = dst.with_name(dst.name + ".stamp")
    st = src.stat()
    sig = f"{st.st_size}:{st.st_mtime_ns}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    fresh = dst.exists() and dst.stat().st_size == st.st_size and stamp.exists() \
        and stamp.read_text(encoding="utf-8") == sig
    if not fresh:
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        stamp.write_text(sig, encoding="utf-8")
    return dst


def _dhash_bits(img, size: int = 8) -> int:
    """src/preprocess/crop.py의 dhash()와 같은 계산 (64비트 dHash를 정수로)."""
    from PIL import Image
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = 0
    for b in (g[:, :-1] > g[:, 1:]).ravel():
        bits = (bits << 1) | int(b)
    return bits


def verify_zip_crops(df: pd.DataFrame, zip_dir, splits=None, n_sample: int = 25,
                     max_median: int = DHASH_MAX_MEDIAN, seed: int = 0) -> dict:
    """표(crops_final.csv.gz)와 실제 <split>.zip이 같은 버전인지 확인한다.
    1) 표의 path가 zip에 모두 있는지, 2) split마다 표본 사진의 dHash가 표의 dhash와 가까운지(해밍 거리 중앙값).
    표는 새것인데 zip만 예전 것(EXIF 버그 crop, 오래된 로컬 사본)인 경우를 잡는다. split별 요약을 돌려준다."""
    from PIL import Image
    out = {}
    for s in tuple(splits or sorted(df["split"].unique())):
        rows = df[df["split"] == s]
        if rows.empty:
            continue
        with zipfile.ZipFile(Path(zip_dir) / f"{s}.zip") as zf:
            names = set(zf.namelist())
            miss = rows.loc[~rows["path"].isin(names), "path"]
            if len(miss):
                raise ValueError(f"[{s}] 표에 있는 사진 {len(miss)}개가 {s}.zip에 없습니다 (예: {miss.iloc[0]}). "
                                 "표와 zip의 버전이 다릅니다.")
            pool = rows[rows["dhash"].astype(str).str.fullmatch(r"[0-9a-fA-F]{16}")]
            if "orient" in pool.columns and s in PHONE_SPLITS:   # 회전한 사진을 우선 본다 (버그와 직접 관련)
                rot = pool[pool["orient"].astype(str).str.startswith("exif")]
                pool = rot if len(rot) >= n_sample else pool
            sample = pool.sample(n=min(n_sample, len(pool)), random_state=seed)
            dist = [bin(_dhash_bits(Image.open(io.BytesIO(zf.read(p)))) ^ int(h, 16)).count("1")
                    for p, h in zip(sample["path"], sample["dhash"])]
        if not dist:
            raise ValueError(f"[{s}] dhash가 있는 행이 없어 zip과 표의 버전을 대조할 수 없습니다.")
        med = float(np.median(dist))
        out[s] = {"n_rows": int(len(rows)), "n_checked": len(dist), "hamming_median": med,
                  "hamming_max": int(max(dist))}
        if med > max_median:
            raise ValueError(f"[{s}] zip 사진과 표의 dhash가 맞지 않습니다 (해밍 거리 중앙값 {med} > {max_median}). "
                             "오래된 zip(예전 EXIF 버그 crop 또는 로컬 사본)인지 확인하세요.")
    return out


def _seed_worker(worker_id: int) -> None:
    """워커마다 numpy·random seed를 torch가 정한 워커 seed에서 파생한다 (PyTorch 권장 방식)."""
    import torch
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def splits_for(cfg: Config) -> tuple:
    """설정에 따라 읽을 split 목록."""
    return MAIN_SPLITS + (PHONE_SPLITS if cfg.use_phone else ())


def make_loaders(df: pd.DataFrame, zip_dir, cfg: Config, splits=None) -> dict:
    """split별 DataLoader. mix_phone_train이면 train 로더에 phone_train을 더한다 (phone_train 로더는 따로 만들지 않음).
    같은 loaders로 train()을 다시 부르면 셔플 순서가 이어지므로, 재학습 때는 새로 만든다."""
    import torch
    from torch.utils.data import DataLoader
    if cfg.mix_phone_train and not cfg.use_phone:
        raise ValueError("mix_phone_train을 쓰려면 use_phone=True여야 합니다.")
    splits = tuple(splits or splits_for(cfg))
    df = subsample(df[df["split"].isin(splits)], cfg.max_per_class, cfg.seed)
    device = resolve_device(cfg.device)
    loaders = {}
    for s in splits:
        if s == "phone_train":
            continue                      # 학습에 섞을 때만 쓰고, 평가 세트로는 쓰지 않는다
        names = ["train", "phone_train"] if (s == "train" and cfg.mix_phone_train) else [s]
        rows = df[df["split"].isin(names)]
        if rows.empty:
            continue
        ds = ZipCropDataset(rows, zip_dir, transforms(train=(s == "train"), crop_scale=cfg.crop_scale, blur_p=cfg.blur_p))
        loaders[s] = DataLoader(
            ds, batch_size=cfg.batch_size, shuffle=(s == "train"),
            generator=torch.Generator().manual_seed(cfg.seed),
            num_workers=cfg.num_workers, pin_memory=device.startswith("cuda"),
            worker_init_fn=_seed_worker,
            persistent_workers=cfg.num_workers > 0 and s in ("train", "val"))
    return loaders


# ───────────────────────── 모델·학습 ─────────────────────────
def build_model(n_classes: int, pretrained: bool = True):
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def _set_trainable(model, stage: str, unfreeze_layer3: bool) -> list:
    """stage='head'면 fc만, 'ft'면 layer4(+layer3)와 fc를 학습한다. 학습하는 블록 이름을 돌려준다."""
    for p in model.parameters():
        p.requires_grad = False
    blocks = [] if stage == "head" else (["layer3", "layer4"] if unfreeze_layer3 else ["layer4"])
    for name in blocks + ["fc"]:
        for p in getattr(model, name).parameters():
            p.requires_grad = True
    return blocks


def _bn_eval(model, blocks: list) -> None:
    """얼린 층의 BatchNorm 통계는 바꾸지 않는다 (train() 뒤에 호출)."""
    import torch.nn as nn
    for name, mod in model.named_children():
        if name not in blocks:
            for m in mod.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()


def _run_epoch(model, loader, optimizer, scheduler, scaler, device, blocks, amp) -> float:
    import torch
    import torch.nn.functional as F
    model.train()
    _bn_eval(model, blocks)
    total, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.split(":")[0], enabled=amp):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # AMP overflow로 optimizer.step이 건너뛰어지면(스케일 감소) 스케줄러도 진행하지 않는다
        stepped = (not amp) or scaler.get_scale() >= scale_before
        if scheduler is not None and stepped:
            scheduler.step()
        lv = loss.item()
        if stepped and math.isfinite(lv):   # overflow로 건너뛴 배치는 평균 손실에 넣지 않는다
            total += lv * len(y)
            n += len(y)
    return total / n if n else float("nan")


def train(loaders: dict, cfg: Config, classes: list[str], log=print):
    """2단계 학습. val 판정 Macro-F1이 가장 높은 에폭(동점이면 val NLL이 낮은 쪽)의 가중치를 돌려준다."""
    import copy
    import torch
    if cfg.head_epochs + cfg.ft_epochs <= 0:
        raise ValueError("head_epochs + ft_epochs가 1 이상이어야 합니다.")
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    cfg.device = device
    amp = cfg.amp and device.startswith("cuda")
    model = build_model(len(classes), cfg.pretrained).to(device)
    scaler = torch.amp.GradScaler(enabled=amp)
    c2v = class_to_verdict(classes)
    history = []
    best = {"key": None, "state": None, "epoch": -1}

    epoch = 0
    for stage, n_ep in [("head", cfg.head_epochs), ("ft", cfg.ft_epochs)]:
        if n_ep <= 0:
            continue
        blocks = _set_trainable(model, stage, cfg.unfreeze_layer3)
        if stage == "head":
            groups = [{"params": list(model.fc.parameters()), "lr": cfg.head_lr}]
        else:
            body = [p for b in blocks for p in getattr(model, b).parameters()]
            groups = [{"params": body, "lr": cfg.ft_lr}, {"params": list(model.fc.parameters()), "lr": cfg.ft_lr * 10}]
        opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
        sched = None
        if stage == "ft":
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=[g["lr"] for g in groups], total_steps=n_ep * len(loaders["train"]), pct_start=0.15)
        for _ in range(n_ep):
            t0 = time.time()
            tr_loss = _run_epoch(model, loaders["train"], opt, sched, scaler, device, blocks, amp)
            v = predict(model, loaders["val"], device)
            m = evaluate(v["logits"], v["y"], c2v)
            pub = public(m)
            row = {"epoch": epoch, "stage": stage,
                   "train_loss": round(tr_loss, 4) if math.isfinite(tr_loss) else None,
                   "val_loss": pub["nll"], "val_verdict_macro_f1": pub["verdict_macro_f1"],
                   "val_class_macro_f1": pub["class_macro_f1"], "val_misguide": pub["general_to_recycle"],
                   "sec": round(time.time() - t0, 1)}
            history.append(row)
            log(row)
            finite = math.isfinite(m["nll"]) and math.isfinite(tr_loss)
            key = (m["_verdict_macro_f1_raw"], -m["_nll_raw"])
            if finite and (best["key"] is None or key > best["key"]):
                best = {"key": key, "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
            epoch += 1
    if best["state"] is None:
        raise RuntimeError("모든 에폭에서 손실이 유한하지 않습니다(발산). 학습률을 낮추세요.")
    model.load_state_dict(best["state"])
    log(f"선택한 에폭: {best['epoch']} (val 판정 Macro-F1 {best['key'][0]:.4f})")
    return model, history, best["epoch"]


def predict(model, loader, device) -> dict:
    """로짓·정답·object_id를 같은 순서로 모은다 (FP32, 증강 없는 로더에서 쓴다)."""
    import torch
    from torch.utils.data import RandomSampler
    if isinstance(loader.sampler, RandomSampler):
        raise ValueError("셔플하는 로더(train)로는 predict하지 않습니다. 증강도 적용되어 있습니다.")
    model.eval()
    logits, ys, idx = [], [], []
    with torch.inference_mode():
        for x, y, i in loader:
            logits.append(model(x.to(device, non_blocking=True)).float().cpu())
            ys.append(y)
            idx.append(i)
    idx = torch.cat(idx).numpy()
    ids = getattr(loader.dataset, "object_ids", None)
    return {"logits": torch.cat(logits).numpy().astype(np.float64), "y": torch.cat(ys).numpy(),
            "object_id": [ids[j] for j in idx] if ids is not None else None}


# ───────────────────────── 평가 ─────────────────────────
def log_softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    return np.exp(log_softmax(logits, T))


def nll(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    """정확한 음의 로그우도 (확률을 잘라내지 않음)."""
    return float(-log_softmax(logits, T)[np.arange(len(y)), y].mean())


def verdict_probs(p17: np.ndarray, c2v: np.ndarray) -> np.ndarray:
    out = np.zeros((len(p17), len(VERDICTS)))
    for v in range(len(VERDICTS)):
        out[:, v] = p17[:, c2v == v].sum(axis=1)
    return np.clip(out, 0.0, 1.0)


def _check_temperature(**temps) -> None:
    for name, t in temps.items():
        if not (math.isfinite(t) and t > 0):
            raise ValueError(f"온도 {name}는 0보다 큰 유한한 값이어야 합니다: {t}")


def verdict_log_probs(logits: np.ndarray, c2v: np.ndarray, T: float = 1.0) -> np.ndarray:
    """판정별 로그 확률 log Σ_{c∈판정} softmax(logits/T)_c 를 logsumexp로 정확히 계산한다 (확률을 잘라내지 않음)."""
    _check_temperature(T=T)
    lp = log_softmax(logits, T)
    out = np.empty((len(lp), len(VERDICTS)))
    for v in range(len(VERDICTS)):
        s = lp[:, c2v == v]
        m = s.max(axis=1, keepdims=True)
        out[:, v] = (m + np.log(np.exp(s - m).sum(axis=1, keepdims=True)))[:, 0]
    return out


def verdict_probs_calibrated(logits: np.ndarray, c2v: np.ndarray, T: float = 1.0,
                             T_verdict: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """2단계 보정 확률: (17개 클래스 softmax(logits/T), 판정 softmax(log(판정 합)/T_verdict)).
    T_verdict는 판정을 합친 뒤에 걸므로 판정 argmax를 바꾸지 않는다. T_verdict=1이면 예전 verdict_probs와 같다."""
    _check_temperature(T=T, T_verdict=T_verdict)
    p17 = softmax(logits, T)
    if T_verdict == 1.0:
        return p17, verdict_probs(p17, c2v)
    return p17, softmax(verdict_log_probs(logits, c2v, T), T_verdict)


def ece_one_vs_rest(probs: np.ndarray, y: np.ndarray, k: int, bins: int = 15) -> float:
    """판정 k 하나의 보정 오차: k 확률 구간별 |실제 k 비율 − 평균 k 확률|의 가중 평균.
    top-1 ECE는 그 판정을 거의 예측하지 않으면 그 판정의 보정 오차를 보지 못한다 (예: 별도배출)."""
    if len(y) == 0 or not np.isfinite(probs).all():
        return float("nan")
    p = np.clip(probs[:, k], 0.0, 1.0)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == j).mean() * abs((y[b == j] == k).mean() - p[b == j].mean())
                     for j in range(bins) if (b == j).any()))


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """기대 보정 오차: 최고 확률 구간별 |정답률 − 평균 확률|의 가중 평균. 첫 구간은 0을 포함한다."""
    if len(y) == 0 or not np.isfinite(probs).all():
        return float("nan")
    conf = np.clip(probs.max(axis=1), 0.0, 1.0)
    pred = probs.argmax(axis=1)
    b = np.minimum((conf * bins).astype(int), bins - 1)   # [0,1/15), ..., [14/15, 1]
    err = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            err += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(err)


def _rate(mask_num, mask_den) -> float:
    d = int(mask_den.sum())
    return float((mask_num & mask_den).sum() / d) if d else float("nan")


def evaluate(logits: np.ndarray, y: np.ndarray, c2v: np.ndarray, T: float = 1.0,
             classes: list[str] | None = None, T_verdict: float = 1.0) -> dict:
    """17개 클래스와 3개 판정의 지표. T = 17개 클래스 온도, T_verdict = 판정 온도(2단계 보정).
    general_to_recycle = 실제 일반쓰레기 중 '재활용'으로 판정한 비율 (별도배출로 틀린 것은 포함하지 않음).
    battery_recall = '별도배출-건전지' 정답 중 '건전지'로 예측한 비율 (전용 수거함 안내가 맞는지, classes를 줄 때만)
    battery_separate_recall = 같은 정답 중 판정이 '별도배출'인 비율 (재활용품과 섞이지 않는지).
    verdict_nll = 판정 3개의 NLL, ece_separate = 별도배출 확률의 보정 오차(top-1 ECE가 못 보는 부분)."""
    from sklearn.metrics import accuracy_score, f1_score
    n_cls = logits.shape[1]
    p17, pv = verdict_probs_calibrated(logits, c2v, T, T_verdict)
    yv, pred_v, pred_c = c2v[y], pv.argmax(1), p17.argmax(1)
    vf1 = float(f1_score(yv, pred_v, labels=[0, 1, 2], average="macro", zero_division=0))
    loss = nll(logits, y, T)
    out = {
        "n": int(len(y)),
        "class_acc": round(float(accuracy_score(y, pred_c)), 4),
        "class_macro_f1": round(float(f1_score(y, pred_c, labels=list(range(n_cls)), average="macro", zero_division=0)), 4),
        "verdict_acc": round(float(accuracy_score(yv, pred_v)), 4),
        "verdict_macro_f1": round(vf1, 4),
        "general_to_recycle": round(_rate(pred_v == RECYCLE, yv == GENERAL), 4),
        "separate_recall": round(_rate(pred_v == SEPARATE, yv == SEPARATE), 4),
        "nll": round(loss, 4),
        "ece_class": round(ece(p17, y), 4),
        "ece_verdict": round(ece(pv, yv), 4),
        "verdict_nll": round(nll(verdict_log_probs(logits, c2v, T), yv, T_verdict), 4),   # 판정 온도 적합과 같은 식
        "ece_separate": round(ece_one_vs_rest(pv, yv, SEPARATE), 4),
        "_verdict_macro_f1_raw": vf1, "_nll_raw": loss,   # 체크포인트 비교용 (반올림 전)
    }
    if classes is not None and BATTERY in classes:
        b = y == classes.index(BATTERY)
        out["battery_recall"] = round(_rate(pred_c == classes.index(BATTERY), b), 4)
        out["battery_separate_recall"] = round(_rate(pred_v == SEPARATE, b), 4)
    return out


def public(metrics: dict) -> dict:
    """기록용: 내부 키(_로 시작)를 빼고 NaN을 None으로 바꾼다."""
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in metrics.items() if not k.startswith("_")}


def per_item_contamination(logits, y, c2v, classes, T: float = 1.0) -> pd.DataFrame:
    """품목별로 '깨끗함(재활용) vs 일반쓰레기'를 판정 수준에서 얼마나 가리는지 (해당 품목 정답 행만).
    general_f1: 일반쓰레기를 양성으로 본 F1 (별도배출로 예측한 것은 '일반쓰레기 아님'으로 셈)
    general_to_recycle: 그 품목의 실제 일반쓰레기 중 '재활용'으로 판정한 비율"""
    from sklearn.metrics import f1_score
    pred_v = verdict_probs(softmax(logits, T), c2v).argmax(1)
    items = np.array([c.split("-", 1)[1] for c in classes])
    rows = []
    for it in sorted(set(items)):
        ids = np.where(items == it)[0]
        if len({c2v[i] for i in ids} & {RECYCLE, GENERAL}) < 2:
            continue
        m = np.isin(y, ids)
        if not m.any():
            rows.append({"item": it, "n": 0, "general_f1": None, "general_to_recycle": None})
            continue
        yv, pv = c2v[y[m]], pred_v[m]
        gen = yv == GENERAL
        rows.append({"item": it, "n": int(m.sum()),
                     "general_f1": round(float(f1_score(gen.astype(int), (pv == GENERAL).astype(int), zero_division=0)), 4),
                     "general_to_recycle": round(float((pv[gen] == RECYCLE).mean()), 4) if gen.any() else None})
    return pd.DataFrame(rows, columns=["item", "n", "general_f1", "general_to_recycle"])


# ───────────────────────── 보정·보류 ─────────────────────────
def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """조정용 데이터(val 또는 phone_tune)의 정확한 NLL을 최소로 하는 온도 T (Guo et al., 2017).
    NLL은 1/T에 대해 볼록(log T에 대해 단봉)이라 log T 격자 + 황금분할로 충분하다."""
    if len(y) == 0:
        raise ValueError("온도 보정에 쓸 데이터가 없습니다.")
    if not np.isfinite(logits).all():
        raise ValueError("로짓에 NaN/inf가 있습니다 (학습 발산 여부 확인).")
    f = lambda logT: nll(logits, y, math.exp(logT))
    grid = np.linspace(math.log(0.05), math.log(20), 240)
    i = int(np.argmin([f(t) for t in grid]))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g = (math.sqrt(5) - 1) / 2
    for _ in range(80):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if f(a) < f(b):
            hi = b
        else:
            lo = a
    return float(math.exp((lo + hi) / 2))


def fit_verdict_temperature(logits: np.ndarray, y: np.ndarray, c2v: np.ndarray, T: float = 1.0) -> float:
    """2단계 보정의 판정 온도: 17개 클래스를 T로 보정해 판정별로 합친 확률의 로그에 대해 판정 NLL이 최소인 온도."""
    return fit_temperature(verdict_log_probs(logits, c2v, T), c2v[y])


def abstain_curve(logits, y, c2v, T: float, taus, T_verdict: float = 1.0,
                  tau_recycle: float | None = None) -> pd.DataFrame:
    """τ마다: 판정 최고 확률 ≥ τ인 것만 자동 안내했을 때의 비율·정확도·오안내율과 분모.
    tau_recycle을 주면 비대칭 규칙(calibrate·report는 고른 값을 넘긴다. Config.tau_recycle 참고): taus는 일반쓰레기·별도배출 기준이고,
    '재활용' 판정은 max(τ, tau_recycle) 이상일 때만 안내한다 (재활용 기준이 항상 같거나 더 엄격).
    오안내율 지표는 '재활용'을 덜 말할수록 좋아지므로 recycle_coverage·recycle_fdr를 함께 본다."""
    _, pv = verdict_probs_calibrated(logits, c2v, T, T_verdict)
    yv, conf, pred = c2v[y], pv.max(1), pv.argmax(1)
    gen = yv == GENERAL
    rows = []
    for t in sorted(float(t) for t in taus):
        acc = conf >= t if tau_recycle is None else np.where(pred == RECYCLE, conf >= max(t, tau_recycle), conf >= t)
        rec_auto = acc & (pred == RECYCLE)
        rows.append({
            "tau": t, "n_auto": int(acc.sum()), "n_gen_auto": int((acc & gen).sum()),
            "coverage": round(float(acc.mean()), 4) if len(y) else None,
            "auto_acc": round(float((pred[acc] == yv[acc]).mean()), 4) if acc.any() else None,
            # 자동 안내된 실제 일반쓰레기 중 '재활용'으로 안내한 비율
            "auto_general_to_recycle": round(float((pred[acc & gen] == RECYCLE).mean()), 4) if (acc & gen).any() else None,
            # 실제 일반쓰레기 전체 대비 '재활용'으로 자동 안내된 비율 (보류는 오안내가 아님)
            "general_to_recycle_all": round(float(((pred == RECYCLE) & acc & gen).sum() / gen.sum()), 4) if gen.any() else None,
            # 실제 재활용품 중 '재활용'으로 자동 안내된 비율 (재활용 안내를 아예 안 해서 오안내율을 낮추는지 확인)
            "recycle_coverage": round(float((rec_auto & (yv == RECYCLE)).sum() / (yv == RECYCLE).sum()), 4) if (yv == RECYCLE).any() else None,
            # '재활용'으로 자동 안내한 것 중 실제 일반쓰레기 비율 (사용자가 체감하는 재활용 오안내)
            "recycle_fdr": round(float((rec_auto & gen).sum() / rec_auto.sum()), 4) if rec_auto.any() else None,
            # 실제 별도배출 중 '별도배출'로 자동 안내된 비율 (recycle_coverage와 같은 정의)
            "separate_coverage": round(float((acc & (pred == SEPARATE) & (yv == SEPARATE)).sum() / (yv == SEPARATE).sum()), 4) if (yv == SEPARATE).any() else None,
        })
    return pd.DataFrame(rows, columns=["tau", "n_auto", "n_gen_auto", "coverage", "auto_acc",
                                       "auto_general_to_recycle", "general_to_recycle_all",
                                       "recycle_coverage", "recycle_fdr", "separate_coverage"])


def choose_tau(curve: pd.DataFrame, target: float, min_gen_auto: int = 30) -> dict:
    """자동 안내된 일반쓰레기가 min_gen_auto개 이상인 τ 중 auto_general_to_recycle ≤ target인 가장 낮은 τ.
    없으면 그 유효 구간에서 오안내율이 가장 낮은 τ(동점이면 낮은 τ)를 고르고 met_target=False로 표시한다."""
    if curve.empty:
        raise ValueError("τ 후보가 없습니다.")
    c = curve.sort_values("tau")
    valid = c[(c["n_gen_auto"] >= min_gen_auto) & c["auto_general_to_recycle"].notna()]
    if valid.empty:
        return {"tau": None, "met_target": False, "reason": f"자동 안내된 일반쓰레기가 {min_gen_auto}개 이상인 τ 없음"}
    ok = valid[valid["auto_general_to_recycle"] <= target]
    if not ok.empty:
        row, met = ok.iloc[0], True
    else:
        row, met = valid.sort_values(["auto_general_to_recycle", "tau"]).iloc[0], False
    out = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.to_dict().items()}
    return {**out, "tau": float(row["tau"]), "n_auto": int(row["n_auto"]), "n_gen_auto": int(row["n_gen_auto"]),
            "met_target": met}


def calibrate(pred: dict, c2v: np.ndarray, cfg: Config, T_class: float | None = None) -> dict:
    """조정용 예측(val 또는 phone_tune)으로 2단계 보정값(T, T_verdict)과 보류 기준 τ를 정한다.
    T_class: 1단계 17개 클래스 온도. None이면 이 데이터로 맞춘다(B val용).
             휴대폰용은 B에서 맞춘 값(cal["B"]["T"])을 넘긴다 — phone_tune으로 맞추면 판정이 클래스 개수 쪽으로 쏠린다.
    반환의 "T"는 1단계 온도(예전 기록과 같은 키), "T_verdict"는 이 데이터로 맞춘 2단계 판정 온도."""
    T = fit_temperature(pred["logits"], pred["y"]) if T_class is None else float(T_class)
    Tv = fit_verdict_temperature(pred["logits"], pred["y"], c2v, T)
    base = {"method": "two_stage_v1", "T": T, "T_class_from": "this_set" if T_class is None else "given", "T_verdict": Tv}
    if cfg.tau_recycle == "auto":
        rec = choose_tau_recycle(pred, c2v, T, Tv, cfg.target_misguide, cfg.recycle_grid)
        r = rec["tau_recycle"]
        curve = abstain_curve(pred["logits"], pred["y"], c2v, T, cfg.tau_grid, T_verdict=Tv, tau_recycle=r)
        if r is None:   # 실제 일반쓰레기가 없어 r을 정할 수 없음 → 전부 안내하지 않도록 τ도 비운다
            tau = {"tau": None, "met_target": False, "reason": rec["reason"]}
        else:
            at0 = abstain_curve(pred["logits"], pred["y"], c2v, T, [0.0], T_verdict=Tv, tau_recycle=r).to_dict("records")[0]
            tau = {**{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in at0.items()},
                   "tau": 0.0, "met_target": rec["met_target"], "rule": "guidance_v1: severe_misguide ≤ target, τ=0"}
        return {**base, "decision_rule": "guidance_v1", "tau_recycle": r, "recycle_choice": rec,
                "curve": curve, "tau": tau}
    if isinstance(cfg.tau_recycle, str):
        raise ValueError(f"tau_recycle은 'auto', 숫자, None 중 하나여야 합니다: {cfg.tau_recycle!r}")
    r = None if cfg.tau_recycle is None else float(cfg.tau_recycle)   # numpy 실수도 JSON에 쓸 수 있게
    curve = abstain_curve(pred["logits"], pred["y"], c2v, T, cfg.tau_grid, T_verdict=Tv, tau_recycle=r)
    return {**base, "decision_rule": "fixed_tau_recycle", "tau_recycle": r,
            "curve": curve, "tau": choose_tau(curve, cfg.target_misguide, cfg.min_gen_auto)}


CLASSES_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "labels_71385.json"


def recycle_curve(pred: dict, c2v: np.ndarray, T: float, T_verdict: float, grid, classes=None) -> pd.DataFrame:
    """재활용 기준 r마다 세 단계 안내 지표 (보류는 재활용 판정에만, τ=0). classes 기본값은 configs/labels_71385.json."""
    from src.common import guidance as gd
    grid = sorted(float(r) for r in grid)
    if not grid:
        raise ValueError("재활용 기준 r 후보(recycle_grid)가 없습니다.")
    classes = list(classes) if classes else load_classes(CLASSES_CONFIG)
    if len(classes) != pred["logits"].shape[1]:
        raise ValueError(f"클래스 수가 다릅니다: 설정 {len(classes)} / 로짓 {pred['logits'].shape[1]}")
    if not np.array_equal(class_to_verdict(classes), np.asarray(c2v)):
        raise ValueError("c2v가 클래스 설정(labels_71385.json)의 판정 순서와 다릅니다. classes를 함께 넘기세요.")
    cfg = gd.load_guidance(GUIDANCE_CONFIG)
    p17, pv = verdict_probs_calibrated(pred["logits"], c2v, T, T_verdict)
    rows = [gd.guidance_metrics(p17, pv, pred["y"], classes, cfg, 0.0, r) for r in grid]
    return pd.DataFrame(rows)[["tau_recycle", "severe_misguide", "state_gap", "general_to_recycle_all",
                               "recycle_coverage", "hold_rate", "tier_accuracy", "n_general", "n_severe", "n_said_recycle"]]


def choose_tau_recycle(pred: dict, c2v: np.ndarray, T: float, T_verdict: float, target: float, grid,
                       classes=None) -> dict:
    """심각 오안내 ≤ target이면서 '재활용' 안내가 한 건 이상인 r 중 가장 작은 값 (재활용 안내를 가장 덜 줄이는 값).
    비교는 반올림 전 비율(n_severe / n_general)로 한다. 없으면 그 조건 없이 심각 오안내가 가장 낮은 r(동점이면 작은 r)을
    고르고 met_target=False — 예: 기준선처럼 전부 보류해야 목표를 맞추는 모델. 반환에 그 r에서의 지표를 함께 담는다."""
    c = recycle_curve(pred, c2v, T, T_verdict, grid, classes)
    if (c["n_general"] == 0).all():
        return {"tau_recycle": None, "met_target": False, "target": target, "reason": "실제 일반쓰레기가 없음"}
    rate = c["n_severe"] / c["n_general"]
    ok = c[(rate <= target) & (c["n_said_recycle"] > 0)]
    if not ok.empty:
        row, met, reason = ok.iloc[0], True, None
    else:
        row = c.assign(_rate=rate).sort_values(["_rate", "tau_recycle"]).iloc[0]
        met, reason = False, "심각 오안내 ≤ 목표이면서 재활용을 안내하는 r 없음 (가장 낮은 r로 대체)"
    out = {k: (None if isinstance(v, float) and not math.isfinite(v) else (v.item() if hasattr(v, "item") else v))
           for k, v in row.to_dict().items() if not k.startswith("_")}
    for k in ("n_general", "n_severe", "n_said_recycle"):
        out[k] = int(row[k])
    return {**out, "tau_recycle": float(row["tau_recycle"]), "met_target": met, "target": target, "reason": reason}


def log_calibration(name: str, c: dict, log=print, note: str = "") -> None:
    """calibrate 결과 한 줄 요약 + 목표 미달 경고 (모든 모델 모듈·노트북 공통)."""
    head = f"[{name}] T = {c['T']:.3f}, 판정 온도 T_v = {c['T_verdict']:.3f}"
    if c.get("decision_rule") == "guidance_v1":
        rc = c.get("recycle_choice") or {}
        log(f"{head}, 재활용 기준 r = {c.get('tau_recycle')} (심각 오안내 {rc.get('severe_misguide')}, "
            f"재활용 안내 {rc.get('recycle_coverage')}, 보류 {rc.get('hold_rate')}), 다른 판정 τ = {c['tau'].get('tau')}")
        if not c["tau"].get("met_target"):
            log(f"  ⚠️ [{name}] {rc.get('reason') or '목표를 만족하는 재활용 기준이 없습니다.'}{note}")
    else:
        log(f"{head}, τ = {c['tau']}")
        if not c["tau"].get("met_target"):
            log(f"  ⚠️ [{name}] 목표 오안내율을 만족하는 τ가 없습니다{note}. 위 τ는 대안입니다.")


def report(pred: dict, c2v: np.ndarray, classes: list[str], cal: dict) -> dict:
    """한 평가 세트의 보정 전·후 지표, 선택한 τ에서의 자동 안내 성능, 품목별 오염 판별.
    cal에 T_verdict가 없으면(예전 형식) 1로 본다."""
    T, Tv, tau = cal["T"], cal.get("T_verdict", 1.0), cal["tau"].get("tau")
    tau_rec = cal.get("tau_recycle")              # 예전 형식(키 없음)이면 None = 대칭 규칙
    at_tau = None
    if tau is not None:
        at_tau = public(abstain_curve(pred["logits"], pred["y"], c2v, T, [tau], T_verdict=Tv,
                                     tau_recycle=tau_rec).to_dict("records")[0])
    return {
        "raw": public(evaluate(pred["logits"], pred["y"], c2v, classes=classes)),
        "calibrated": public(evaluate(pred["logits"], pred["y"], c2v, T, classes=classes, T_verdict=Tv)),
        "at_tau": at_tau, "T": T, "T_verdict": Tv, "calibration_method": cal.get("method", "class_T_v0"),
        "T_class_from": cal.get("T_class_from"), "tau": tau, "tau_recycle": tau_rec,
        "per_item": [public(r) for r in per_item_contamination(pred["logits"], pred["y"], c2v, classes, T).to_dict("records")],
        "guidance": guidance_report(pred, c2v, classes, T, Tv, tau, tau_rec),
    }


GUIDANCE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "guidance_v1.json"


def guidance_report(pred: dict, c2v: np.ndarray, classes: list[str], T: float, T_verdict: float,
                    tau: float | None, tau_recycle: float | None) -> dict:
    """세 단계 안내 기준 지표 (src/common/guidance.py). all = 보류 없이 모두 안내, at_tau = 선택한 τ·재활용 기준 적용."""
    from src.common import guidance as gd
    cfg = gd.load_guidance(GUIDANCE_CONFIG)
    p17, pv = verdict_probs_calibrated(pred["logits"], c2v, T, T_verdict)
    out = {"all": gd.guidance_metrics(p17, pv, pred["y"], classes, cfg)}
    if tau is not None:
        out["at_tau"] = gd.guidance_metrics(p17, pv, pred["y"], classes, cfg, tau, tau_recycle)
    return out


GAP_KEYS = ("verdict_macro_f1", "class_macro_f1", "general_to_recycle", "battery_recall", "ece_verdict")


def domain_gap(in_domain: dict, phone: dict, keys=GAP_KEYS) -> dict:
    """같은 환경(B test) − 휴대폰(phone_final). 양수면 휴대폰에서 그만큼 낮다(오안내율·ECE는 음수가 나빠짐)."""
    return {k: (round(in_domain[k] - phone[k], 4) if in_domain.get(k) is not None and phone.get(k) is not None else None)
            for k in keys}


# ───────────────────────── 저장 ─────────────────────────
def predictions_frame(pred: dict, classes: list[str], T: float, T_verdict: float = 1.0) -> pd.DataFrame:
    """p_<클래스> = 1단계(T) 보정 확률 (T·log(p)로 로짓 복원 가능), pv_<판정> = 2단계(T, T_verdict) 판정 확률."""
    p, pv = verdict_probs_calibrated(pred["logits"], class_to_verdict(classes), T, T_verdict)
    df = pd.DataFrame(p, columns=[f"p_{c}" for c in classes])
    df.insert(0, "object_id", pred["object_id"])
    df.insert(1, "y", [classes[i] for i in pred["y"]])
    df.insert(2, "pred", [classes[i] for i in p.argmax(1)])
    for v, name in enumerate(VERDICTS):
        df[f"pv_{name}"] = pv[:, v]
    return df


def sha256(path, chunk: int = 1 << 20) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def environment() -> dict:
    import platform
    import sklearn
    import torch
    import torchvision
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__,
            "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
