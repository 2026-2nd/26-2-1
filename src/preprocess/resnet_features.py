"""ResNet18 특징 추출 — crop 사진 1장을 사전학습 ResNet18이 보는 숫자 512개로 바꾼다 (로지스틱·SVM·RF 공용).

from src.preprocess import resnet_features as rf_
info = rf_.build(paths.processed_dir() / "crops", "/content/crops_work", paths.processed_dir() / "resnet_features")

무엇을 하나
- ImageNet으로 미리 학습된 torchvision ResNet18(IMAGENET1K_V1, `src/models/resnet18.py`의 미세조정과 같은 가중치)을
  **학습시키지 않고 그대로** 쓴다. 마지막 분류층(fc) 바로 앞, 평균 풀링 출력 512개를 특징으로 저장한다.
  비유하면 "사진을 많이 본 전문가에게 사진 설명(숫자 512개)만 받아 적는 것"이고, 판단은 그 숫자를 받은 분류기가 한다.
- 입력: crop 전처리 결과 `processed/crops/crops_final.csv.gz`와 `<split>.zip`(224×224 crop).
  행 선택·순서·키는 수작업 특징(`hand_features.py`)과 똑같다 → 같은 행으로 "수작업 특징 vs ResNet18 특징"을 비교할 수 있다.
- 입력 변환은 ResNet18 평가 때와 같다: 224×224 그대로 → [0,1] → ImageNet 평균·표준편차로 정규화. 증강(뒤집기·색 변화)은 하지 않는다.
- 학습하는 단계가 없으므로 train·val·test 사이에 정보가 새지 않는다. 스케일링은 각 분류기가 train에만 fit한다.
- 출력: `processed/resnet_features/resnet18_v1/<split>.npz` (Drive. Git에 올리지 않음)
      keys = split/path(행 고유 키), object_id, class_id, X (n × 512, float32) + `meta.json`
  수작업 특징과 파일 형식이 같아서 모델 쪽 load_features를 같은 방식으로 쓴다.
- GPU가 있으면 GPU로, 없으면 CPU로 계산한다 (GPU: 전체 몇 분, CPU: 수십 분).
- 특징 정의(모델·층·입력 변환)를 바꾸면 FEATURE_VERSION을 올리고 다른 폴더에 저장한다 (예전 결과를 덮지 않음).
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import hand_features as hf   # 행 선택·키·zip 복사·해시는 수작업 특징과 똑같이 쓴다

FEATURE_VERSION = "resnet18_v1"
N_FEATURES = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)   # src/models/resnet18.py와 같은 값
IMAGENET_STD = (0.229, 0.224, 0.225)
MAIN_SPLITS = hf.MAIN_SPLITS        # ("train", "val", "test")
PHONE_SPLITS = hf.PHONE_SPLITS      # ("phone_tune", "phone_final", "phone_train")


def build_backbone(pretrained: bool = True):
    """사전학습 ResNet18에서 마지막 분류층(fc)을 떼어 낸다 → 출력이 512차원 특징."""
    import torch
    from torchvision.models import ResNet18_Weights, resnet18
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = torch.nn.Identity()
    return model.eval()


class _ZipImages:
    """한 split zip 안의 crop JPEG를 rows 순서대로 읽는다 (프로세스마다 zip을 따로 연다)."""

    def __init__(self, paths: list[str], zip_path):
        from torchvision import transforms as T
        self.paths, self.zip_path = list(paths), str(zip_path)
        self.tf = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self._zf, self._pid = None, None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import os
        from PIL import Image
        if self._pid != os.getpid():
            self._zf, self._pid = zipfile.ZipFile(self.zip_path), os.getpid()
        img = Image.open(io.BytesIO(self._zf.read(self.paths[i]))).convert("RGB")
        if img.size != (224, 224):
            img = img.resize((224, 224))
        return self.tf(img)

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_zf"], s["_pid"] = None, None
        return s


def extract_split(rows: pd.DataFrame, zip_path, model, device: str, batch_size: int = 256,
                  num_workers: int = 2, log=print, every: int = 20) -> np.ndarray:
    """한 split의 행(rows 순서)에 대해 512차원 특징 행렬을 만든다."""
    import torch
    from torch.utils.data import DataLoader
    loader = DataLoader(_ZipImages(rows["path"].tolist(), zip_path), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers, pin_memory=(device == "cuda"))
    out, t0 = [], time.time()
    with torch.no_grad():
        for b, x in enumerate(loader, 1):
            out.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
            if b % every == 0:
                log(f"  {min(b * batch_size, len(rows)):,}/{len(rows):,}  ({time.time() - t0:.0f}초)")
    X = np.concatenate(out).astype(np.float32) if out else np.zeros((0, N_FEATURES), np.float32)
    assert X.shape == (len(rows), N_FEATURES), X.shape
    return X


def build(crops_dir, work_dir, out_dir, splits=MAIN_SPLITS + PHONE_SPLITS, max_per_class: int | None = None,
          seed: int = 42, overwrite: bool = False, batch_size: int = 256, num_workers: int = 2,
          pretrained: bool = True, log=print) -> dict:
    """split마다 특징을 뽑아 out_dir/resnet18_v1/<split>.npz와 meta.json에 저장한다.
    max_per_class: 빠른 확인용 (split·클래스마다 최대 개수). 이때는 out_dir 이름에 _partial을 붙여 전체 결과와 섞지 않는다."""
    import torch
    import torchvision
    out_dir = Path(out_dir)
    if max_per_class:
        out_dir = out_dir.with_name(out_dir.name + f"_partial{max_per_class}")
    out_dir = out_dir / FEATURE_VERSION
    out_dir.mkdir(parents=True, exist_ok=True)
    df = hf.load_rows(crops_dir, splits)
    if max_per_class:
        df = pd.concat([g.sample(n=min(len(g), max_per_class), random_state=seed)
                        for _, g in df.groupby(["split", "class_id"], sort=True)]).reset_index(drop=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"계산 장치: {device}" + ("" if device == "cuda" else "  (GPU가 없어 느립니다. 런타임 유형을 GPU로 바꾸면 빨라요)"))
    torch.manual_seed(seed)
    model = build_backbone(pretrained).to(device)
    meta = {"feature_version": FEATURE_VERSION, "n_features": N_FEATURES,
            "backbone": "torchvision resnet18, IMAGENET1K_V1" if pretrained else "resnet18 (무작위 가중치, 시험용)",
            "layer": "avgpool 출력 (fc 직전, 학습 안 함)", "input": "224x224 crop, ImageNet 평균·표준편차 정규화, 증강 없음",
            "torch": torch.__version__, "torchvision": torchvision.__version__, "device": device,
            "source": "processed/crops/crops_final.csv.gz",
            "crops_final_sha256": hf._sha256(Path(crops_dir) / "crops_final.csv.gz"),
            "max_per_class": max_per_class, "seed": seed, "splits": {}}
    meta_path = out_dir / "meta.json"
    if meta_path.exists():   # 예전에 만든 split 기록은 남긴다 (일부 split만 다시 돌려도 meta가 지워지지 않게)
        meta["splits"].update(json.loads(meta_path.read_text(encoding="utf-8")).get("splits", {}))
    for s in splits:
        rows = df[df["split"] == s]
        dst = out_dir / f"{s}.npz"
        if rows.empty:
            log(f"[{s}] 행이 없어 건너뜀")
            continue
        if dst.exists() and not overwrite:
            log(f"[{s}] 이미 있음 → 건너뜀 ({dst}). 다시 만들려면 overwrite=True")
        else:
            log(f"[{s}] {len(rows):,}장 특징 추출")
            zp = hf.local_copy(Path(crops_dir) / f"{s}.zip", work_dir)
            X = extract_split(rows, zp, model, device, batch_size=batch_size, num_workers=num_workers, log=log)
            np.savez(dst, keys=np.array(hf.row_keys(rows)), object_id=rows["object_id"].astype(str).to_numpy(),
                     class_id=rows["class_id"].to_numpy(), X=X)
            log(f"  저장: {dst}  {X.shape}")
        meta["splits"][s] = int(len(rows))
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"out_dir": out_dir, **meta}
