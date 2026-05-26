# -*- coding: utf-8 -*-
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import time
from datetime import timedelta
import cv2
cv2.setNumThreads(0)

from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

# ======================
# DDP utils
# ======================
def ddp_env():
    """Return (is_ddp, rank, local_rank, world_size)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and "LOCAL_RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        return (world_size > 1), rank, local_rank, world_size
    return False, 0, 0, 1


def ddp_setup_if_needed():
    is_ddp, rank, local_rank, world_size = ddp_env()
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
    return is_ddp, rank, local_rank, world_size


def ddp_cleanup_if_needed(is_ddp: bool):
    if is_ddp and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


@torch.no_grad()
def ddp_all_reduce_mean(x: float, device):
    """Average a scalar across ranks (for consistent printing/saving)."""
    if not (dist.is_available() and dist.is_initialized()):
        return float(x)
    t = torch.tensor([x], device=device, dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t = t / dist.get_world_size()
    return float(t.item())


# ======================
# Build good map utils
# ======================
def fast_patient_id_from_path(s: pd.Series) -> pd.Series:
    parts = s.str.replace("\\", "/", regex=False).str.split("/EndoVerse/", n=1, expand=True)
    tail = parts[1]
    seg = tail.str.split("/", n=4, expand=True)
    return seg[0] + "/" + seg[1] + "/" + seg[2] + "/" + seg[3]


def build_good_map_big_csv(csv_path, out_parquet=None, chunksize=2_000_000):
    good = {}
    usecols = ["img_path", "pred"]

    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize):
        chunk = chunk[chunk["pred"] == 1]
        if chunk.empty:
            continue

        chunk["img_path"] = chunk["img_path"].astype(str)
        chunk["patient_id"] = fast_patient_id_from_path(chunk["img_path"])

        for pid, paths in chunk.groupby("patient_id")["img_path"]:
            good.setdefault(pid, []).extend(paths.tolist())

    if out_parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = [(pid, p) for pid, ps in good.items() for p in ps]
        table = pa.Table.from_pylist(
            [{"patient_id": pid, "img_path": p} for pid, p in rows]
        )
        pq.write_table(table, out_parquet)

    return good


def fast_patient_id_from_path_external3(s: pd.Series) -> pd.Series:
    parts = s.str.replace("\\", "/", regex=False).str.split("/WUSONG/", n=1, expand=True)
    tail = parts[1]
    seg = tail.str.split("/", n=5, expand=True)
    return seg[0] + '/' + seg[1] + '/' + seg[2] + '/' + seg[3] + '/' + seg[4]


def build_good_map_big_csv_external(csv_path, out_parquet=None, chunksize=2_000_000):
    good = {}
    usecols = ["img_path", "pred"]

    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize):
        chunk = chunk[chunk["pred"] == 1]
        if chunk.empty:
            continue

        chunk["img_path"] = chunk["img_path"].astype(str)
        chunk["patient_id"] = fast_patient_id_from_path_external3(chunk["img_path"])


        for pid, paths in chunk.groupby("patient_id")["img_path"]:
            good.setdefault(pid, []).extend(paths.tolist())

    if out_parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = [(pid, p) for pid, ps in good.items() for p in ps]
        table = pa.Table.from_pylist(
            [{"patient_id": pid, "img_path": p} for pid, p in rows]
        )
        pq.write_table(table, out_parquet)

    return good


# ======================
# Reproducibility
# ======================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ======================
# Transforms
# ======================
def build_transforms(backbone: str):
    if backbone in ["resnet50", "effv2s"]:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        train_size = 224
        resize_size = 256

    elif backbone == "dinov2":
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        train_size = 518
        resize_size = 560

    elif backbone == "clip":
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
        train_size = 224
        resize_size = 256

    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    train_tf = transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomResizedCrop(train_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    val_tf = transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.CenterCrop(train_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    return train_tf, val_tf


class FastCropper:
    def __init__(self, crop_csv):
        df = pd.read_csv(crop_csv)
        df = df[df["ok"] == 1].copy()
        self.box = {
            str(p): (int(x1), int(y1), int(x2), int(y2))
            for p, x1, y1, x2, y2 in zip(
                df["img_path"], df["x1"], df["y1"], df["x2"], df["y2"]
            )
        }

    def crop(self, img_bgr, img_path):
        b = self.box.get(
            str(
                f"{img_path.split('/')[6]}/"
                f"{img_path.split('/')[7]}/"
                f"{img_path.split('/')[8]}/"
                f"{img_path.split('/')[9]}"
            )
        )
        if b is None:
            # print('[WARN] NO CROPPING!')
            return img_bgr
        x1, y1, x2, y2 = b
        h, w = img_bgr.shape[:2]
        x1 = max(0, min(x1, w - 1))
        x2 = max(1, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(1, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            return img_bgr
        return img_bgr[y1:y2, x1:x2]


# ======================
# Soft label target
# ======================
def soft_age_target(age_float, age_min, age_max, num_classes=101, std=3.0, device="cpu"):
    ages = torch.arange(age_min, age_max + 1, device=device, dtype=torch.float32)
    mu = torch.clamp(age_float, age_min, age_max)
    dist2 = (ages - mu) ** 2
    logits = -dist2 / (2 * (std ** 2))
    p = torch.softmax(logits, dim=0)
    return p


# ======================
# Metrics from distribution
# ======================
def dist_to_mu_sigma_entropy(p, age_min, age_max):
    ages = torch.arange(age_min, age_max + 1, device=p.device, dtype=p.dtype)
    mu = (p * ages).sum(dim=1)
    var = (p * (ages - mu.unsqueeze(1)) ** 2).sum(dim=1)
    sigma = torch.sqrt(var + 1e-12)
    entropy = -(p * (p.clamp_min(1e-12)).log()).sum(dim=1)
    return mu, sigma, entropy


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2) + 1e-12
    return 1.0 - ss_res / ss_tot


# ======================
# Train / Eval
# ======================
def make_split(df, seed=42, val_ratio=0.05):
    pids = df["id"].astype(str).unique().tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)
    n_val = int(len(pids) * val_ratio)
    val_pids = pids[:n_val]
    train_pids = pids[n_val:]
    return train_pids, val_pids


def build_age_map(filtered_df):
    g = filtered_df.groupby("id")["age"].mean()
    return {str(k): float(v) for k, v in g.items()}