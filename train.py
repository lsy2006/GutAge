# -*- coding: utf-8 -*-
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
import time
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

from models.model import AttentionMIL, OldAttentionMIL
from dataset import PatientBagDataset
from utils import *

# ======================
# Config
# ======================
ROOT = Path("ROOT")
CSV_PATH = "./datasets/train/meta.csv"
USE_CSV = "./datasets/train/use.csv"
CROP_CSV = "./datasets/train/crop_boxes.csv"

SAVE_DIR = Path("./checkpoints")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE = "effv2s"
K = 32
AGE_MIN, AGE_MAX = 1, 100
NUM_CLASSES = AGE_MAX - AGE_MIN + 1

BATCH_SIZE = 8
NUM_WORKERS = 32
EPOCHS = 20
LR = 1e-4
WEIGHT_DECAY = 1e-4
SEED = 42

SOFT_LABEL_STD = 3.0
USE_MIXED_PRECISION = False

USE_AGE_WEIGHTING = True
AGE_W_70 = 1.0   # weights of 70-79
AGE_W_80 = 1.0   # weights of 80+


def get_age_sample_weights(ages: torch.Tensor) -> torch.Tensor:
    """
    ages: [B] float tensor on device
    return: [B] weights
    """
    w = torch.ones_like(ages, dtype=torch.float32, device=ages.device)
    if not USE_AGE_WEIGHTING:
        return w

    w = torch.where(ages >= 70, torch.full_like(w, AGE_W_70), w)
    w = torch.where(ages >= 80, torch.full_like(w, AGE_W_80), w)
    return w

def train_one_epoch(model, loader, optimizer, device, scaler=None):
    model.train()
    losses = []

    for bags, ages, _ in tqdm(loader, desc="Train", leave=False, disable=False):
        bags = bags.to(device, non_blocking=True)
        ages = ages.to(device, non_blocking=True)

        targets = torch.stack(
            [soft_age_target(a, AGE_MIN, AGE_MAX, NUM_CLASSES, SOFT_LABEL_STD, device=device) for a in ages],
            dim=0
        )

        sample_w = get_age_sample_weights(ages)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits, _ = model(bags)
                logp = F.log_softmax(logits, dim=1)

                kl_per_class = F.kl_div(logp, targets, reduction="none")
                kl_per_sample = kl_per_class.sum(dim=1)
                loss = (kl_per_sample * sample_w).sum() / sample_w.sum().clamp_min(1e-12)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, _ = model(bags)
            logp = F.log_softmax(logits, dim=1)

            kl_per_class = F.kl_div(logp, targets, reduction="none")
            kl_per_sample = kl_per_class.sum(dim=1)
            loss = (kl_per_sample * sample_w).sum() / sample_w.sum().clamp_min(1e-12)

            loss.backward()
            optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses)) if len(losses) else 0.0


@torch.no_grad()
def eval_one_epoch(model, loader, device):
    model.eval()
    losses = []

    y_true, y_pred = [], []
    sigmas, entropies = [], []

    for bags, ages, _ in tqdm(loader, desc="Val", leave=False, disable=False):
        bags = bags.to(device, non_blocking=True)
        ages = ages.to(device, non_blocking=True)

        targets = torch.stack(
            [soft_age_target(a, AGE_MIN, AGE_MAX, NUM_CLASSES, SOFT_LABEL_STD, device=device) for a in ages],
            dim=0
        )

        logits, _ = model(bags)
        logp = F.log_softmax(logits, dim=1)
        loss = F.kl_div(logp, targets, reduction="batchmean")  
        losses.append(loss.item())

        p = torch.softmax(logits, dim=1)
        mu, sigma, ent = dist_to_mu_sigma_entropy(p, AGE_MIN, AGE_MAX)

        y_true.extend(ages.cpu().numpy().tolist())
        y_pred.extend(mu.cpu().numpy().tolist())
        sigmas.extend(sigma.cpu().numpy().tolist())
        entropies.extend(ent.cpu().numpy().tolist())

    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    mae = float(np.mean(np.abs(y_pred - y_true))) if len(y_true) else 0.0
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2))) if len(y_true) else 0.0
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) else 0.0
    mean_sigma = float(np.mean(sigmas)) if len(sigmas) else 0.0
    mean_entropy = float(np.mean(entropies)) if len(entropies) else 0.0

    return (
        float(np.mean(losses)) if len(losses) else 0.0,
        mae,
        rmse,
        r2,
        mean_sigma,
        mean_entropy,
    )


# ======================
# Main
# ======================
def main():
    is_ddp, rank, local_rank, world_size = ddp_setup_if_needed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    set_seed(SEED)

    if is_main_process(rank):
        print("=====================================START=====================================")
        if is_ddp:
            print(f"DDP ON | world_size={world_size} rank={rank} local_rank={local_rank} device={device}")
        else:
            print(f"DDP OFF | device={device}")

    df = pd.read_csv(CSV_PATH).dropna(subset=["age"])
    df = df[(df["surg_type"] == "colonoscopy") & (df["norm"].astype(str) == "1")]
    df = df[(df["age"] >= AGE_MIN) & (df["age"] <= AGE_MAX)]
    df["id"] = df["id"].astype(str)

    age_map = build_age_map(df)
    all_pids = list(age_map.keys())

    if is_main_process(rank):
        print("Total patients:", len(all_pids))

    good_map = build_good_map_big_csv(USE_CSV, chunksize=1_000_000)

    train_pids, val_pids = make_split(df, seed=SEED, val_ratio=0.05)
    min_frames = 1
    train_pids = [pid for pid in train_pids if len(good_map.get(pid, [])) >= min_frames]
    val_pids = [pid for pid in val_pids if len(good_map.get(pid, [])) >= min_frames]

    if is_main_process(rank):
        print(f"Train patients={len(train_pids)} | Val patients={len(val_pids)} | K={K}")

    cropper = FastCropper(CROP_CSV) # if no need to crop, use None
    train_tf, val_tf = build_transforms(BACKBONE)

    train_ds = PatientBagDataset(
        train_pids,
        age_map,
        ROOT,
        k=K,
        fast_cropper=cropper,
        transform=train_tf,
        good_map=good_map
    )

    val_ds = PatientBagDataset(
        val_pids,
        age_map,
        ROOT,
        k=K,
        fast_cropper=cropper,
        transform=val_tf,
        good_map=good_map
    )

    if is_ddp:
        train_sampler = DistributedSampler(train_ds, shuffle=True, drop_last=False)
        val_sampler = DistributedSampler(val_ds, shuffle=False, drop_last=False)
        train_shuffle = False
        val_shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        train_shuffle = True
        val_shuffle = False

    train_dl = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=val_shuffle,
        sampler=val_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True
    )

    model = AttentionMIL(backbone=BACKBONE, num_classes=NUM_CLASSES, pretrained=True).to(device)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler() if (USE_MIXED_PRECISION and device.type == "cuda") else None

    best_val_mae = 1e9
    best_path = SAVE_DIR / f"best_abmil_{BACKBONE}_K{K}_C{NUM_CLASSES}_70W{AGE_W_70}_80W{AGE_W_80}.pth"

    for epoch in range(1, EPOCHS + 1):
        if is_ddp:
            train_sampler.set_epoch(epoch)

        tr_loss = train_one_epoch(model, train_dl, optimizer, device=device, scaler=scaler)
        val_loss, val_mae, val_rmse, val_r2, mean_sigma, mean_entropy = eval_one_epoch(
            model, val_dl, device=device
        )
        scheduler.step()

        tr_loss_g = ddp_all_reduce_mean(tr_loss, device)
        val_loss_g = ddp_all_reduce_mean(val_loss, device)
        val_mae_g = ddp_all_reduce_mean(val_mae, device)
        val_rmse_g = ddp_all_reduce_mean(val_rmse, device)
        val_r2_g = ddp_all_reduce_mean(val_r2, device)
        mean_sigma_g = ddp_all_reduce_mean(mean_sigma, device)
        mean_entropy_g = ddp_all_reduce_mean(mean_entropy, device)

        if is_main_process(rank):
            print(
                f"[Epoch {epoch:02d}/{EPOCHS}] "
                f"TrainKL={tr_loss_g:.4f} | ValKL={val_loss_g:.4f} "
                f"MAE={val_mae_g:.2f} RMSE={val_rmse_g:.2f} R2={val_r2_g:.3f} "
                f"MeanSigma={mean_sigma_g:.2f} Entropy={mean_entropy_g:.2f} "
                f"| AgeW(on={USE_AGE_WEIGHTING},70+={AGE_W_70},80+={AGE_W_80})"
            )

            if val_mae_g < best_val_mae:
                best_val_mae = val_mae_g
                state = model.module.state_dict() if is_ddp else model.state_dict()
                torch.save(state, best_path)
                print(f"✅ Saved best -> {best_path} (Val MAE={best_val_mae:.2f})")

    if is_main_process(rank):
        print("Done. Best Val MAE:", best_val_mae, "| ckpt:", best_path)
    ddp_cleanup_if_needed(is_ddp)


if __name__ == "__main__":
    main()

# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 1train_dualcard.py
# CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 torchrun --nproc_per_node=2 1train_dualcard.py