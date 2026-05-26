import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

import cv2
cv2.setNumThreads(0)
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from models.model import AttentionMIL
from dataset import * 
from utils import *

# ======================
# Config
# ======================
ROOT = Path("TEST_ROOT")
TEST_CSV = "./datasets/test/meta.csv"        
GOOD_CSV = "./datasets/test/use.csv"          
USE_GOOD_MAP = True                    

CKPT_PATH = "./checkpoints/best_abmil_effv2s_K32_C100_70W1.0_80W1.0.pth" 

BACKBONE = "effv2s"   # "resnet50"/"effv2s"
K = 100

AGE_MIN, AGE_MAX = 1, 100
NUM_CLASSES = AGE_MAX - AGE_MIN + 1

BATCH_SIZE = 1
NUM_WORKERS = 16
SOFT_LABEL_STD = 3.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================
# Transforms
# ======================
val_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406),
                         (0.229, 0.224, 0.225))
])

# ======================
# Test
# ======================
@torch.no_grad()
def test(model, loader, soft_std=3.0, save_csv="./results/patient_level_predictions.csv"):
    model.eval()
    losses = []

    y_true, y_pred = [], []
    sigmas, entropies, pids = [], [], []

    for bags, ages, pid in tqdm(loader, desc="Test"):
        bags = bags.to(device, non_blocking=True)
        ages = ages.to(device, non_blocking=True)

        targets = torch.stack([soft_age_target(a, AGE_MIN, AGE_MAX, NUM_CLASSES, std=soft_std, device=device) for a in ages], dim=0)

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
        pids.extend(list(pid))

    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    mae = float(np.mean(np.abs(y_pred - y_true)))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    r2 = float(r2_score(y_true, y_pred))
    mean_sigma = float(np.mean(sigmas))
    mean_entropy = float(np.mean(entropies))
    mean_kl = float(np.mean(losses))

    out = pd.DataFrame({
        "id": pids,
        "age": y_true,
        "pred_mu": y_pred,
        "pred_sigma": np.array(sigmas, dtype=float),
        "entropy": np.array(entropies, dtype=float),
        "abs_error": np.abs(y_pred - y_true),
        "error": (y_pred - y_true),
    })
    os.makedirs(Path(save_csv).parent, exist_ok=True)
    out.to_csv(save_csv, index=False)

    print("\n========== Test metrics (patient-level) ==========")
    print(f"KL (soft NLL): {mean_kl:.4f}")
    print(f"MAE          : {mae:.2f}")
    print(f"RMSE         : {rmse:.2f}")
    print(f"R2           : {r2:.3f}")
    print(f"MeanSigma    : {mean_sigma:.2f}")
    print(f"Entropy      : {mean_entropy:.2f}")
    print(f"✅ Saved predictions -> {save_csv}")

    return {
        "kl": mean_kl, "mae": mae, "rmse": rmse, "r2": r2,
        "mean_sigma": mean_sigma, "entropy": mean_entropy
    }


def build_age_map(filtered_df):
    g = filtered_df.groupby("id")["age"].mean()
    return {str(k): float(v) for k, v in g.items()}


def main():
    df = pd.read_csv(TEST_CSV).dropna(subset=["age"])
    print(len(df))
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df[df["age"].notna()].copy()
    df = df[(df["surg_type"] == "colonoscopy") & (df["norm"].astype(str) == "1")]
    df = df[(df["age"] >= AGE_MIN) & (df["age"] <= AGE_MAX)]
    df["id"] = df["id"].astype(str)

    age_map = build_age_map(df)
    test_pids = list(age_map.keys())
    print("Test patients:", len(test_pids))
    
    good_map = build_good_map_big_csv_external(GOOD_CSV, chunksize=1_000_000)
    test_pids = [pid for pid in test_pids if len(good_map.get(pid, [])) >= 1]
    print("Test patients (with good frames):", len(test_pids))

    cropper = None
    test_ds = PatientBagDataset(test_pids, age_map, ROOT, k=K, use_k=False, fast_cropper=cropper, transform=val_tf, good_map=good_map)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

    model = AttentionMIL(backbone=BACKBONE, num_classes=NUM_CLASSES, pretrained=False).to(device)
    assert os.path.exists(CKPT_PATH), f"ckpt not found: {CKPT_PATH}"
    state = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(state)
    print(f"✅ Loaded ckpt: {CKPT_PATH}")

    test(model, test_dl, soft_std=SOFT_LABEL_STD, save_csv="./results/results.csv")


if __name__ == "__main__":
    main()
