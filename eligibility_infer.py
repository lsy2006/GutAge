import torch
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import cv2
import torch.nn as nn
import csv
import torchvision.models as models
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import json
import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

cv2.setNumThreads(0)

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SafeImgDataset(Dataset):
    def __init__(self, img_paths, transform=None, save_debug=False):
        self.img_paths = img_paths
        self.transform = transform
        self.save_debug = save_debug

    def crop_content_area(self, image_bgr: np.ndarray):
        # image_bgr: HWC, BGR
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap = np.uint8(np.absolute(lap))

        norm = cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX)
        _, mask = cv2.threshold(norm, 15, 255, cv2.THRESH_BINARY)

        kernel = np.ones((15, 15), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return image_bgr

        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        pad = 10
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(image_bgr.shape[1] - x, w + 2 * pad)
        h = min(image_bgr.shape[0] - y, h + 2 * pad)

        cropped = image_bgr[y:y + h, x:x + w]
        return cropped

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = str(self.img_paths[idx])

        img_bgr = cv2.imread(path)

        if img_bgr is None:
            img_bgr = np.zeros((224, 224, 3), dtype=np.uint8)

        '''
        try:
            img_bgr = self.crop_content_area(img_bgr)
        except Exception as e:
            print("crop error:", path, e)
        '''

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img_rgb)

        if self.save_debug and idx == 0:
            img.save("out.png")

        if self.transform:
            img = self.transform(img)

        return img, path


def build_resnet18_binary(ckpt_path: str, device):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 2)
    model.to(device)

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"✅ Loaded ckpt: {ckpt_path}")
    return model


@torch.no_grad()
def infer_to_csv_stream(model, loader, out_csv="./datasets/train/use.csv", threshold=0.5):
    model.eval()
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["img_path", "pred", "prob_0", "prob_1"])
        writer.writeheader()

        for imgs, paths in tqdm(loader, desc="Infer"):
            imgs = imgs.to(device, non_blocking=True)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1)

            prob0 = probs[:, 0].detach().cpu().numpy()
            prob1 = probs[:, 1].detach().cpu().numpy()

            pred = (prob1 >= threshold).astype(np.int64)

            for p, yhat, p0, p1 in zip(paths, pred, prob0, prob1):
                writer.writerow({
                    "img_path": str(p),
                    "pred": int(yhat),
                    "prob_0": float(p0),
                    "prob_1": float(p1)
                })

    print(f"Saved -> {out_csv}")


ROOT = Path("<ROOT>")         
CSV_PATH = "./datasets/train/meta.csv"   
IMG_EXTS = (".jpg", ".jpeg", ".png", ".PNG", ".JPG") 

df = pd.read_csv(CSV_PATH)

filtered = df[(df["surg_type"] == "colonoscopy") & (df["norm"].astype(str) == "1")]
ids = filtered["img_dir_path"].dropna().astype(str).unique().tolist()
print("Filtered IDs:", len(ids))

img_files = []
missing = 0
empty = 0

for rel in ids:
    img_dir = ROOT / rel
    if not img_dir.exists():
        missing += 1
        continue

    files = []
    for ext in IMG_EXTS:
        files.extend(img_dir.glob(f"*{ext}"))

    if len(files) == 0:
        empty += 1
        continue

    img_files.extend([str(p) for p in sorted(files)])

print(f'{len(img_files)} images loaded!')

infer_ds = SafeImgDataset(img_files, transform=transform)
infer_dl = DataLoader(infer_ds, batch_size=512, shuffle=False, num_workers=16, pin_memory=False)

model = build_resnet18_binary("./checkpoints/best_resnet18_binary_with_crop.pth", device)
infer_to_csv_stream(model, infer_dl, out_csv="./datasets/train/use.csv", threshold=0.5)
