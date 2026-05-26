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

class PatientBagDataset(Dataset):
    def __init__(
        self,
        patient_ids,
        age_map,
        root: Path,
        k=32,
        use_k=True,
        fast_cropper=None,
        transform=None,
        exts=(".jpg", ".jpeg", ".JPG", ".JPEG", ".PNG", ".png"),
        good_map=None
    ):
        self.patient_ids = list(patient_ids)
        self.fast_cropper = fast_cropper
        self.age_map = age_map
        self.root = Path(root)
        self.k = int(k)
        self.use_k = use_k
        self.transform = transform
        self.exts = exts
        self.good_map = good_map

    def _list_imgs(self, patient_id: str):
        if self.good_map is not None:
            return self.good_map.get(patient_id, [])

        img_dir = self.root / patient_id / "img"
        if not img_dir.exists():
            return []
        files = []
        for ext in self.exts:
            files.extend(img_dir.glob(f"*{ext}"))
        return [str(p) for p in files]

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        age = float(self.age_map[pid])

        paths = self._list_imgs(pid)
        if len(paths) == 0:
            imgs = torch.zeros((self.k, 3, 224, 224), dtype=torch.float32)
            return imgs, torch.tensor(age, dtype=torch.float32), pid
        
        if self.use_k:
            if len(paths) >= self.k:
                chosen = random.sample(paths, self.k)
            else:
                chosen = [random.choice(paths) for _ in range(self.k)]
        else:
            chosen = paths

        bag = []
        for p in chosen:
            img_bgr = cv2.imread(p)
            if img_bgr is None:
                img_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                try:
                    img_bgr = self.fast_cropper.crop(img_bgr, p)
                except Exception:
                    pass
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            img = Image.fromarray(img_rgb)
            if self.transform is not None:
                img = self.transform(img)
            bag.append(img)

        bag = torch.stack(bag, dim=0)
        return bag, torch.tensor(age, dtype=torch.float32), pid

class PatientBagDataset_external3(Dataset):
    def __init__(
        self,
        patient_ids,
        age_map,
        root: Path,
        k=32,
        use_k=True,
        fast_cropper=None,
        transform=None,
        exts=(".jpg", ".jpeg", ".JPG", ".JPEG", ".PNG", ".png"),
        good_map=None
    ):
        self.patient_ids = list(patient_ids)
        self.fast_cropper = fast_cropper
        self.age_map = age_map
        self.root = Path(root)
        self.k = int(k)
        self.use_k = use_k
        self.transform = transform
        self.exts = exts
        self.good_map = good_map

    def _list_imgs(self, patient_id: str):
        if self.good_map is not None:
            return self.good_map.get(patient_id, [])

        img_dir = self.root / patient_id  # / "img"
        if not img_dir.exists():
            return []
        files = []
        for ext in self.exts:
            files.extend(img_dir.glob(f"*{ext}"))
        return [str(p) for p in files]

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        age = float(self.age_map[pid])

        paths = self._list_imgs(pid)
        if len(paths) == 0:
            imgs = torch.zeros((self.k, 3, 224, 224), dtype=torch.float32)
            return imgs, torch.tensor(age, dtype=torch.float32), pid
        
        if self.use_k:
            if len(paths) >= self.k:
                chosen = random.sample(paths, self.k)
            else:
                chosen = [random.choice(paths) for _ in range(self.k)]
        else:
            chosen = paths

        bag = []
        for p in chosen:
            img_bgr = cv2.imread(p)
            if img_bgr is None:
                img_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                try:
                    img_bgr = self.fast_cropper.crop(img_bgr, p)
                except Exception:
                    pass
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            img = Image.fromarray(img_rgb)
            if self.transform is not None:
                img = self.transform(img)
            bag.append(img)

        bag = torch.stack(bag, dim=0)
        return bag, torch.tensor(age, dtype=torch.float32), pid


