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


class AttentionMIL(nn.Module):
    def __init__(self, backbone="resnet50", num_classes=100, pretrained=True, attn_dim=512):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = backbone
        self.is_clip = False

        if backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.encoder = net

        elif backbone == "effv2s":
            weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_v2_s(weights=weights)
            feat_dim = net.classifier[-1].in_features
            net.classifier[-1] = nn.Identity()
            self.encoder = net

        elif backbone == "dinov2":
            import timm
            model_name = "vit_small_patch14_dinov2.lvd142m"
            net = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
            feat_dim = net.num_features
            self.encoder = net

        elif backbone == "clip":
            import open_clip
            clip_model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-16",
                pretrained="openai" if pretrained else None
            )
            self.encoder = clip_model
            self.is_clip = True

            if hasattr(clip_model.visual, "output_dim"):
                feat_dim = int(clip_model.visual.output_dim)
            else:
                feat_dim = 512

        else:
            raise ValueError("backbone must be resnet50 / effv2s / dinov2 / clip")

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
        )

        self.attn = nn.Sequential(
            nn.Linear(1024, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1)
        )

        self.head = nn.Linear(1024, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _encode(self, x):
        if self.is_clip:
            return self.encoder.encode_image(x)
        return self.encoder(x)

    def forward(self, x):
        """
        x: [B, K, C, H, W]
        return:
            logits: [B, num_classes]
            w:      [B, K]
        """
        B, K, C, H, W = x.shape
        x = x.view(B * K, C, H, W)

        feats = self._encode(x)              # [B*K, feat_dim]
        feats = self.classifier(feats)       # [B*K, 1024]
        feats = feats.view(B, K, 1024)       # [B, K, 1024]

        a = self.attn(feats).squeeze(-1)     # [B, K]
        w = torch.softmax(a, dim=1)          # [B, K]

        bag_feat = torch.sum(w.unsqueeze(-1) * feats, dim=1)  # [B, 1024]
        logits = self.head(bag_feat)         # [B, num_classes]

        return logits, w