from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp

def preprocess(img, mode = "none"):
    if(mode == "none"):
        return img
    elif(mode == "clahe"):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)             # 1. RGB -> LAB
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])               # 2. CLAHE on L only
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)  
        return img           # 3. back to RGB
    elif mode == "grayworld":
        f = img.astype(np.float32)               # 1. float, so multiplying doesn't overflow
        means = f.reshape(-1, 3).mean(axis=0)    # 2. average of R, G and B: 3 numbers
        target = means.mean()                    # 3. the grey level all channels should have
        f = f * (target / means)                 # 4. scale each channel to that level
        img = np.clip(f, 0, 255).astype(np.uint8)  # 5. back to valid 0-255 integers
        return img
    elif mode == "combo":
        img = preprocess(img, "grayworld")   # first fix the colours
        img = preprocess(img, "clahe")       # then boost the contrast
        return img


img = cv2.cvtColor(cv2.imread("data/SUIM/TEST/images/d_r_58_.jpg"), cv2.COLOR_BGR2RGB)
both = np.concatenate([img, preprocess(img, "clahe")], axis=1)
both2 = np.concatenate([both, preprocess(img, "grayworld")], axis=1)
both3 = np.concatenate([both2, preprocess(img, "combo")], axis=1)
cv2.imwrite("clahe_grayworld_combo_check.png", cv2.cvtColor(both3, cv2.COLOR_RGB2BGR))