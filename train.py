# Minimal SUIM segmentation training script.
# Steps: 1) load data  2) build model  3) train  4) test

from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp

# ---------------- settings ----------------
DATA = Path("data/SUIM")
SIZE = 256          # images are resized to SIZE x SIZE
EPOCHS = 40
BATCH = 8
NUM_CLASSES = 8
SEED = 2
WORKERS = 6
ARCH = "Unet"

# ---------------- 1) data ----------------
def mask_to_classes(mask_rgb):
    # SUIM masks use 8 colours. Each of R, G, B is either 0 or 255,
    # so the colour gives a class number 0-7:  class = 4*R + 2*G + 1*B
    bits = (mask_rgb > 127).astype(np.int64)
    return bits[..., 0] * 4 + bits[..., 1] * 2 + bits[..., 2]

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

class SUIM(Dataset):
    def __init__(self, folder, train=False):
        self.images = sorted((folder / "images").glob("*.jpg"))
        self.mask_dir = folder / "masks"
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img_path = self.images[i]
        mask_path = self.mask_dir / (img_path.stem + ".bmp")

        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)

        mask = cv2.cvtColor(cv2.imread(str(mask_path)), cv2.COLOR_BGR2RGB)

        img = cv2.resize(img, (SIZE, SIZE))
        mask = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)  # nearest: keep exact colours
        mask = mask_to_classes(mask)

        if self.train and np.random.rand() < 0.5:  # simple augmentation: random horizontal flip
            img, mask = img[:, ::-1], mask[:, ::-1]

        # normalise with ImageNet statistics (what the pretrained encoder was trained on previously using ImageNet)
        img = (img / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        img = torch.tensor(img.transpose(2, 0, 1).copy(), dtype=torch.float32)  # (H,W,3) -> (3,H,W)
        mask = torch.tensor(mask.copy(), dtype=torch.long)
        return img, mask

# ---------------- metric: mean IoU ----------------
@torch.no_grad()
def mean_iou(model, loader, device):
    model.eval()
    inter = torch.zeros(NUM_CLASSES)
    union = torch.zeros(NUM_CLASSES)
    for img, mask in loader:
        pred = model(img.to(device)).argmax(dim=1).cpu()  # (B,8,H,W) -> class per pixel (B,H,W)
        for c in range(NUM_CLASSES):
            inter[c] += ((pred == c) & (mask == c)).sum()
            union[c] += ((pred == c) | (mask == c)).sum()
    iou = inter / union
    return iou[union > 0].mean().item(), iou  # average over classes that appear

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    full = SUIM(DATA / "train_val", train=True)
    n_val = int(0.15 * len(full))
    train_set, val_set = random_split(full, [len(full) - n_val, n_val], generator=torch.Generator().manual_seed(0))
    # (note: val images also get random flips here - fine for a first version)
    test_set = SUIM(DATA / "TEST")

    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True,
                          num_workers=WORKERS, pin_memory=True, persistent_workers=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=BATCH,
                        num_workers=WORKERS, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_set, batch_size=BATCH, num_workers=WORKERS)
    print(f"train {len(train_set)}, val {len(val_set)}, test {len(test_set)} images")


    # ---------------- 2) model ----------------
    # Later: replace this line with your own model from model.py
    model = getattr(smp, ARCH)(encoder_name="resnet34", encoder_weights="imagenet", classes=NUM_CLASSES).to(device)
    print(ARCH, "parameters:", sum(p.numel() for p in model.parameters()) / 1e6, "million")
    ce = nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass")

    def loss_fn(pred, mask):
        return ce(pred, mask) + dice(pred, mask)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# ---------------- 3) train ----------------
    best = 0
    ckpt = f"best_{ARCH}_seed{SEED}.pt"

    for epoch in range(EPOCHS):
        model.train()
        total = 0
        for img, mask in train_loader:
            img, mask = img.to(device), mask.to(device)
            loss = loss_fn(model(img), mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()

        val_miou, _ = mean_iou(model, val_loader, device)
        print(f"epoch {epoch + 1}: loss {total / len(train_loader):.3f}, val mIoU {val_miou:.3f}")
        if val_miou > best:  # keep the best model
            best = val_miou
            torch.save(model.state_dict(), ckpt)


    # ---------------- 4) test ----------------
    model.load_state_dict(torch.load(ckpt))
    test_miou, per_class = mean_iou(model, test_loader, device)
    print(f"TEST mIoU: {test_miou:.3f}")
    for name, v in zip(["water", "divers", "plants", "wrecks", "robots", "reefs", "fish", "seafloor"], per_class):
        print(f"  {name:9s} IoU {v:.3f}")