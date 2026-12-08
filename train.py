"""
SUIM underwater semantic segmentation - training & evaluation script.

Dataset: SUIM (Islam et al., IROS 2020) - https://irvlab.cs.umn.edu/resources/suim-dataset
Expected layout (as downloaded):
    <data_root>/train_val/images/*.jpg   <data_root>/train_val/masks/*.bmp
    <data_root>/TEST/images/*.jpg        <data_root>/TEST/masks/*.bmp

Example:
    python train.py --data-root data/SUIM --arch Unet --encoder resnet34 --seed 0
    python train.py --data-root data/SUIM --arch Unet --encoder resnet34 --no-pretrained
    python train.py --data-root data/SUIM --arch DeepLabV3Plus --encoder resnet50 --preprocess clahe
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

# Class order follows the 3-bit RGB code in the SUIM masks: index = R*4 + G*2 + B
CLASSES = ["BW", "HD", "PF", "WR", "RO", "RI", "FV", "SR"]
CLASS_NAMES = ["Background/water", "Human divers", "Plants/sea-grass", "Wrecks/ruins",
               "Robots/instruments", "Reefs/invertebrates", "Fish/vertebrates", "Sea-floor/rocks"]
NUM_CLASSES = len(CLASSES)
PALETTE = np.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(NUM_CLASSES)], dtype=np.uint8) * 255
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------------------------------------------------------- data
def rgb_mask_to_index(mask_rgb: np.ndarray) -> np.ndarray:
    """SUIM masks are RGB with each channel ~0 or ~255 (JPEG/BMP noise -> threshold)."""
    bits = (mask_rgb > 127).astype(np.uint8)
    return (bits[..., 0] * 4 + bits[..., 1] * 2 + bits[..., 2]).astype(np.int64)


def index_to_rgb(mask_idx: np.ndarray) -> np.ndarray:
    return PALETTE[mask_idx]


def gray_world(img: np.ndarray) -> np.ndarray:
    """Gray-world white balance: scale each channel so its mean equals the global mean."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0) + 1e-6
    f *= means.mean() / means
    return np.clip(f, 0, 255).astype(np.uint8)


def clahe(img: np.ndarray) -> np.ndarray:
    """CLAHE on the L channel of LAB (contrast enhancement, keeps hue)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


PREPROCESS = {"none": lambda x: x, "grayworld": gray_world, "clahe": clahe,
              "grayworld+clahe": lambda x: clahe(gray_world(x))}


def find_pairs(split_dir: Path):
    img_dir, mask_dir = split_dir / "images", split_dir / "masks"
    masks = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    pairs, missing = [], 0
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        if p.stem in masks:
            pairs.append((p, masks[p.stem]))
        else:
            missing += 1
    if missing:
        print(f"[warn] {missing} images in {img_dir} have no matching mask - skipped")
    if not pairs:
        raise RuntimeError(f"No image/mask pairs found in {split_dir}")
    return pairs


class SUIMDataset(Dataset):
    def __init__(self, pairs, transform, preprocess="none", full_res_mask=False):
        self.pairs, self.transform = pairs, transform
        self.pre = PREPROCESS[preprocess]
        self.full_res_mask = full_res_mask

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img_p, mask_p = self.pairs[i]
        img = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(cv2.imread(str(mask_p)), cv2.COLOR_BGR2RGB)
        if mask_rgb.shape[:2] != img.shape[:2]:  # a few SUIM masks differ in size
            mask_rgb = cv2.resize(mask_rgb, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = rgb_mask_to_index(mask_rgb)
        img = self.pre(img)
        out = self.transform(image=img, mask=mask)
        x, y = out["image"], out["mask"].long()
        if self.full_res_mask:  # evaluate at original resolution
            return x, torch.from_numpy(mask), img_p.stem
        return x, y


def build_transforms(size):
    norm = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    train = A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.8, 1.2), translate_percent=(-0.1, 0.1), rotate=(-15, 15), p=0.5),
        A.RandomBrightnessContrast(0.2, 0.2, p=0.5),  # no hue jitter: would confound colour experiments
        norm, ToTensorV2(),
    ])
    evalt = A.Compose([A.Resize(size, size), norm, ToTensorV2()])
    return train, evalt


# --------------------------------------------------------------------------- metrics
def confusion(pred, target, n=NUM_CLASSES):
    k = target.view(-1) * n + pred.view(-1)
    return torch.bincount(k, minlength=n * n).view(n, n)


def scores(cm: torch.Tensor):
    cm = cm.double()
    tp = cm.diag()
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    present = cm.sum(1) > 0  # only average over classes that occur in the ground truth
    iou = tp / (tp + fp + fn).clamp(min=1)
    dice = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    return {
        "mIoU": iou[present].mean().item(),
        "mDice": dice[present].mean().item(),
        "pixel_acc": (tp.sum() / cm.sum()).item(),
        "IoU": {c: (iou[i].item() if present[i] else None) for i, c in enumerate(CLASSES)},
        "Dice": {c: (dice[i].item() if present[i] else None) for i, c in enumerate(CLASSES)},
    }


# --------------------------------------------------------------------------- training
class ComboLoss(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.ce = nn.CrossEntropyLoss()
        self.dice = smp.losses.DiceLoss(mode="multiclass")

    def forward(self, logits, y):
        if self.kind == "ce":
            return self.ce(logits, y)
        if self.kind == "dice":
            return self.dice(logits, y)
        return self.ce(logits, y) + self.dice(logits, y)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, amp, full_res=False):
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        with torch.autocast(device.type, enabled=amp):
            logits = model(x)
        if full_res:
            logits = nn.functional.interpolate(logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
        cm += confusion(logits.argmax(1), y)
    return scores(cm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--arch", default="Unet", help="any smp architecture: Unet, UnetPlusPlus, FPN, DeepLabV3Plus, ...")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--model-kwargs", default="{}",
                    help='JSON passed to your build_model() for ablations, e.g. \'{"colour_module": false}\'')
    ap.add_argument("--no-pretrained", action="store_true", help="train encoder from scratch")
    ap.add_argument("--preprocess", default="none", choices=list(PREPROCESS))
    ap.add_argument("--loss", default="ce+dice", choices=["ce", "dice", "ce+dice"])
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--name", default=None)
    ap.add_argument("--save-preds", type=int, default=12, help="number of test predictions to save as images")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    tag = "" if args.model_kwargs == "{}" else "_" + "_".join(
        f"{k}-{v}" for k, v in json.loads(args.model_kwargs).items())
    name = args.name or (f"{args.arch}{tag}_{args.encoder}_{'scratch' if args.no_pretrained else 'imnet'}"
                         f"_{args.preprocess}_{args.loss}_s{args.seed}")
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run: {name} on {device}")

    # Data: fixed train/val split (independent of run seed so every run sees the same split)
    root = Path(args.data_root)
    pairs = find_pairs(root / "train_val")
    rng = random.Random(1234)
    idx = list(range(len(pairs))); rng.shuffle(idx)
    n_val = int(len(pairs) * args.val_frac)
    val_pairs = [pairs[i] for i in idx[:n_val]]
    train_pairs = [pairs[i] for i in idx[n_val:]]
    test_pairs = find_pairs(root / "TEST")
    print(f"train={len(train_pairs)} val={len(val_pairs)} test={len(test_pairs)}")

    t_train, t_eval = build_transforms(args.img_size)
    dl_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_dl = DataLoader(SUIMDataset(train_pairs, t_train, args.preprocess), batch_size=args.batch_size,
                          shuffle=True, drop_last=True, **dl_kw)
    val_dl = DataLoader(SUIMDataset(val_pairs, t_eval, args.preprocess), batch_size=args.batch_size, **dl_kw)
    test_ds = SUIMDataset(test_pairs, t_eval, args.preprocess, full_res_mask=True)
    test_dl = DataLoader(test_ds, batch_size=1, num_workers=args.workers)

    if args.arch == "Custom":
        # Your own architecture: model.py must define build_model(num_classes, encoder, pretrained, **kwargs)
        import model as custom
        model = custom.build_model(num_classes=NUM_CLASSES, encoder=args.encoder,
                                   pretrained=not args.no_pretrained, **json.loads(args.model_kwargs)).to(device)
    else:
        model = getattr(smp, args.arch)(encoder_name=args.encoder,
                                         encoder_weights=None if args.no_pretrained else "imagenet",
                                         classes=NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    criterion = ComboLoss(args.loss)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl),
                                                pct_start=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    best, history, t0 = -1.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        val = evaluate(model, val_dl, device, amp)
        row = {"epoch": epoch, "train_loss": running / len(train_dl), "val_mIoU": val["mIoU"],
               "val_mDice": val["mDice"]}
        history.append(row)
        flag = ""
        if val["mIoU"] > best:
            best = val["mIoU"]
            torch.save(model.state_dict(), out_dir / "best.pt")
            flag = " *"
        print(f"ep {epoch:3d} loss {row['train_loss']:.4f} val mIoU {val['mIoU']:.4f} mDice {val['mDice']:.4f}{flag}")

    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)

    # Test with the best checkpoint, at original image resolution
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    test = evaluate(model, test_dl, device, amp, full_res=True)
    train_min = (time.time() - t0) / 60
    print(f"TEST mIoU {test['mIoU']:.4f} mDice {test['mDice']:.4f} pixel acc {test['pixel_acc']:.4f}")
    for c, n in zip(CLASSES, CLASS_NAMES):
        v = test["IoU"][c]
        print(f"  {c} {n:22s} IoU {v:.4f}" if v is not None else f"  {c} {n:22s} (absent)")

    summary = {"name": name, **{k: v for k, v in vars(args).items() if k not in ("data_root", "out", "name")},
               "params_M": round(n_params, 2), "train_min": round(train_min, 1), "best_val_mIoU": best,
               "test_mIoU": test["mIoU"], "test_mDice": test["mDice"], "test_pixel_acc": test["pixel_acc"],
               **{f"IoU_{c}": test["IoU"][c] for c in CLASSES}}
    (out_dir / "metrics.json").write_text(json.dumps({"summary": summary, "test": test}, indent=2))
    results = Path(args.out) / "results.csv"
    new = not results.exists()
    with open(results, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary.keys())
        if new:
            w.writeheader()
        w.writerow(summary)

    # Save qualitative examples: image | ground truth | prediction
    if args.save_preds:
        pred_dir = out_dir / "preds"; pred_dir.mkdir(exist_ok=True)
        model.eval()
        with torch.no_grad():
            for i in range(min(args.save_preds, len(test_ds))):
                x, y, stem = test_ds[i]
                img = cv2.cvtColor(cv2.imread(str(test_pairs[i][0])), cv2.COLOR_BGR2RGB)
                with torch.autocast(device.type, enabled=amp):
                    logits = model(x[None].to(device))
                logits = nn.functional.interpolate(logits.float(), size=y.shape, mode="bilinear", align_corners=False)
                pred = logits.argmax(1)[0].cpu().numpy()
                panel = np.concatenate([img, index_to_rgb(y.numpy()), index_to_rgb(pred)], axis=1)
                cv2.imwrite(str(pred_dir / f"{stem}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
