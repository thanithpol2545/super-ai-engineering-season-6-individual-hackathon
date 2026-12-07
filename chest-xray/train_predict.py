# %% [markdown]
# # Super AI Engineer SS6 - Chest Disease Detection
#
# Kaggle-ready PyTorch baseline for multi-label chest X-ray classification.
#
# Expected input files:
# - `train.csv`
# - `test_submission.csv`
# - `images/`
#
# Output:
# - `/kaggle/working/submission.csv`

# %%
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

try:
    from IPython.display import display
except Exception:
    display = print


# %%
CFG = {
    "seed": 42,
    "img_size": 384,
    "epochs": 5,
    "batch_size": 32,
    "num_workers": 2,
    "lr": 2e-4,
    "weight_decay": 1e-4,
    "valid_size": 0.12,
    "model_name": "efficientnet_b0",
    "use_pretrained": True,
    "tta": True,
    "submission_path": "/kaggle/working/submission.csv",
}

CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
]


# %%
def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


seed_everything(CFG["seed"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)


# %%
def find_data_root() -> Path:
    candidates = [Path("/kaggle/input"), Path(".")]
    for base in candidates:
        if not base.exists():
            continue
        for train_csv in base.rglob("train.csv"):
            root = train_csv.parent
            if (root / "test_submission.csv").exists() and (root / "images").exists():
                return root
    raise FileNotFoundError("Could not find train.csv, test_submission.csv, and images/ under /kaggle/input")


DATA_ROOT = find_data_root()
TRAIN_CSV = DATA_ROOT / "train.csv"
TEST_CSV = DATA_ROOT / "test_submission.csv"
IMAGE_DIR = DATA_ROOT / "images"

print("DATA_ROOT:", DATA_ROOT)
print("TRAIN_CSV:", TRAIN_CSV)
print("TEST_CSV:", TEST_CSV)
print("IMAGE_DIR:", IMAGE_DIR)


# %%
train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)

id_col = "filename" if "filename" in train_df.columns else train_df.columns[0]
sample_cols = list(test_df.columns)
target_cols = [c for c in sample_cols if c != id_col]
if not target_cols:
    target_cols = [c for c in CLASSES if c in train_df.columns]

missing_targets = [c for c in target_cols if c not in train_df.columns]
if missing_targets:
    raise ValueError(f"Missing target columns in train.csv: {missing_targets}")

print("id_col:", id_col)
print("target_cols:", target_cols)
print("train shape:", train_df.shape)
print("test shape:", test_df.shape)
display(train_df.head())
display(test_df.head())


# %%
def build_image_index(image_dir: Path) -> dict[str, Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = [p for p in image_dir.rglob("*") if p.suffix.lower() in exts]
    index = {}
    for path in image_paths:
        index[path.name] = path
        index[path.stem] = path
    return index


image_index = build_image_index(IMAGE_DIR)
print("indexed images:", len(image_index))


def resolve_image_path(filename: str) -> str:
    key = str(filename)
    if key in image_index:
        return str(image_index[key])
    stem = Path(key).stem
    if stem in image_index:
        return str(image_index[stem])
    direct = IMAGE_DIR / key
    if direct.exists():
        return str(direct)
    raise FileNotFoundError(f"Image not found for {filename}")


train_df["image_path"] = train_df[id_col].map(resolve_image_path)
test_df["image_path"] = test_df[id_col].map(resolve_image_path)
print("path check ok")


# %%
y = train_df[target_cols].astype(np.float32).values
stratify_col = train_df["No Finding"] if "No Finding" in train_df.columns else None
train_idx, valid_idx = train_test_split(
    np.arange(len(train_df)),
    test_size=CFG["valid_size"],
    random_state=CFG["seed"],
    shuffle=True,
    stratify=stratify_col,
)

trn_df = train_df.iloc[train_idx].reset_index(drop=True)
val_df = train_df.iloc[valid_idx].reset_index(drop=True)

pos = trn_df[target_cols].sum().values.astype(np.float32)
neg = len(trn_df) - pos
pos_weight = np.clip(neg / np.maximum(pos, 1.0), 1.0, 20.0)
print("train:", trn_df.shape, "valid:", val_df.shape)
print(pd.Series(pos_weight, index=target_cols).round(2))


# %%
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_tfms = transforms.Compose(
    [
        transforms.Resize((CFG["img_size"], CFG["img_size"])),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=7),
        transforms.ColorJitter(brightness=0.08, contrast=0.08),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
)

valid_tfms = transforms.Compose(
    [
        transforms.Resize((CFG["img_size"], CFG["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
)

tta_tfms = transforms.Compose(
    [
        transforms.Resize((CFG["img_size"], CFG["img_size"])),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
)


class ChestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, targets: list[str] | None, transform):
        self.paths = df["image_path"].tolist()
        self.targets = None if targets is None else df[targets].astype(np.float32).values
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        image = Image.open(self.paths[idx]).convert("RGB")
        image = self.transform(image)
        if self.targets is None:
            return image
        return image, torch.tensor(self.targets[idx], dtype=torch.float32)


train_loader = DataLoader(
    ChestDataset(trn_df, target_cols, train_tfms),
    batch_size=CFG["batch_size"],
    shuffle=True,
    num_workers=CFG["num_workers"],
    pin_memory=True,
    drop_last=True,
)
valid_loader = DataLoader(
    ChestDataset(val_df, target_cols, valid_tfms),
    batch_size=CFG["batch_size"] * 2,
    shuffle=False,
    num_workers=CFG["num_workers"],
    pin_memory=True,
)


# %%
def build_model(num_classes: int) -> nn.Module:
    if CFG["use_pretrained"]:
        try:
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            print("Using EfficientNet-B0 pretrained ImageNet weights")
        except Exception as exc:
            print("Pretrained weights unavailable, using random init:", repr(exc))
            model = models.efficientnet_b0(weights=None)
    else:
        model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


model = build_model(len(target_cols)).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])
scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")


# %%
def multilabel_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for i in range(y_true.shape[1]):
        if y_true[:, i].min() == y_true[:, i].max():
            continue
        scores.append(roc_auc_score(y_true[:, i], y_pred[:, i]))
    return float(np.mean(scores)) if scores else 0.0


def train_one_epoch(epoch: int) -> float:
    model.train()
    losses = []
    start = time.time()
    for step, (images, targets) in enumerate(train_loader, 1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())

        if step % 100 == 0:
            print(f"epoch {epoch} step {step}/{len(train_loader)} loss {np.mean(losses):.4f}")

    return float(np.mean(losses))


@torch.no_grad()
def predict_loader(loader: DataLoader) -> np.ndarray:
    model.eval()
    preds = []
    for batch in loader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        images = images.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(images)
        preds.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(preds, axis=0)


best_auc = -1.0
best_path = "/kaggle/working/best_model.pt"
valid_y = val_df[target_cols].astype(np.float32).values

for epoch in range(1, CFG["epochs"] + 1):
    loss = train_one_epoch(epoch)
    valid_pred = predict_loader(valid_loader)
    auc = multilabel_auc(valid_y, valid_pred)
    scheduler.step()

    print(f"epoch {epoch}: loss={loss:.4f} valid_auc={auc:.5f}")
    if auc > best_auc:
        best_auc = auc
        torch.save(model.state_dict(), best_path)
        print("saved:", best_path)

print("best valid auc:", best_auc)


# %%
model.load_state_dict(torch.load(best_path, map_location=device))

test_loader = DataLoader(
    ChestDataset(test_df, None, valid_tfms),
    batch_size=CFG["batch_size"] * 2,
    shuffle=False,
    num_workers=CFG["num_workers"],
    pin_memory=True,
)
test_pred = predict_loader(test_loader)

if CFG["tta"]:
    tta_loader = DataLoader(
        ChestDataset(test_df, None, tta_tfms),
        batch_size=CFG["batch_size"] * 2,
        shuffle=False,
        num_workers=CFG["num_workers"],
        pin_memory=True,
    )
    test_pred = (test_pred + predict_loader(tta_loader)) / 2.0

submission = test_df[[id_col]].copy()
for i, col in enumerate(target_cols):
    submission[col] = test_pred[:, i]

submission = submission[sample_cols]
submission.to_csv(CFG["submission_path"], index=False)
print("wrote:", CFG["submission_path"], submission.shape)
display(submission.head())
