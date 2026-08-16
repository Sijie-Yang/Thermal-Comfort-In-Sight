"""Standalone Two-Stage NN (UrbanCode MTNNL) for Code 4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm

from .config import (
    IMAGE_DIR,
    MODEL_DIR,
    RANDOM_SEED,
    SVI_SCORES_PATH,
    TARGET_COL,
    standardize_filename,
)
from .features import IF_SLICE, VPI_SLICE, load_svi_scores
from .metrics import regression_metrics


def resolve_image_path(filename: str, image_dir: Path = IMAGE_DIR) -> Path | None:
    direct = image_dir / filename
    if direct.exists():
        return direct
    key = standardize_filename(filename)
    for p in image_dir.iterdir():
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and standardize_filename(p.name) == key:
            return p
    return None


class SVIPerceptionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_dir: Path, train: bool = True):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.if_cols = list(df.columns[IF_SLICE[0]:IF_SLICE[1]])
        self.vpi_cols = list(df.columns[VPI_SLICE[0]:VPI_SLICE[1]])
        if_block = self.df[self.if_cols]
        self.mins = if_block.min()
        self.maxs = if_block.max().replace(0, 1)
        if train:
            self.transform = transforms.Compose([
                transforms.Resize((512, 1024)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((512, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = resolve_image_path(row["Filename"], self.image_dir)
        if path is None:
            raise FileNotFoundError(row["Filename"])
        image = self.transform(Image.open(path).convert("RGB"))
        raw_if = row[self.if_cols].astype(float)
        norm = ((raw_if - self.mins) / (self.maxs - self.mins).replace(0, 1)).astype(float)
        initial = torch.tensor(norm.values, dtype=torch.float32)
        labels = torch.tensor(row[self.vpi_cols].astype(float).values, dtype=torch.float32)
        target = torch.tensor(float(row[TARGET_COL]), dtype=torch.float32)
        return image, initial, labels, target


class TwoStageNNModel(nn.Module):
    def __init__(self, num_initial_features=59, num_features=20):
        super().__init__()
        self.base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.base_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Identity()
        self.task_layers = nn.Sequential(
            nn.Linear(self.base_features + num_initial_features, 1024),
            nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_features),
        )
        self.final_layer = nn.Sequential(
            nn.Linear(self.base_features + num_initial_features + num_features, 512),
            nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 1),
        )
        self.w = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, initial_features):
        base_output = self.base_model(x)
        combined_input = torch.cat((base_output, initial_features), dim=1)
        features = self.task_layers(combined_input)
        combined_features = torch.cat((base_output, initial_features, features), dim=1)
        comfort = self.final_layer(combined_features)
        return features, comfort


def frozen_split_indices(n: int, seed: int = RANDOM_SEED):
    idx = np.arange(n)
    train_val, test = train_test_split(idx, test_size=0.2, random_state=seed)
    train, val = train_test_split(train_val, test_size=0.25, random_state=seed)  # 0.25 of 0.8 = 0.2
    return np.sort(train), np.sort(val), np.sort(test)


def save_split_manifest(n: int, out_dir: Path):
    from sklearn.model_selection import KFold

    train, val, test = frozen_split_indices(n)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"index": train, "split": "train"}).to_csv(out_dir / "train.csv", index=False)
    pd.DataFrame({"index": val, "split": "val"}).to_csv(out_dir / "val.csv", index=False)
    pd.DataFrame({"index": test, "split": "test"}).to_csv(out_dir / "test.csv", index=False)
    rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    for fold, (tr, te) in enumerate(kf.split(np.arange(n))):
        for idx in tr:
            rows.append({"fold": fold, "index": int(idx), "split": "train"})
        for idx in te:
            rows.append({"fold": fold, "index": int(idx), "split": "test"})
    pd.DataFrame(rows).to_csv(out_dir / "five_fold.csv", index=False)
    return train, val, test


def write_feature_stats(df: pd.DataFrame | None = None, out_path: Path | None = None) -> Path:
    """Min/max of the 59 image features — same keys UrbanCode comfort() expects."""
    if df is None:
        df = load_svi_scores()
    block = df.iloc[:, IF_SLICE[0]:IF_SLICE[1]].astype(float)
    out_path = Path(out_path) if out_path is not None else MODEL_DIR / "feature_stats.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, mins=block.min().values, maxs=block.max().replace(0, 1).values)
    return out_path


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    ys, ps = [], []
    for images, initial, _, target in loader:
        images = images.to(device)
        initial = initial.to(device)
        _, comfort = model(images, initial)
        ys.extend(target.numpy().ravel().tolist())
        ps.extend(comfort.squeeze().cpu().numpy().ravel().tolist())
    return np.array(ys), np.array(ps)


def train_mtnnl(
    csv_path: Path = SVI_SCORES_PATH,
    image_dir: Path = IMAGE_DIR,
    out_dir: Path = MODEL_DIR,
    num_epochs: int = 40,
    batch_size: int = 8,
    seed: int = RANDOM_SEED,
):
    from .download import ensure_survey_images

    ensure_survey_images(image_dir)
    device = _device()
    df = load_svi_scores(csv_path)
    # drop rows without a resolvable image
    keep = [resolve_image_path(n, image_dir) is not None for n in df["Filename"]]
    df = df.loc[keep].reset_index(drop=True)
    print(f"Training on {len(df)} images with resolvable files ({device})")

    full = SVIPerceptionDataset(df, image_dir, train=True)
    eval_ds = SVIPerceptionDataset(df, image_dir, train=False)
    eval_ds.mins, eval_ds.maxs = full.mins, full.maxs
    train_idx, val_idx, test_idx = save_split_manifest(len(df), out_dir / "splits")

    train_loader = DataLoader(Subset(full, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(eval_ds, val_idx), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(Subset(eval_ds, test_idx), batch_size=batch_size, shuffle=False)

    model = TwoStageNNModel(num_initial_features=len(full.if_cols), num_features=len(full.vpi_cols)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.MSELoss()
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "feature_stats.npz", mins=full.mins.values, maxs=full.maxs.values)

    best_val = float("inf")
    history = []
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for images, initial, labels, target in tqdm(train_loader, desc=f"epoch {epoch+1}/{num_epochs}"):
            images, initial, labels, target = images.to(device), initial.to(device), labels.to(device), target.to(device)
            opt.zero_grad()
            feats, comfort = model(images, initial)
            loss1 = sum(crit(feats[:, i], labels[:, i]) for i in range(labels.shape[1]))
            loss2 = crit(comfort.squeeze(), target)
            loss = torch.relu(model.w) * loss1 + (1 - torch.relu(model.w)) * loss2
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
        val_y, val_p = predict_loader(model, val_loader, device)
        val_mse = float(((val_y - val_p) ** 2).mean())
        sched.step(val_mse)
        test_y, test_p = predict_loader(model, test_loader, device)
        m = regression_metrics(test_y, test_p)
        row = {
            "epoch": epoch + 1,
            "train_loss": epoch_loss / max(len(train_loader), 1),
            "val_mse": val_mse,
            "r2": m["r2"],
            "mae": m["mae"],
            "mse": m["mse"],
            "rmse": m["rmse"],
        }
        history.append(row)
        print(f"epoch {epoch+1}: test R2={row['r2']:.4f} MAE={row['mae']:.4f}")
        if val_mse < best_val:
            best_val = val_mse
            torch.save(model.state_dict(), out_dir / "best_model.pth")
            pd.DataFrame([row]).to_csv(out_dir / "best_metrics.csv", index=False)

    pd.DataFrame(history).to_csv(out_dir / "train_history.csv", index=False)
    model.load_state_dict(torch.load(out_dir / "best_model.pth", map_location=device))
    test_y, test_p = predict_loader(model, test_loader, device)
    final = regression_metrics(test_y, test_p)
    pd.DataFrame([final]).to_csv(out_dir / "table3_mtnnl.csv", index=False)
    return final


def evaluate_checkpoint(ckpt: Path, csv_path: Path = SVI_SCORES_PATH, image_dir: Path = IMAGE_DIR):
    from .download import ensure_survey_images

    ensure_survey_images(image_dir)
    device = _device()
    df = load_svi_scores(csv_path)
    keep = [resolve_image_path(n, image_dir) is not None for n in df["Filename"]]
    df = df.loc[keep].reset_index(drop=True)
    ds = SVIPerceptionDataset(df, image_dir, train=False)
    write_feature_stats(df, MODEL_DIR / "feature_stats.npz")
    _, _, test_idx = frozen_split_indices(len(df))
    loader = DataLoader(Subset(ds, test_idx), batch_size=8, shuffle=False)
    model = TwoStageNNModel(num_initial_features=len(ds.if_cols), num_features=len(ds.vpi_cols)).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state)
    y, p = predict_loader(model, loader, device)
    final = regression_metrics(y, p)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([final]).to_csv(MODEL_DIR / "table3_mtnnl.csv", index=False)
    return final
