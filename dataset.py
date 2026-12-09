"""
Data pipeline for class-incremental continual learning.

Supports CIFAR-100 and Tiny ImageNet. The whole dataset is kept as one uint8
tensor on the GPU; random crop, flip and normalisation also run on the GPU.
This avoids the slow CPU DataLoader on Colab/Kaggle (2 CPU cores).

Usage:
    data = load_dataset("cifar100")            # or "tinyimagenet"
    tasks = make_tasks(data, n_tasks=10, seed=0)
    for t, task in enumerate(tasks):
        for xb, yb in iterate_batches(data, task.train_idx, batch_size=128,
                                      augment=True):
            ...
"""

import os
import zipfile
import urllib.request
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Normalisation mean/std are computed from each training set at load time.
STATS = {
    "cifar100": dict(num_classes=100, size=32, pad=4),
    "tinyimagenet": dict(num_classes=200, size=64, pad=8),
}

TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


# ----------------------------------------------------------------------------
# Containers
# ----------------------------------------------------------------------------

@dataclass
class Dataset:
    name: str
    x_train: torch.Tensor   # uint8, (N, 3, H, W), on DEVICE
    y_train: torch.Tensor   # int64, (N,), on DEVICE
    x_test: torch.Tensor
    y_test: torch.Tensor
    num_classes: int
    mean: torch.Tensor      # (1, 3, 1, 1), on DEVICE
    std: torch.Tensor
    pad: int


@dataclass
class Task:
    classes: list           # class ids in this task (after remapping)
    train_idx: torch.Tensor # indices into x_train
    test_idx: torch.Tensor  # indices into x_test


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def _load_cifar100(root):
    import torchvision
    tr = torchvision.datasets.CIFAR100(root=root, train=True, download=True)
    te = torchvision.datasets.CIFAR100(root=root, train=False, download=True)
    # .data is uint8 NHWC numpy; convert to NCHW
    x_tr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    x_te = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
    y_tr = torch.tensor(tr.targets, dtype=torch.long)
    y_te = torch.tensor(te.targets, dtype=torch.long)
    return x_tr, y_tr, x_te, y_te


def _load_tinyimagenet(root):
    """Downloads Tiny ImageNet once, converts it to a cached .npz (~1.2 GB),
    and loads from the cache on later runs. The official test set has no
    labels, so the labelled validation set (50 images/class) is used as test."""
    cache = os.path.join(root, "tinyimagenet.npz")
    if not os.path.exists(cache):
        from PIL import Image
        os.makedirs(root, exist_ok=True)
        base = os.path.join(root, "tiny-imagenet-200")
        if not os.path.isdir(base):
            zip_path = os.path.join(root, "tiny-imagenet-200.zip")
            if not os.path.exists(zip_path):
                print("Downloading Tiny ImageNet (~240 MB)...")
                urllib.request.urlretrieve(TINY_URL, zip_path)
            print("Extracting...")
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(root)

        with open(os.path.join(base, "wnids.txt")) as f:
            wnids = [w.strip() for w in f if w.strip()]
        wnid_to_label = {w: i for i, w in enumerate(sorted(wnids))}

        def read(path):
            return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)

        print("Converting training images (one-time, a few minutes)...")
        x_tr, y_tr = [], []
        for wnid in sorted(wnids):
            img_dir = os.path.join(base, "train", wnid, "images")
            for fname in sorted(os.listdir(img_dir)):
                x_tr.append(read(os.path.join(img_dir, fname)))
                y_tr.append(wnid_to_label[wnid])

        print("Converting validation images...")
        x_te, y_te = [], []
        with open(os.path.join(base, "val", "val_annotations.txt")) as f:
            for line in f:
                fname, wnid = line.split("\t")[:2]
                x_te.append(read(os.path.join(base, "val", "images", fname)))
                y_te.append(wnid_to_label[wnid])

        np.savez(cache,
                 x_tr=np.stack(x_tr), y_tr=np.array(y_tr),
                 x_te=np.stack(x_te), y_te=np.array(y_te))

    d = np.load(cache)
    x_tr = torch.from_numpy(d["x_tr"]).permute(0, 3, 1, 2).contiguous()
    x_te = torch.from_numpy(d["x_te"]).permute(0, 3, 1, 2).contiguous()
    return x_tr, torch.from_numpy(d["y_tr"]).long(), x_te, torch.from_numpy(d["y_te"]).long()


def load_dataset(name="cifar100", root="./data"):
    name = name.lower()
    if name not in STATS:
        raise ValueError(f"Unknown dataset {name!r}; use one of {list(STATS)}")
    loader = _load_cifar100 if name == "cifar100" else _load_tinyimagenet
    x_tr, y_tr, x_te, y_te = loader(root)
    s = STATS[name]
    mean, std = _channel_stats(x_tr)
    return Dataset(
        name=name,
        x_train=x_tr.to(DEVICE), y_train=y_tr.to(DEVICE),
        x_test=x_te.to(DEVICE), y_test=y_te.to(DEVICE),
        num_classes=s["num_classes"],
        mean=mean.to(DEVICE).view(1, 3, 1, 1),
        std=std.to(DEVICE).view(1, 3, 1, 1),
        pad=s["pad"],
    )


def _channel_stats(x_uint8, chunk=10000):
    """Per-channel mean and std of the training images (values in [0, 1]),
    computed in chunks so the full float copy never sits in memory."""
    n_pix = 0
    s1 = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    for i in range(0, len(x_uint8), chunk):
        x = x_uint8[i:i + chunk].double().div_(255)
        s1 += x.sum(dim=(0, 2, 3))
        s2 += (x * x).sum(dim=(0, 2, 3))
        n_pix += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s1 / n_pix
    std = (s2 / n_pix - mean ** 2).sqrt()
    return mean.float(), std.float()


# ----------------------------------------------------------------------------
# Task split
# ----------------------------------------------------------------------------

def make_tasks(data, n_tasks=10, seed=0):
    """Shuffles the class order with `seed`, then relabels classes so that
    task t holds labels [t*k, (t+1)*k). Relabelling keeps the classifier's
    output units in task order, which simplifies evaluation.
    Modifies data.y_train / data.y_test in place: call it once per Dataset,
    or reload the dataset before using a different seed."""
    C = data.num_classes
    if C % n_tasks != 0:
        raise ValueError(f"{C} classes cannot be split evenly into {n_tasks} tasks")
    k = C // n_tasks

    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(C, generator=g)            # order[new_label] = old_label
    old_to_new = torch.empty(C, dtype=torch.long)
    old_to_new[order] = torch.arange(C)
    old_to_new = old_to_new.to(DEVICE)

    data.y_train = old_to_new[data.y_train]
    data.y_test = old_to_new[data.y_test]

    tasks = []
    for t in range(n_tasks):
        lo, hi = t * k, (t + 1) * k
        tasks.append(Task(
            classes=list(range(lo, hi)),
            train_idx=((data.y_train >= lo) & (data.y_train < hi)).nonzero().squeeze(1),
            test_idx=((data.y_test >= lo) & (data.y_test < hi)).nonzero().squeeze(1),
        ))
    return tasks


# ----------------------------------------------------------------------------
# GPU augmentation and batching
# ----------------------------------------------------------------------------

def preprocess(data, x_uint8, augment):
    """uint8 (B,3,H,W) -> normalised float. With augment: random crop with
    padding + horizontal flip, done per image on the GPU."""
    x = x_uint8.float().div_(255)
    if augment:
        B, _, H, W = x.shape
        p = data.pad
        x = F.pad(x, (p, p, p, p), mode="reflect")
        # random crop via per-image offsets
        i = torch.randint(0, 2 * p + 1, (B,), device=x.device)
        j = torch.randint(0, 2 * p + 1, (B,), device=x.device)
        rows = (i.view(B, 1) + torch.arange(H, device=x.device)).view(B, 1, H, 1)
        cols = (j.view(B, 1) + torch.arange(W, device=x.device)).view(B, 1, 1, W)
        bidx = torch.arange(B, device=x.device).view(B, 1, 1, 1)
        cidx = torch.arange(3, device=x.device).view(1, 3, 1, 1)
        x = x[bidx, cidx, rows, cols]
        # random horizontal flip
        flip = torch.rand(B, device=x.device) < 0.5
        x[flip] = x[flip].flip(3)
    return (x - data.mean) / data.std


def iterate_batches(data, idx, batch_size=128, augment=False, shuffle=True,
                    train=True):
    """Yields (images, labels) for the given indices into the train
    (train=True) or test set."""
    X = data.x_train if train else data.x_test
    Y = data.y_train if train else data.y_test
    idx = idx.to(DEVICE)
    if shuffle:
        idx = idx[torch.randperm(len(idx), device=DEVICE)]
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        yield preprocess(data, X[b], augment), Y[b]


# ----------------------------------------------------------------------------
# Quick check
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    name = sys.argv[1] if len(sys.argv) > 1 else "cifar100"
    data = load_dataset(name)
    tasks = make_tasks(data, n_tasks=10, seed=0)

    print(f"Dataset:         {data.name} (on {DEVICE})")
    print(f"Training images: {len(data.x_train)}")
    print(f"Test images:     {len(data.x_test)}")
    print(f"Image shape:     {tuple(data.x_train.shape[1:])}")
    print(f"Classes:         {data.num_classes}")
    print(f"Channel mean:    {[round(v, 4) for v in data.mean.flatten().tolist()]}")
    print(f"Channel std:     {[round(v, 4) for v in data.std.flatten().tolist()]}")
    for t, task in enumerate(tasks[:3]):
        print(f"Task {t}: classes {task.classes[0]}-{task.classes[-1]}, "
              f"{len(task.train_idx)} train / {len(task.test_idx)} test")
    xb, yb = next(iterate_batches(data, tasks[0].train_idx, augment=True))
    print(f"Batch: {tuple(xb.shape)}, mean {xb.mean():.3f}, std {xb.std():.3f}, "
          f"labels {yb.min().item()}-{yb.max().item()}")
