"""
Demo: which images does each selection method keep in memory?

Trains a small ResNet-18 briefly on the first CIFAR-100 task, then, for a few
classes, shows the images that random, herding, k-center and facility
location would store. Each row is labelled with the average distance of its
images to the class centre in feature space (low = typical, high = unusual).

Usage (GPU: ~1 min; CPU: a few minutes):
    python show_memory.py --data /content/drive/MyDrive/cl_data --out figures/memory_examples.png
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import DEVICE, load_dataset, make_tasks
from model import ResNet18
from buffer import extract_features, herding_order, kcenter_order, facility_order
from train import train_on

METHODS = [("Random", None), ("Herding (typical)", herding_order),
           ("K-center (diverse)", kcenter_order), ("Facility location", facility_order)]


def class_names(root, seed, num_classes):
    """CIFAR-100 class names in the order make_tasks uses after relabelling."""
    import torchvision
    names = torchvision.datasets.CIFAR100(root=root, train=False, download=True).classes
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(num_classes, generator=g)   # order[new_label] = old_label
    return [names[int(o)] for o in order]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="memory_examples.png")
    p.add_argument("--classes", type=int, default=3, help="how many classes to show")
    p.add_argument("--k", type=int, default=8, help="images kept per class")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--width", type=int, default=20, help="20 = fast reduced ResNet-18")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    data = load_dataset("cifar100", root=args.data)
    tasks = make_tasks(data, n_tasks=10, seed=args.seed)
    names = class_names(args.data, args.seed, data.num_classes)
    task = tasks[0]
    print(f"Training on task 1 ({len(task.classes)} classes) for {args.epochs} epochs on {DEVICE}...")
    model = ResNet18(data.num_classes, nf=args.width, input_size=32).to(DEVICE)
    train_on(model, data, task.train_idx, len(task.classes), args.epochs, 128, 0.05)

    rng = np.random.default_rng(args.seed)
    classes = task.classes[:args.classes]
    fig, axes = plt.subplots(len(classes) * len(METHODS), args.k,
                             figsize=(args.k * 1.05, len(classes) * len(METHODS) * 1.15))
    row = 0
    for c in classes:
        idx_c = task.train_idx[data.y_train[task.train_idx] == c]
        f = extract_features(model, data, idx_c)
        centre = f.mean(0, keepdim=True)
        print(f"\nClass '{names[c]}': average distance to class centre")
        for label, select in METHODS:
            if select is None:
                order = torch.from_numpy(rng.permutation(len(idx_c))[:args.k]).to(f.device)
            else:
                order = select(f, args.k)
            dist = torch.cdist(f[order], centre).mean().item()
            print(f"  {label:20s} {dist:.3f}")
            imgs = data.x_train[idx_c[order]].permute(0, 2, 3, 1).cpu().numpy()
            for j in range(args.k):
                ax = axes[row, j]
                ax.imshow(imgs[j])
                ax.set_xticks([]), ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
            axes[row, 0].set_ylabel(f"{label}\ndist {dist:.3f}", rotation=0, ha="right",
                                    va="center", fontsize=8)
            if label == METHODS[0][0]:
                axes[row, args.k // 2].set_title(f"Class: {names[c]}", fontsize=10, loc="left")
            row += 1
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
