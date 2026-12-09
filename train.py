"""
Experiment runner for class-incremental learning with replay.

Methods:  none (no replay), random, balanced, herding, kcenter, joint (upper bound)
Saves one row per finished run to <out>/summary.csv and the full accuracy
matrix to <out>/runs/<run>.json. Finished runs are skipped on restart, so if
Colab disconnects, just run the same command again.

Example (Colab, results saved to Google Drive):
    python train.py --dataset cifar100 --budgets 500 1000 2000 \
        --out /content/drive/MyDrive/cl_results --data /content/drive/MyDrive/cl_data

Quick smoke test (2 tasks, 1 epoch, small model):
    python train.py --dataset cifar100 --tasks 10 --epochs 1 --width 20 \
        --strategies none kcenter --budgets 500 --max-tasks 2 --out results_test
"""

import argparse
import csv
import json
import os
import time

import torch
import torch.nn.functional as F

from dataset import DEVICE, load_dataset, make_tasks, iterate_batches, preprocess
from model import ResNet18
from buffer import ReplayBuffer

FIELDS = ["run", "dataset", "strategy", "budget", "seed", "width", "epochs",
          "n_tasks", "final_avg_acc", "avg_forgetting", "last_task_acc",
          "selection_time_s", "train_time_s"]


# ----------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------

def train_on(model, data, idx, n_seen, epochs, batch_size, lr, mem_idx=None,
             mem_batch=None):
    """Trains on the given train-set indices. Logits are restricted to the
    classes seen so far (standard for class-incremental replay).

    Experience replay: if mem_idx is given, every step adds a batch of
    `mem_batch` images sampled from memory to the batch of new images, so old
    classes get weight in every update (Rolnick et al. 2019; Chaudhry et al.
    2019; Buzzega et al. 2020). An epoch is one pass over the new data."""
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                          weight_decay=5e-4)
    steps = epochs * ((len(idx) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    replay = mem_idx is not None and len(mem_idx) > 0
    if replay:
        mem_idx = mem_idx.to(DEVICE)
        mem_batch = mem_batch or batch_size
    for _ in range(epochs):
        for xb, yb in iterate_batches(data, idx, batch_size, augment=True):
            if replay:
                pick = mem_idx[torch.randint(len(mem_idx), (mem_batch,), device=DEVICE)]
                xm = preprocess(data, data.x_train[pick], augment=True)
                xb = torch.cat([xb, xm])
                yb = torch.cat([yb, data.y_train[pick]])
            with torch.autocast(device_type=DEVICE.type, enabled=use_amp):
                loss = F.cross_entropy(model(xb)[:, :n_seen], yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()


@torch.no_grad()
def evaluate(model, data, tasks, n_seen, upto):
    """Accuracy (%) on each of tasks[0..upto], predicting among n_seen classes."""
    model.eval()
    accs = []
    for t in range(upto + 1):
        correct = total = 0
        for xb, yb in iterate_batches(data, tasks[t].test_idx, 512,
                                      augment=False, shuffle=False, train=False):
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                pred = model(xb)[:, :n_seen].argmax(1)
            correct += (pred == yb).sum().item()
            total += len(yb)
        accs.append(100.0 * correct / total)
    model.train()
    return accs


def metrics(acc_matrix):
    """acc_matrix[k][j] = accuracy on task j after training task k."""
    T = len(acc_matrix)
    final = acc_matrix[-1]
    avg_acc = sum(final) / len(final)   # mean over tasks (joint has one row of all tasks)
    if T == 1:
        return avg_acc, 0.0
    forget = [max(acc_matrix[l][j] for l in range(j, T - 1)) - final[j]
              for j in range(T - 1)]
    return avg_acc, sum(forget) / (T - 1)


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------

def run_one(args, data, tasks, strategy, budget, seed):
    torch.manual_seed(seed)
    size = data.x_train.shape[-1]
    model = ResNet18(data.num_classes, nf=args.width, input_size=size).to(DEVICE)
    model = model.to(memory_format=torch.channels_last)
    k = len(tasks[0].classes)
    n_tasks = min(len(tasks), args.max_tasks or len(tasks))
    acc_matrix, start = [], time.time()

    if strategy == "joint":
        all_idx = torch.cat([t.train_idx for t in tasks[:n_tasks]])
        train_on(model, data, all_idx, k * n_tasks, args.epochs, args.batch_size, args.lr)
        acc_matrix.append(evaluate(model, data, tasks, k * n_tasks, n_tasks - 1))
        sel_time = 0.0
    else:
        buf = ReplayBuffer(strategy, budget, seed) if strategy != "none" else None
        for t in range(n_tasks):
            t0 = time.time()
            n_seen = k * (t + 1)
            mem = buf.indices() if (buf is not None and t > 0) else None
            train_on(model, data, tasks[t].train_idx, n_seen, args.epochs,
                     args.batch_size, args.lr, mem_idx=mem, mem_batch=args.mem_batch)
            accs = evaluate(model, data, tasks, n_seen, t)
            acc_matrix.append(accs)
            if buf is not None:
                buf.update(model, data, tasks[t], n_seen)
            mem = len(buf) if buf is not None else 0
            print(f"  task {t + 1}/{n_tasks}: avg acc {sum(accs) / len(accs):5.1f}%"
                  f"  memory {mem}  ({time.time() - t0:.0f}s)", flush=True)
        sel_time = buf.selection_time if buf is not None else 0.0

    avg_acc, forgetting = metrics(acc_matrix)
    return {"acc_matrix": acc_matrix, "final_avg_acc": round(avg_acc, 2),
            "avg_forgetting": round(forgetting, 2),
            "last_task_acc": round(acc_matrix[-1][-1], 2),
            "selection_time_s": round(sel_time, 2),
            "train_time_s": round(time.time() - start, 1), "n_tasks": n_tasks}


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar100", choices=["cifar100", "tinyimagenet"])
    p.add_argument("--data", default="./data", help="where datasets are stored")
    p.add_argument("--out", default="./results", help="where results are saved")
    p.add_argument("--strategies", nargs="+",
                   default=["none", "random", "balanced", "herding", "kcenter", "joint"])
    p.add_argument("--budgets", nargs="+", type=int, default=[2000])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--tasks", type=int, default=10)
    p.add_argument("--max-tasks", type=int, default=None, help="stop early (testing)")
    p.add_argument("--epochs", type=int, default=20, help="epochs per task")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--mem-batch", type=int, default=None,
                   help="memory images per step (default: same as --batch-size)")
    p.add_argument("--width", type=int, default=64, help="64 = full, 20 = reduced ResNet-18")
    args = p.parse_args()

    os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)
    summary = os.path.join(args.out, "summary.csv")
    done = set()
    if os.path.exists(summary):
        with open(summary) as f:
            done = {row["run"] for row in csv.DictReader(f)}

    data = load_dataset(args.dataset, root=args.data)
    y_train0, y_test0 = data.y_train.clone(), data.y_test.clone()
    print(f"Loaded {args.dataset} on {DEVICE}")

    for seed in args.seeds:
        data.y_train, data.y_test = y_train0.clone(), y_test0.clone()
        tasks = make_tasks(data, n_tasks=args.tasks, seed=seed)  # seed = class order
        for strategy in args.strategies:
            budgets = [0] if strategy in ("none", "joint") else args.budgets
            for budget in budgets:
                run = (f"{args.dataset}_{strategy}_b{budget}_s{seed}"
                       f"_w{args.width}_e{args.epochs}_t{args.max_tasks or args.tasks}_er")
                if run in done:
                    print(f"skip {run} (already done)")
                    continue
                print(f"\n=== {run} ===", flush=True)
                res = run_one(args, data, tasks, strategy, budget, seed)
                with open(os.path.join(args.out, "runs", run + ".json"), "w") as f:
                    json.dump({"run": run, **vars(args), "strategy": strategy,
                               "budget": budget, "seed": seed, **res}, f, indent=1)
                row = {"run": run, "dataset": args.dataset, "strategy": strategy,
                       "budget": budget, "seed": seed, "width": args.width,
                       "epochs": args.epochs, **{k: res[k] for k in FIELDS if k in res}}
                new = not os.path.exists(summary)
                with open(summary, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(f"=> final avg acc {res['final_avg_acc']}%, "
                      f"forgetting {res['avg_forgetting']}, "
                      f"time {res['train_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
