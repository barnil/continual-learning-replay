"""
Replay memory with five selection strategies.

The buffer stores indices into the training set. Only the selected images
are ever replayed, so this is equivalent to storing the images themselves,
and it saves GPU memory.

Strategies
- "random"   : reservoir sampling over the stream (Rolnick et al. 2019;
               Chaudhry et al. 2019). Uniform over everything seen; not
               forced to be class-balanced.
- "balanced" : equal quota per seen class, random images within each class
               (ring buffer / GDumb-style class balancing).
- "herding"  : equal quota per class, iCaRL herding: picks images whose
               running feature mean best matches the class mean.
- "kcenter"  : equal quota per class, greedy farthest-first (k-center) in
               feature space, starting from the image nearest the class mean.
               Pure diversity: tends to pick outliers at small quotas.
- "facility" : equal quota per class, greedy facility location
               (submodular coreset selection, as in CRAIG, Mirzasoleiman et
               al. 2020). Each pick maximises how much better the whole class
               is covered, so it spreads over the class like k-center but
               skips outliers, which cover only themselves.
               Representative diversity.

For the per-class strategies the budget is split equally over seen classes
(budget // n_classes each; the remainder goes one extra image to the first
classes), so every strategy uses the full budget. Each class's images are
selected once, in order, when the class arrives; later the class keeps a
prefix of that order. Herding and k-center orders are nested, so the prefix
is exactly what reselection would give.
"""

import time
import numpy as np
import torch
import torch.nn.functional as F

from dataset import iterate_batches

STRATEGIES = ("random", "balanced", "herding", "kcenter", "facility")


@torch.no_grad()
def extract_features(model, data, idx, batch_size=512):
    """L2-normalised penultimate features, model in eval mode, no augmentation."""
    was_training = model.training
    model.eval()
    feats = []
    with torch.autocast(device_type=data.x_train.device.type,
                        enabled=data.x_train.is_cuda):
        for xb, _ in iterate_batches(data, idx, batch_size, augment=False, shuffle=False):
            feats.append(model.features(xb).float())
    model.train(was_training)
    return F.normalize(torch.cat(feats), dim=1)


def herding_order(f, m):
    """iCaRL herding. f: (n, d) normalised features. Returns m indices."""
    n = f.shape[0]
    m = min(m, n)
    mu = f.mean(0)
    chosen = []
    running = torch.zeros_like(mu)
    available = torch.ones(n, dtype=torch.bool, device=f.device)
    for k in range(1, m + 1):
        dist = ((mu - (running + f) / k) ** 2).sum(1)
        dist[~available] = float("inf")
        i = int(dist.argmin())
        chosen.append(i)
        running += f[i]
        available[i] = False
    return torch.tensor(chosen, device=f.device)


def kcenter_order(f, m):
    """Greedy farthest-first. Starts from the image nearest the class mean
    (limits the pull towards outliers), then repeatedly adds the image
    farthest from everything chosen so far."""
    n = f.shape[0]
    m = min(m, n)
    mu = f.mean(0, keepdim=True)
    first = int(torch.cdist(f, mu).squeeze(1).argmin())
    chosen = [first]
    min_dist = torch.cdist(f, f[first:first + 1]).squeeze(1)
    min_dist[first] = -1.0
    for _ in range(m - 1):
        i = int(min_dist.argmax())
        chosen.append(i)
        min_dist = torch.minimum(min_dist, torch.cdist(f, f[i:i + 1]).squeeze(1))
        min_dist[i] = -1.0
    return torch.tensor(chosen, device=f.device)


def facility_order(f, m):
    """Greedy facility location on cosine similarity. f: (n, d) normalised.
    Maximises sum_i max_{j in S} sim(i, j); greedy order is nested."""
    n = f.shape[0]
    m = min(m, n)
    sim = f @ f.T + 1.0                      # shift to [0, 2] so gains are >= 0
    cover = torch.zeros(n, device=f.device)  # best similarity to chosen set
    chosen = []
    available = torch.ones(n, dtype=torch.bool, device=f.device)
    for _ in range(m):
        gains = (sim - cover[:, None]).clamp_(min=0).sum(0)
        gains[~available] = -1.0
        j = int(gains.argmax())
        chosen.append(j)
        available[j] = False
        cover = torch.maximum(cover, sim[:, j])
    return torch.tensor(chosen, device=f.device)


class ReplayBuffer:
    def __init__(self, strategy, budget, seed=0):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        self.strategy = strategy
        self.budget = budget
        self.rng = np.random.default_rng(seed)
        self.order = {}             # class -> ordered tensor of train indices
        self.alloc = {}             # class -> number of images currently kept
        self.reservoir = []         # for "random"
        self.n_stream = 0           # items seen by the reservoir
        self.selection_time = 0.0   # seconds spent selecting (all tasks)

    def __len__(self):
        return len(self.indices())

    def indices(self):
        if self.strategy == "random":
            return torch.tensor(self.reservoir, dtype=torch.long)
        if not self.order:
            return torch.empty(0, dtype=torch.long)
        return torch.cat([self.order[c][:self.alloc[c]].cpu() for c in self.order])

    def update(self, model, data, task, n_seen_classes):
        """Call after training on `task`. n_seen_classes includes this task."""
        start = time.time()
        if self.strategy == "random":
            stream = task.train_idx.cpu().numpy().copy()
            self.rng.shuffle(stream)
            for item in stream:
                if len(self.reservoir) < self.budget:
                    self.reservoir.append(int(item))
                else:
                    j = self.rng.integers(0, self.n_stream + 1)
                    if j < self.budget:
                        self.reservoir[j] = int(item)
                self.n_stream += 1
        else:
            quota, extra = divmod(self.budget, n_seen_classes)
            store = quota + 1          # enough for any future allocation
            for c in task.classes:                              # select new classes
                idx_c = task.train_idx[data.y_train[task.train_idx] == c]
                if self.strategy == "balanced":
                    perm = torch.from_numpy(self.rng.permutation(len(idx_c)))
                    order = perm[:store].to(idx_c.device)
                else:
                    f = extract_features(model, data, idx_c)
                    select = {"herding": herding_order, "kcenter": kcenter_order,
                              "facility": facility_order}[self.strategy]
                    order = select(f, store)
                self.order[c] = idx_c[order]
            for i, c in enumerate(sorted(self.order)):          # split the budget
                self.alloc[c] = min(quota + (1 if i < extra else 0), len(self.order[c]))
        if data.x_train.is_cuda:
            torch.cuda.synchronize()
        self.selection_time += time.time() - start
