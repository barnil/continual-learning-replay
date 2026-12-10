# Is Diversity Worth It? Representative versus Diverse Replay Memory Selection in Class-Incremental Learning

Deep Learning Lab (CSA241512) micro-project · Barnil Mahanta, Arpan Goswami, Ankur Dasgupta

Neural networks forget old classes when they learn new ones. Experience replay keeps a small memory of old images and trains on it alongside new data. This project asks **which images that memory should keep**. We compare five selection methods under identical memory budgets on CIFAR-100 and Tiny ImageNet.

**Main finding:** pure diversity (k-center) is the worst replay method, 6–11 points below random, because it stores outliers. Typical images (herding) beat random under every memory size and class order. Facility location, which is diverse *and* typical, is the best method in all five settings: 3.0–5.1 points above random and 0.4–2.2 above herding, at a selection cost of a few seconds per run.

## Results

Final average accuracy (%) after 10 tasks, class-incremental. Tiny ImageNet: mean ± std over 2 class orders. CIFAR-100: 1 class order.

| Method | CIFAR-100, 500 | CIFAR-100, 1,000 | CIFAR-100, 2,000 | Tiny ImageNet, 2,000 | Tiny ImageNet, 5,000 |
|---|---|---|---|---|---|
| No replay (lower bound) | 8.2 | 8.2 | 8.2 | 7.9 ± 0.6 | 7.9 ± 0.6 |
| K-center (pure diversity) | 11.8 | 15.5 | 24.9 | 9.9 ± 0.9 | 16.0 ± 1.2 |
| Random (reservoir) | 17.4 | 24.5 | 35.8 | 16.3 ± 0.9 | 26.3 ± 0.5 |
| Class-balanced | 17.5 | 25.2 | 35.9 | 16.5 ± 1.3 | 26.6 ± 0.8 |
| Herding (iCaRL) | 20.0 | 28.8 | 39.0 | 18.0 ± 1.3 | 29.0 ± 0.8 |
| Facility location (proposed) | **21.1** | **29.6** | **39.4** | **20.2 ± 1.3** | **29.3 ± 0.7** |
| Joint training (upper bound) | 72.4 | 72.4 | 72.4 | 59.3 ± 0.1 | 59.3 ± 0.1 |

For reference, the DER paper (Buzzega et al., 2020) reports 27.4% for experience replay with 5,120 images and 60.0% for joint training on Sequential Tiny ImageNet.

![Images kept by each method](figures/memory_examples.png)

## Methods compared

| Method | What it keeps per class | Source |
|---|---|---|
| Random | Uniform reservoir sample of the stream | Rolnick et al., 2019 |
| Class-balanced | Random images, equal count per class | Prabhu et al., 2020 |
| Herding | Images whose running mean best matches the class mean | Rebuffi et al., 2017 |
| K-center | Greedy farthest-first in feature space | Sener and Savarese, 2018 |
| Facility location | Images that maximise coverage of the whole class | Mirzasoleiman et al., 2020 |

Selection uses L2-normalised penultimate features of the model at the end of each task.

## Setup

- ResNet-18 from scratch, 20 epochs per task, SGD (lr 0.05, momentum 0.9, weight decay 5e-4), cosine schedule per task, batch 128, mixed precision.
- Experience replay: every step uses 128 new images plus 128 images sampled from memory.
- CIFAR-100: 10 tasks × 10 classes, memory 500 / 1,000 / 2,000.
- Tiny ImageNet: 10 tasks × 20 classes, memory 2,000 / 5,000; the labelled validation set is the test set.
- Metrics: final average accuracy and average forgetting (Chaudhry et al., 2018).
- Hardware: NVIDIA T4 (Google Colab and Kaggle); about 9 min per CIFAR-100 run and 17 min per Tiny ImageNet run.

## Repository layout

```
dataset.py        CIFAR-100 / Tiny ImageNet loading, GPU augmentation, task split
model.py          ResNet-18 (full or reduced width)
buffer.py         replay memory and the five selection methods
train.py          experiment runner; saves results/<...>/summary.csv and runs/*.json
plots.py          figures and tables from saved results
show_memory.py    demo: shows which images each method keeps
demo/             live-demo commands
results/          summary.csv and per-run accuracy matrices (runs/*.json)
figures/          generated plots
```

## How to run

```bash
pip install -r requirements.txt

# quick check (2 tasks, small model)
python train.py --dataset cifar100 --strategies none facility --budgets 500 --max-tasks 2 --epochs 2 --width 20 --out results_demo

# full CIFAR-100 grid
python train.py --dataset cifar100 --strategies none random balanced herding kcenter facility joint --budgets 500 1000 2000 --seeds 0 --out results/cifar100

# full Tiny ImageNet grid (two class orders)
python train.py --dataset tinyimagenet --strategies none random balanced herding kcenter facility joint --budgets 2000 5000 --seeds 0 1 --out results/tinyimagenet

# figures and tables from the saved results (no GPU needed)
python plots.py results --out figures

# which images each method keeps
python show_memory.py --out figures/memory_examples.png
```

Datasets download automatically into `./data` (use `--data` to change). Finished runs are skipped, so an interrupted command can simply be run again.

## Limitations

20 epochs per task (DER uses 100); 2 class orders on Tiny ImageNet and 1 on CIFAR-100; one architecture; each class's memory is selected once and not re-selected as features change.

## References

See the project report for the full list. Key papers: Rebuffi et al. (2017) iCaRL; Rolnick et al. (2019) Experience Replay; Chaudhry et al. (2018) RWalk and (2019) Tiny Episodic Memories; Prabhu et al. (2020) GDumb; Buzzega et al. (2020) DER; Masana et al. (2022); Bang et al. (2021) Rainbow Memory; Mirzasoleiman et al. (2020) CRAIG.
