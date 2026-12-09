# Live demo (about 4 minutes) - run in Colab or Kaggle

## Cell 1 - setup (run before the exam starts)
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/cl_project

## Cell 2 - forgetting live: no replay vs facility location, 2 tasks, small model
!python train.py --dataset cifar100 --strategies none facility --budgets 500 --max-tasks 2 --epochs 2 --width 20 --data /content/drive/MyDrive/cl_data --out results_demo
# Point out: without replay, accuracy after task 2 roughly halves; with replay it stays higher.
# Delete results_demo/ before re-running, or the runs are skipped.

## Cell 3 - which images each method keeps
!python show_memory.py --data /content/drive/MyDrive/cl_data --out figures/memory_examples.png
from IPython.display import Image
Image('figures/memory_examples.png')
# Point out: k-center rows look odd/unusual and have the largest distance to the class centre;
# herding and facility location look like normal examples of the class.

## Cell 4 - code walkthrough (open these in the file browser)
# buffer.py  : facility_order (lines ~95-111), kcenter_order, herding_order, ReplayBuffer.update
# train.py   : train_on (memory batch added every step), metrics (accuracy and forgetting)
