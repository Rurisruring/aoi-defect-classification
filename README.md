# AOI Defect Classification (AIdea × ITRI)

Six-class classifier for display-panel AOI defect images
(0 Normal, 1 Void, 2 Horizontal, 3 Vertical, 4 Edge, 5 Particle).

## Data
Download from the AIdea topic page (not included in this repo). Expected layout:
```
data/
├── train.csv          # ID, Label
├── test.csv           # ID, Label (empty)
├── train_images/
└── test_images/
```

## Reproduce
```bash
pip install -r requirements.txt
python src/make_split.py          # Part 1: splits/val_split.csv (seed 42, stratified 80/20)

# Part 2: baseline CNN from scratch
python src/train.py --model baseline --img_size 256 --aug none --epochs 30 --lr 1e-3 --cache
python src/evaluate.py --run baseline_256_none_e30

# Part 3: transfer learning + augmentation (see notebooks/03_transfer.ipynb for the full list)
python src/train.py --model resnet18 --img_size 256 --aug none --epochs 15 --cache
python src/train.py --model efficientnet_b0 --img_size 256 --aug flip --epochs 15 --cache

# Part 4: error analysis
python src/error_gallery.py --runs efficientnet_b0_256_flip_e15 baseline_256_none_e30 --max 12
python src/gradcam.py --run efficientnet_b0_256_flip_e15

# Part 5: predict the test set (+ bonus TTA: h/v flips only)
python src/predict.py --runs efficientnet_b0_256_flip_e15 --out submissions/sub_effb0.csv
python src/predict.py --runs efficientnet_b0_256_flip_e15 --tta --eval_val --out submissions/sub_effb0_tta.csv
# Bonus commands (K-fold, pseudo-labelling) will be added here
```

## Code layout
| File | Purpose |
|---|---|
| `src/utils.py` | seeds, paths, class names |
| `src/make_split.py` | stratified train/val split |
| `src/dataset.py` | dataset, transforms, augmentation levels |
| `src/models.py` | small CNN baseline, pretrained backbones (timm) |
| `src/train.py` | training loop; logs every run to `results/experiments.csv` |
| `src/evaluate.py` | metrics table, confusion matrix, learning curves |
| `src/predict.py` | test-set prediction, ensembling, TTA → submission CSV |
| `src/infer.py` | load a trained run, predict (with optional flip TTA) |
| `src/error_gallery.py` | misclassified validation images |
| `src/gradcam.py` | Grad-CAM heat maps (uses pytorch-grad-cam, MIT licence) |
| `notebooks/` | Colab notebooks that call the scripts above |

## Environment
Google Colab (GPU: TBD). Total training time: TBD.
