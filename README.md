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
# Part 3–5 commands will be added here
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
| `notebooks/` | Colab notebooks that call the scripts above |

## Environment
Google Colab (GPU: TBD). Total training time: TBD.
