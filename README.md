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
# Part 2–5 commands will be added here
```

## Environment
Google Colab (GPU: TBD). Total training time: TBD.
