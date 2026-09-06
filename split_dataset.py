"""
Splits the flat Kaggle Alzheimer's MRI dataset (4 class folders, no
train/test split) into dataset/train, dataset/validation, dataset/test —
matching the folder structure config.py / train.py already expect.

70% train / 15% validation / 15% test per class, stratified (split
independently within each class so the class balance is preserved in
every split), shuffled with a fixed seed for reproducibility. Copies
files (doesn't move) so the original downloaded folder stays intact.
"""

import os
import random
import shutil

SOURCE_DIR = "Alzheimer_MRI_4_classes_dataset"
DEST_DIR = "dataset"
CLASSES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
SPLITS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SEED = 42

random.seed(SEED)

for split in SPLITS:
    for cls in CLASSES:
        os.makedirs(os.path.join(DEST_DIR, split, cls), exist_ok=True)

summary = {}

for cls in CLASSES:
    src_class_dir = os.path.join(SOURCE_DIR, cls)
    files = sorted(os.listdir(src_class_dir))
    files = [f for f in files if os.path.isfile(os.path.join(src_class_dir, f))]
    random.shuffle(files)

    n = len(files)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["validation"])
    # test gets the remainder, so rounding doesn't drop/duplicate any file

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    for split_name, split_files in [
        ("train", train_files), ("validation", val_files), ("test", test_files)
    ]:
        dest_class_dir = os.path.join(DEST_DIR, split_name, cls)
        for fname in split_files:
            dst = os.path.join(dest_class_dir, fname)
            if os.path.exists(dst):
                continue
            shutil.copy2(os.path.join(src_class_dir, fname), dst)

    summary[cls] = {
        "total": n, "train": len(train_files),
        "validation": len(val_files), "test": len(test_files),
    }

print(f"{'Class':<20} {'Total':>7} {'Train':>7} {'Val':>7} {'Test':>7}")
for cls, counts in summary.items():
    print(f"{cls:<20} {counts['total']:>7} {counts['train']:>7} "
          f"{counts['validation']:>7} {counts['test']:>7}")

total_all = sum(c["total"] for c in summary.values())
print(f"\nTotal images split: {total_all}")
