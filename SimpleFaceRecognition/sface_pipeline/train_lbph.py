# train_lbph.py
import os
import cv2
import numpy as np

DATA_ROOT = "dataset"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "lbph.yml")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.txt")

# Must match recognize_gui_mysql.py resize
IMG_SIZE = (200, 200)

# LBPH hyperparams (tune if needed)
LBPH_RADIUS = 1
LBPH_NEIGHBORS = 8
LBPH_GRID_X = 8
LBPH_GRID_Y = 8

def main():
    # Require contrib build
    if not hasattr(cv2, "face"):
        raise SystemExit("cv2.face missing. Install: pip install opencv-contrib-python")

    # Dataset presence
    if not os.path.isdir(DATA_ROOT):
        raise SystemExit(f"No dataset folder '{DATA_ROOT}' found. Run capture first.")

    # Class list (deterministic order)
    people = sorted(
        d for d in os.listdir(DATA_ROOT)
        if os.path.isdir(os.path.join(DATA_ROOT, d))
    )
    if not people:
        raise SystemExit("No dataset found. Run capture first.")

    # Load images
    X, y = [], []
    per_person_counts = {}

    def should_skip(fname: str) -> bool:
        lf = fname.lower()
        if not (lf.endswith(".png") or lf.endswith(".jpg") or lf.endswith(".jpeg")):
            return True
        # Skip optional full-frame images if you ever saved them
        if lf.endswith("_full.png"):
            return True
        return False

    for label, person in enumerate(people):
        folder = os.path.join(DATA_ROOT, person)
        files = sorted(os.listdir(folder))
        added = 0
        for f in files:
            if should_skip(f):
                continue
            p = os.path.join(folder, f)
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            # Enforce fixed size
            if img.shape != IMG_SIZE:
                try:
                    img = cv2.resize(img, IMG_SIZE)
                except Exception:
                    continue

            # Lighting robustness
            try:
                img = cv2.equalizeHist(img)
            except Exception:
                pass

            if img.dtype != np.uint8:
                img = img.astype(np.uint8, copy=False)

            X.append(img)
            y.append(label)
            added += 1

        per_person_counts[person] = added

    total = len(X)
    if total == 0:
        raise SystemExit("No images found in dataset after filtering.")

    # Gentle warning for tiny classes
    for person, cnt in per_person_counts.items():
        if cnt < 10:
            print(f"[WARN] {person} has only {cnt} images. Aim for 60+ varied samples.")

    # Train LBPH
    print(f"Training LBPH on {total} images from {len(people)} classes...")
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=LBPH_RADIUS,
        neighbors=LBPH_NEIGHBORS,
        grid_x=LBPH_GRID_X,
        grid_y=LBPH_GRID_Y
    )
    recognizer.train(X, np.array(y))

    # Save model + labels
    os.makedirs(MODEL_DIR, exist_ok=True)
    recognizer.write(MODEL_PATH)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        for i, p in enumerate(people):
            f.write(f"{i},{p}\n")

    print("Saved:", MODEL_PATH)
    print("Saved:", LABELS_PATH)
    print("Class map & counts:")
    for i, p in enumerate(people):
        print(f"  {i:02d} -> {p}  ({per_person_counts.get(p, 0)} imgs)")

if __name__ == "__main__":
    main()
