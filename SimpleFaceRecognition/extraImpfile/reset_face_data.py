# reset_face_data.py
import os
import shutil

DATASET_DIR = "dataset"
MODELS_DIR = "models"

def delete_path(p):
    """Delete file or folder if it exists."""
    if os.path.isdir(p):
        shutil.rmtree(p)
        print(f"Deleted folder: {p}")
    elif os.path.isfile(p):
        os.remove(p)
        print(f"Deleted file: {p}")

def main():
    # Delete dataset
    if os.path.exists(DATASET_DIR):
        delete_path(DATASET_DIR)
    else:
        print(f"No dataset folder found at: {DATASET_DIR}")

    # Delete model files
    if os.path.exists(MODELS_DIR):
        for f in ["lbph.yml", "labels.txt"]:
            file_path = os.path.join(MODELS_DIR, f)
            if os.path.exists(file_path):
                delete_path(file_path)
        # Remove empty model folder if nothing left
        if not os.listdir(MODELS_DIR):
            delete_path(MODELS_DIR)
    else:
        print(f"No models folder found at: {MODELS_DIR}")

    print("\n✅ All face data and models have been cleared. You can start fresh!")

if __name__ == "__main__":
    main()
