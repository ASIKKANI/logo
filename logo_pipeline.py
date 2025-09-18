import os
import sys
import shutil
import glob
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# ---------- CONFIG ----------
ARCHIVE_ROOT = "archive"            # folder where you extracted Kaggle archive
GEN_DIR = "output"           # assumed generated / fake logos (change if needed)
REAL_DIR = "genLogoOutput"                 # assumed real logos (change if needed)

DATASET_ROOT = "dataset"            # will be created: dataset/fake and dataset/real
FAKE_OUT = os.path.join(DATASET_ROOT, "fake")
REAL_OUT = os.path.join(DATASET_ROOT, "real")

MODEL_FILE = "logo_detector.h5"
IMG_SIZE = (64, 64)
BATCH = 32
EPOCHS = 6
# -----------------------------

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def collect_images_from_tree(src_root, dest_root):
    """
    Recursively collect image files from src_root (which may have brand subfolders)
    and copy them into dest_root (flattened by copying).
    """
    ensure_dir(dest_root)
    count = 0
    # Accept common image extensions
    patterns = ["**/*.png", "**/*.jpg", "**/*.jpeg", "**/*.bmp", "**/*.webp"]
    for pat in patterns:
        for src_path in Path(src_root).glob(pat):
            if src_path.is_file():
                # create destination filename without collision: brand_filename.ext
                rel = src_path.relative_to(src_root)
                # Flatten the structure but include parent folder name if exists
                parts = rel.parts
                if len(parts) >= 2:
                    dest_name = f"{parts[0]}__{parts[-1]}"
                else:
                    dest_name = parts[-1]
                dest_path = os.path.join(dest_root, dest_name)
                # avoid overwriting: if exists, append number
                base, ext = os.path.splitext(dest_path)
                i = 1
                while os.path.exists(dest_path):
                    dest_path = f"{base}_{i}{ext}"
                    i += 1
                try:
                    shutil.copy2(src_path, dest_path)
                    count += 1
                except Exception as e:
                    print(f"[WARN] Could not copy {src_path}: {e}")
    return count

def prepare_dataset(archive_root=ARCHIVE_ROOT, gen_dir=GEN_DIR, real_dir=REAL_DIR):
    """
    Create dataset/real and dataset/fake by copying files from your extracted archive.
    Assumes:
      - archive_root/gen_dir/*  -> fake samples
      - archive_root/real_dir/* -> real samples
    """
    ensure_dir(DATASET_ROOT)
    ensure_dir(FAKE_OUT)
    ensure_dir(REAL_OUT)

    gen_src = os.path.join(archive_root, gen_dir)
    real_src = os.path.join(archive_root, real_dir)

    fake_count = 0
    real_count = 0

    if os.path.exists(gen_src):
        print(f"[INFO] Collecting fake images from: {gen_src}")
        fake_count = collect_images_from_tree(gen_src, FAKE_OUT)
    else:
        print(f"[WARN] Fake source folder not found: {gen_src}")

    if os.path.exists(real_src):
        print(f"[INFO] Collecting real images from: {real_src}")
        real_count = collect_images_from_tree(real_src, REAL_OUT)
    else:
        print(f"[WARN] Real source folder not found: {real_src}")

    print(f"[INFO] Copied {real_count} real images and {fake_count} fake images into '{DATASET_ROOT}'")
    return real_count, fake_count

def build_model():
    model = Sequential([
        Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE[0],IMG_SIZE[1],3)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation="relu"),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), activation="relu"),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def train_and_save():
    if not os.path.exists(DATASET_ROOT):
        print("[INFO] Preparing dataset from archive...")
        prepare_dataset()

    # check presence of dataset/real and dataset/fake
    if not (os.path.exists(REAL_OUT) and os.path.exists(FAKE_OUT)):
        print("[ERROR] dataset/real or dataset/fake missing. Run prepare step or check ARCHIVE_ROOT/GDirectory names.")
        return

    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    train_gen = datagen.flow_from_directory(
        DATASET_ROOT,
        target_size=IMG_SIZE,
        batch_size=BATCH,
        class_mode="binary",
        subset="training",
        shuffle=True
    )

    val_gen = datagen.flow_from_directory(
        DATASET_ROOT,
        target_size=IMG_SIZE,
        batch_size=BATCH,
        class_mode="binary",
        subset="validation",
        shuffle=False
    )

    model = build_model()
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)
    model.save(MODEL_FILE)
    print(f"[OK] Model trained and saved to {MODEL_FILE}")

def predict_image(image_path):
    if not os.path.exists(MODEL_FILE):
        print("[INFO] No saved model found. Training now (this will take a while)...")
        train_and_save()
        if not os.path.exists(MODEL_FILE):
            print("[ERROR] Training failed or model not saved.")
            return

    model = load_model(MODEL_FILE)
    if not os.path.exists(image_path):
        print("[ERROR] Provided test image not found:", image_path)
        return

    try:
        img = load_img(image_path, target_size=IMG_SIZE)
        arr = img_to_array(img)/255.0
        arr = np.expand_dims(arr, axis=0)
        score = float(model.predict(arr)[0][0])
        label = "Phishy/Fake ⚠️" if score > 0.5 else "Real ✅"
        print(f"[PREDICT] {label}  (score={score:.3f})")
    except Exception as e:
        print("[ERROR] Could not read/predict on image:", e)

def usage():
    print("Usage:")
    print("  python logo_pipeline.py prepare            # copy images from archive -> dataset/")
    print("  python logo_pipeline.py train              # prepare (if needed) then train and save model")
    print("  python logo_pipeline.py predict <img>      # predict using saved model, will train if no model")

def predict_image(image_path, return_score=False):
    if not os.path.exists(MODEL_FILE):
        train_and_save()
    model = load_model(MODEL_FILE)
    img = load_img(image_path, target_size=IMG_SIZE)
    arr = img_to_array(img)/255.0
    arr = np.expand_dims(arr, axis=0)
    score = float(model.predict(arr)[0][0])
    label = "Phishy/Fake ⚠️" if score > 0.5 else "Real ✅"
    if return_score:
        return label, score
    else:
        print(f"[PREDICT] {label}  (score={score:.3f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        usage()
        sys.exit(0)

    cmd = sys.argv[1].lower()
    if cmd == "prepare":
        prepare_dataset()
    elif cmd == "train":
        prepare_dataset()
        train_and_save()
    elif cmd == "predict":
        if len(sys.argv) < 3:
            print("Provide image path to predict.")
            sys.exit(1)
        imgp = sys.argv[2]
        predict_image(imgp)
    else:
        # convenience: if user supplied an image path directly, run predict
        possible_img = sys.argv[1]
        if os.path.exists(possible_img):
            predict_image(possible_img)
        else:
            usage()
