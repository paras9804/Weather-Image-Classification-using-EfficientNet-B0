#============================
# 1. Importing libraries
#============================

import os
import random
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, GlobalAveragePooling2D, BatchNormalization, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.metrics import classification_report
from kaggle.api.kaggle_api_extended import KaggleApi
from PIL import Image

# --------------
# Global config 
# --------------
DATASET = "pratik2901/multiclass-weather-dataset"
MAIN_PATH = "Multi-class Weather Dataset"
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
SEED = 42
EPOCHS = 20

# -----------------------------
# Dataset download (Kaggle API)
# -----------------------------
def download_dataset():
    api = KaggleApi()
    api.authenticate()
    print("Downloading dataset from Kaggle...")
    api.dataset_download_files(DATASET, path=".", unzip=True)
    print("Dataset downloaded and extracted.")

# -----------------------------
# Convert all images to RGB
# -----------------------------
def convert_all_images_to_rgb(path):
    for root, _, files in os.walk(path):
        for file in files:
            if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            img_path = os.path.join(root, file)
            try:
                img = Image.open(img_path)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                    img.save(img_path)
            except Exception as e:
                print(f"Skipping {img_path}: {e}")

# -----------------------------
# Split dataset into train/val/test
# -----------------------------
def split_dataset(path):
    split_dirs = ["train", "validation", "test"]
    split_ratio = [0.7, 0.15, 0.15]

    # remove old split dirs if they exist
    for sd in split_dirs:
        full = os.path.join(path, sd)
        if os.path.exists(full):
            shutil.rmtree(full)

    # go through each class folder (Rain, Shine, etc.)
    for class_name in os.listdir(path):
        class_dir = os.path.join(path, class_name)
        if not os.path.isdir(class_dir) or class_name in split_dirs:
            continue

        images = [f for f in os.listdir(class_dir)
                  if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if not images:
            continue

        random.shuffle(images)
        total = len(images)

        train_n = int(total * split_ratio[0])
        val_n = int(total * split_ratio[1])

        mapping = {
            "train": images[:train_n],
            "validation": images[train_n:train_n + val_n],
            "test": images[train_n + val_n:]
        }

        for split_name, file_list in mapping.items():
            out_dir = os.path.join(path, split_name, class_name)
            os.makedirs(out_dir, exist_ok=True)
            for fname in file_list:
                src = os.path.join(class_dir, fname)
                dst = os.path.join(out_dir, fname)
                if os.path.isfile(src):
                    shutil.copy2(src, dst)

    print("Dataset split into train / validation / test.")

# -----------------------------
# Generators for NORMAL CNN (rescale 1./255)
# -----------------------------
def get_generators_cnn(train_path, val_path, test_path):
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=45,
        zoom_range=0.1,
        shear_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.5, 1.5],
        fill_mode="nearest"
    )

    train_gen = train_aug.flow_from_directory(
        train_path,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        shuffle=True,
        seed=SEED
    )

    val_gen = train_aug.flow_from_directory(
        val_path,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        shuffle=True,
        seed=SEED
    )

    test_gen = ImageDataGenerator(rescale=1.0 / 255.0).flow_from_directory(
        test_path,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        shuffle=False
    )

    return train_gen, val_gen, test_gen

# -----------------------------
# Generators for EfficientNetB0 (preprocess_input)
# -----------------------------
def get_generators_tl(train_path, val_path, test_path):
    train_datagen_tl = ImageDataGenerator(
        rotation_range=45,
        zoom_range=0.1,
        shear_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.5, 1.5],
        fill_mode="nearest",
        preprocessing_function=preprocess_input
    )

    train_set_tl = train_datagen_tl.flow_from_directory(
        train_path,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        shuffle=True,
        seed=SEED
    )

    # For validation and test we only apply preprocess_input
    val_datagen_tl = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )
    val_set_tl = val_datagen_tl.flow_from_directory(
        val_path,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        shuffle=False
    )

    test_datagen_tl = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )
    test_set_tl = test_datagen_tl.flow_from_directory(
        test_path,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        shuffle=False
    )

    return train_set_tl, val_set_tl, test_set_tl

# -----------------
# Simple CNN model 
# -----------------
def build_simple_cnn():
    model = Sequential([
        Conv2D(16, (3, 3), activation="relu",
               input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        MaxPooling2D(2, 2),

        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D(2, 2),

        Flatten(),
        Dense(64, activation="relu"),
        Dense(4, activation="softmax")
    ])

    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model

# -----------------------------
# EfficientNetB0 Transfer Learning model
# -----------------------------
def build_transfer_model():
    base = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
    )
    base.trainable = False  

    model = Sequential([
        base,
        GlobalAveragePooling2D(),
        BatchNormalization(),
        Dropout(0.5),
        Dense(64, activation="relu"),
        Dense(4, activation="softmax")
    ])

    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model

# -----------------------------
# Main execution
# -----------------------------
if __name__ == "__main__":
    # 1. Download dataset (if not already)
    if not os.path.exists(MAIN_PATH):
        download_dataset()
    else:
        print("Dataset folder already exists, skipping download.")

    # 2. Make sure all images are RGB
    convert_all_images_to_rgb(MAIN_PATH)

    # 3. Split into train / val / test
    split_dataset(MAIN_PATH)

    train_path = os.path.join(MAIN_PATH, "train")
    val_path = os.path.join(MAIN_PATH, "validation")
    test_path = os.path.join(MAIN_PATH, "test")

    # Normal CNN training 
    print("\n=== Training Simple CNN (baseline) ===")
    train_gen_cnn, val_gen_cnn, test_gen_cnn = get_generators_cnn(
        train_path, val_path, test_path
    )

    checkpoint_simple = ModelCheckpoint(
        "best_weather_cnn.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    model_cnn = build_simple_cnn()
    model_cnn.fit(
        train_gen_cnn,
        epochs=EPOCHS,
        validation_data=val_gen_cnn,
        callbacks=[checkpoint_simple]
    )

    # EfficientNetB0 Transfer Learning 
    print("\n=== Training EfficientNetB0 Transfer Learning Model ===")
    train_gen_tl, val_gen_tl, test_gen_tl = get_generators_tl(
        train_path, val_path, test_path
    )

    checkpoint_tl = ModelCheckpoint(
        "best_weather_classifier_TL.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    model_tl = build_transfer_model()
    model_tl.fit(
        train_gen_tl,
        epochs=EPOCHS,
        validation_data=val_gen_tl,
        callbacks=[checkpoint_tl]
    )

    # Evaluate transfer learning model on test set
    preds = np.argmax(model_tl.predict(test_gen_tl), axis=-1)
    print("\n=== Classification report (EfficientNetB0 on test set) ===")
    print(classification_report(test_gen_tl.classes, preds))
