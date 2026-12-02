"""
=============================================================
  CROP DISEASE DETECTION SYSTEM - MODEL TRAINING SCRIPT
  Transfer Learning with MobileNetV2 · 38 Disease Classes
  PlantVillage Dataset (or synthetic dataset included)
=============================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report
import json

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
IMG_SIZE      = 224
BATCH_SIZE    = 32
EPOCHS        = 25
LEARNING_RATE = 0.001
DATASET_DIR   = "dataset/plantvillage"
MODEL_DIR     = "models"
MODEL_PATH    = os.path.join(MODEL_DIR, "crop_disease_model.h5")
CLASS_PATH    = os.path.join(MODEL_DIR, "class_names.json")


def create_generators(dataset_dir):
    train_aug = ImageDataGenerator(
        rescale=1./255, validation_split=0.2,
        rotation_range=30, width_shift_range=0.2, height_shift_range=0.2,
        shear_range=0.2, zoom_range=0.25, horizontal_flip=True,
        brightness_range=[0.75, 1.25], fill_mode='nearest'
    )
    val_aug = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    train_gen = train_aug.flow_from_directory(
        dataset_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode='categorical',
        subset='training', shuffle=True
    )
    val_gen = val_aug.flow_from_directory(
        dataset_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode='categorical',
        subset='validation', shuffle=False
    )
    return train_gen, val_gen


def build_model(num_classes):
    base = MobileNetV2(weights='imagenet', include_top=False,
                       input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    x = GlobalAveragePooling2D()(base.output)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(base.input, out), base


def fine_tune(model, base, at=100):
    base.trainable = True
    for layer in base.layers[:at]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE / 10),
        loss='categorical_crossentropy', metrics=['accuracy']
    )
    return model


def get_callbacks():
    return [
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7, verbose=1)
    ]


def save_plots(h1, h2):
    acc     = h1.history['accuracy']     + h2.history['accuracy']
    val_acc = h1.history['val_accuracy'] + h2.history['val_accuracy']
    loss    = h1.history['loss']         + h2.history['loss']
    val_loss= h1.history['val_loss']     + h2.history['val_loss']
    split   = len(h1.history['accuracy'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Crop Disease Detection — Training History', fontsize=14, fontweight='bold')
    for ax, tr, vl, title in [(axes[0], acc, val_acc, 'Accuracy'), (axes[1], loss, val_loss, 'Loss')]:
        ax.plot(tr, label='Train', color='#27AE60', linewidth=2)
        ax.plot(vl, label='Val',   color='#2980B9', linewidth=2)
        ax.axvline(split, color='red', linestyle='--', label='Fine-tune start')
        ax.set_title(title); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig('plots/training_history.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ Plot saved: plots/training_history.png")


def evaluate(model, val_gen, class_names, num_classes):
    val_gen.reset()
    preds  = np.argmax(model.predict(val_gen, verbose=1), axis=1)
    labels = [class_names[str(i)] for i in range(num_classes)]
    report = classification_report(val_gen.classes, preds, target_names=labels, zero_division=0)
    with open('models/classification_report.txt', 'w') as f:
        f.write(report)
    correct = (preds == val_gen.classes).sum()
    total   = len(val_gen.classes)
    print(f"  ✓ Validation accuracy: {correct/total*100:.2f}%  ({correct}/{total})")
    print("  ✓ Report: models/classification_report.txt")


def train():
    print("\n" + "="*60)
    print("  CROP DISEASE DETECTION — TRAINING")
    print("="*60)

    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"\n[1/5] Loading dataset: {DATASET_DIR}")
    train_gen, val_gen = create_generators(DATASET_DIR)
    num_classes = len(train_gen.class_indices)

    class_names = {str(v): k for k, v in train_gen.class_indices.items()}
    with open(CLASS_PATH, 'w') as f:
        json.dump(class_names, f, indent=2)

    print(f"  ✓ {num_classes} classes | Train: {train_gen.samples} | Val: {val_gen.samples}")

    print("\n[2/5] Building MobileNetV2 model...")
    model, base_model = build_model(num_classes)
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    print("\n[3/5] Phase 1 — Training head (10 epochs)...")
    h1 = model.fit(train_gen, epochs=10, validation_data=val_gen,
                   callbacks=get_callbacks(), verbose=1)

    print("\n[4/5] Phase 2 — Fine-tuning...")
    model = fine_tune(model, base_model)
    h2 = model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen,
                   callbacks=get_callbacks(), verbose=1)

    print("\n[5/5] Saving results...")
    save_plots(h1, h2)
    evaluate(model, val_gen, class_names, num_classes)

    print(f"\n✅ Model saved  → {MODEL_PATH}")
    print(f"✅ Classes saved → {CLASS_PATH}")
    print("\n🚀 Now run: python app.py  →  open http://localhost:5000")


if __name__ == "__main__":
    train()
