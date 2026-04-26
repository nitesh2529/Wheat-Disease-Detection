"""
Wheat Disease Detection — Evaluation Script
============================================
Loads final_weights.h5, runs on test set and generates:
  - Confusion matrix
  - Classification report (precision, recall, F1)
  - Per-class accuracy bar chart
  - Sample predictions (correct + wrong)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────
#  SUPPRESS WARNINGS
# ─────────────────────────────────────────────
import logging
import os as _os
logging.getLogger('tensorflow').setLevel(logging.ERROR)
_os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ─────────────────────────────────────────────
#  GPU (same as train.py)
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"\n  GPU ready : {[g.name for g in gpus]}")
else:
    print("\n  Running on CPU")

# ─────────────────────────────────────────────
#  CONFIGURATION  — must match train.py exactly
# ─────────────────────────────────────────────
DATA_DIR    = r"D:\wheat_disease_detection\data\processed"
MODEL_DIR   = r"D:\wheat_disease_detection\models"
RESULT_DIR  = r"D:\wheat_disease_detection\results"

WEIGHTS_PATH = os.path.join(MODEL_DIR, 'final_weights.h5')

IMG_SIZE    = (224, 224)
BATCH_SIZE  = 16
NUM_CLASSES = 5
SEED        = 42

CLASSES     = ['brown_rust', 'healthy', 'loose_smut', 'septoria', 'yellow_rust']

Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
#  REBUILD MODEL — must match train.py exactly
# ─────────────────────────────────────────────
UNFREEZE_LAYERS = 50   # must match train.py exactly

def build_model():
    base = EfficientNetB3(
        weights='imagenet',
        include_top=False,
        input_shape=(*IMG_SIZE, 3)
    )
    # ✅ FIX: replicate Phase 2 state — base unfrozen with last 50 layers trainable
    base.trainable = True
    for layer in base.layers[:-UNFREEZE_LAYERS]:
        layer.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.15)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    x = layers.RandomContrast(0.1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', dtype='float32')(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

print("\n" + "="*55)
print("  Loading Model & Weights")
print("="*55)

model = build_model()
model.load_weights(WEIGHTS_PATH)
print(f"  Weights loaded from : {WEIGHTS_PATH}")

# ─────────────────────────────────────────────
#  LOAD TEST DATASET
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  Loading Test Data")
print("="*55)

test_ds_raw = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, 'test'),
    labels='inferred',
    label_mode='categorical',
    class_names=CLASSES,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    seed=SEED
)

test_ds = test_ds_raw.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

# ─────────────────────────────────────────────
#  GET PREDICTIONS
# ─────────────────────────────────────────────
print("\n  Running predictions on test set...")

y_true_all = []
y_pred_all = []
y_prob_all = []

for images, labels in test_ds:
    preds = model(images, training=False)           # augmentation OFF in eval
    y_true_all.extend(np.argmax(labels.numpy(), axis=1))
    y_pred_all.extend(np.argmax(preds.numpy(),  axis=1))
    y_prob_all.extend(preds.numpy())

y_true = np.array(y_true_all)
y_pred = np.array(y_pred_all)
y_prob = np.array(y_prob_all)

overall_acc = np.mean(y_true == y_pred)
print(f"  Test Accuracy : {overall_acc*100:.2f}%")

# ─────────────────────────────────────────────
#  1. CLASSIFICATION REPORT
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  Classification Report")
print("="*55)

report_str  = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
report_dict = classification_report(y_true, y_pred, target_names=CLASSES,
                                    digits=4, output_dict=True)
print(report_str)

with open(os.path.join(RESULT_DIR, 'classification_report.txt'), 'w') as f:
    f.write("Wheat Disease Detection — Classification Report\n")
    f.write("="*50 + "\n\n")
    f.write(report_str)
print(f"  Saved → results/classification_report.txt")

# ─────────────────────────────────────────────
#  2. CONFUSION MATRIX
# ─────────────────────────────────────────────
print("\n  Generating confusion matrix...")

cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=CLASSES,
    yticklabels=CLASSES,
    linewidths=0.5,
    ax=ax
)
ax.set_title('Confusion Matrix — Wheat Disease Detection', fontsize=14, fontweight='bold', pad=15)
ax.set_ylabel('True Label',      fontsize=12)
ax.set_xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=30, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

cm_path = os.path.join(RESULT_DIR, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"  Saved → results/confusion_matrix.png")

# ─────────────────────────────────────────────
#  3. PER-CLASS ACCURACY BAR CHART
# ─────────────────────────────────────────────
print("\n  Generating per-class accuracy chart...")

per_class_acc = []
for i in range(NUM_CLASSES):
    mask = y_true == i
    acc_i = np.mean(y_pred[mask] == y_true[mask]) if mask.sum() > 0 else 0.0
    per_class_acc.append(acc_i)
    print(f"    {CLASSES[i]:<15} : {acc_i*100:.2f}%")

colors = ['#2ecc71' if a >= 0.90 else '#f39c12' if a >= 0.75 else '#e74c3c'
          for a in per_class_acc]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(CLASSES, [a*100 for a in per_class_acc], color=colors,
              edgecolor='white', linewidth=1.2)
ax.set_title('Per-Class Accuracy', fontsize=14, fontweight='bold')
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 110)
ax.axhline(y=90, color='gray', linestyle='--', alpha=0.5, label='90% line')

for bar, acc_i in zip(bars, per_class_acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f'{acc_i*100:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.xticks(rotation=20, ha='right')
plt.legend()
plt.tight_layout()

bar_path = os.path.join(RESULT_DIR, 'per_class_accuracy.png')
plt.savefig(bar_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"  Saved → results/per_class_accuracy.png")

# ─────────────────────────────────────────────
#  4. SAMPLE PREDICTIONS (correct + wrong)
# ─────────────────────────────────────────────
print("\n  Generating sample predictions...")

# Collect raw images for display (unbatched)
raw_images  = []
raw_labels  = []

for images, labels in test_ds_raw.unbatch().take(500):
    raw_images.append(images.numpy().astype(np.uint8))
    raw_labels.append(np.argmax(labels.numpy()))

raw_images = np.array(raw_images)
raw_labels = np.array(raw_labels)

prepped  = preprocess_input(raw_images.astype(np.float32))
probs    = []
for i in range(0, len(prepped), BATCH_SIZE):
    batch = prepped[i:i+BATCH_SIZE]
    prob  = model(batch, training=False).numpy()
    probs.append(prob)
probs = np.concatenate(probs, axis=0)
preds = np.argmax(probs, axis=1)

correct_idx = np.where(preds == raw_labels)[0]
wrong_idx   = np.where(preds != raw_labels)[0]

def plot_samples(indices, title, filename, n=8):
    n = min(n, len(indices))
    if n == 0:
        print(f"  No samples found for: {title}")
        return
    fig, axes = plt.subplots(2, n//2, figsize=(16, 7))
    fig.suptitle(title, fontsize=14, fontweight='bold')
    axes = axes.flatten()
    for j, idx in enumerate(indices[:n]):
        axes[j].imshow(raw_images[idx])
        axes[j].axis('off')
        true_cls = CLASSES[raw_labels[idx]]
        pred_cls = CLASSES[preds[idx]]
        conf     = probs[idx][preds[idx]] * 100
        color    = '#2ecc71' if raw_labels[idx] == preds[idx] else '#e74c3c'
        axes[j].set_title(
            f"True: {true_cls}\nPred: {pred_cls}\n{conf:.1f}%",
            fontsize=9, color=color, fontweight='bold'
        )
    plt.tight_layout()
    path = os.path.join(RESULT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved → results/{filename}")

plot_samples(correct_idx, '✅ Correct Predictions', 'correct_predictions.png')
plot_samples(wrong_idx,   '❌ Wrong Predictions',   'wrong_predictions.png')

# ─────────────────────────────────────────────
#  5. SAVE FULL RESULTS JSON
# ─────────────────────────────────────────────
results = {
    "overall_accuracy"    : round(float(overall_acc), 4),
    "per_class_accuracy"  : {CLASSES[i]: round(float(per_class_acc[i]), 4)
                              for i in range(NUM_CLASSES)},
    "classification_report": report_dict
}
with open(os.path.join(RESULT_DIR, 'evaluation_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n  Full results saved → results/evaluation_results.json")

# ─────────────────────────────────────────────
#  FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  EVALUATION COMPLETE")
print("="*55)
print(f"  Overall Accuracy : {overall_acc*100:.2f}%")
print(f"\n  {'Class':<15} {'Accuracy':>10} {'F1':>8}")
print(f"  {'─'*35}")
for i, cls in enumerate(CLASSES):
    f1 = report_dict[cls]['f1-score']
    print(f"  {cls:<15} {per_class_acc[i]*100:>9.2f}% {f1:>8.4f}")
print(f"\n  Output files saved in: {RESULT_DIR}")
print("="*55 + "\n")