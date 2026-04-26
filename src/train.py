"""
Wheat Disease Detection — Training Script v3 (FIXED)
========================================================
Model  : EfficientNetB3 (Transfer Learning)
Classes: brown_rust | healthy | loose_smut | septoria | yellow_rust
Input  : D:/wheat_disease_detection/data/processed/
Output : D:/wheat_disease_detection/models/
TF     : 2.10.0 (last version with native Windows GPU support)

FIXES vs v2:
  [1] preprocess_input() used instead of Rescaling(1./255)
      EfficientNetB3 expects raw pixels [0,255] — NOT normalized [0,1]
      This was the #1 reason accuracy was stuck at ~60%
  [2] Mixed precision DISABLED — was causing loss spikes on DirectML GPU
  [3] Dense head simplified: 3 layers → 1 layer
      Deep head overfits with only ~4k training samples
  [4] Phase 2 LR increased: 5e-5 → 1e-4
      float32 training is more stable, can handle higher LR
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import logging
import tensorflow as tf

# ─────────────────────────────────────────────
#  SUPPRESS HARMLESS WARNINGS
# ─────────────────────────────────────────────
logging.getLogger('tensorflow').setLevel(logging.ERROR)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['XLA_FLAGS'] = '--xla_gpu_strict_conv_algorithm_picker=false'

# ─────────────────────────────────────────────
#  GPU CONFIGURATION
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"\n  GPU detected and configured: {[g.name for g in gpus]}")
    except RuntimeError as e:
        print(f"  GPU config error: {e}")
else:
    print("\n  No GPU detected — running on CPU")

print(f"  TensorFlow version : {tf.__version__}")
print(f"  GPUs available     : {tf.config.list_physical_devices('GPU')}")
print(f"  CPUs available     : {tf.config.list_physical_devices('CPU')}")

from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3

# ✅ FIX 1: Import EfficientNetB3's own preprocessing function
# This scales pixels correctly for the ImageNet-pretrained weights
from tensorflow.keras.applications.efficientnet import preprocess_input

from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, CSVLogger
)

# ✅ FIX 2: Mixed precision DISABLED
# float16 was causing unstable loss spikes on DirectML (RTX 3050)
# float32 is slower but gives stable, correct gradients
print("  Mixed precision     : DISABLED (float32 — stable training)")
print("  XLA JIT             : disabled (insufficient VRAM for scratch buffers)")

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
DATA_DIR   = r"D:\wheat_disease_detection\data\processed"
MODEL_DIR  = r"D:\wheat_disease_detection\models"
RESULT_DIR = r"D:\wheat_disease_detection\results"

IMG_SIZE    = (224, 224)
BATCH_SIZE  = 16        # increased from 8 — float32 is stable, 16 is fine
NUM_CLASSES = 5
SEED        = 42

PHASE1_EPOCHS   = 15
PHASE1_LR       = 1e-3
PHASE2_EPOCHS   = 35
PHASE2_LR       = 1e-4   # ✅ FIX 4: increased from 5e-5 → 1e-4
UNFREEZE_LAYERS = 50

CLASSES = ['brown_rust', 'healthy', 'loose_smut', 'septoria', 'yellow_rust']

# ─────────────────────────────────────────────
#  CREATE OUTPUT FOLDERS
# ─────────────────────────────────────────────
Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
#  SAFE MODEL CHECKPOINT (unchanged — your version was fine)
# ─────────────────────────────────────────────
class SafeModelCheckpoint(keras.callbacks.Callback):
    def __init__(self, weights_path, monitor='val_accuracy', verbose=1):
        super().__init__()
        self.weights_path = weights_path
        self.monitor      = monitor
        self.verbose      = verbose
        self.best         = -np.inf

    def on_epoch_end(self, epoch, logs=None):
        logs    = logs or {}
        current = float(logs.get(self.monitor, -np.inf))
        if current > self.best:
            if self.verbose:
                print(f"\nEpoch {epoch+1}: {self.monitor} improved "
                      f"from {self.best:.5f} to {current:.5f}")
                print(f"  Saving weights → {self.weights_path}")
            self.best = current
            self.model.save_weights(self.weights_path)
        else:
            if self.verbose:
                print(f"\nEpoch {epoch+1}: {self.monitor} "
                      f"did not improve from {self.best:.5f}")

# ─────────────────────────────────────────────
#  LOAD DATASETS (raw pixels — no normalization here)
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  Loading Data")
print("="*55)

def load_dataset(split, shuffle=False):
    return keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, split),
        labels='inferred',
        label_mode='categorical',
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED
    )

train_ds_raw = load_dataset('train', shuffle=True)
val_ds_raw   = load_dataset('val',   shuffle=False)
test_ds_raw  = load_dataset('test',  shuffle=False)

# ─────────────────────────────────────────────
#  COMPUTE CLASS WEIGHTS (unchanged)
# ─────────────────────────────────────────────
print("\n  Computing class weights...")

class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
for _, labels in train_ds_raw.unbatch():
    class_counts[np.argmax(labels.numpy())] += 1

print(f"  Samples per class : {dict(zip(CLASSES, class_counts.tolist()))}")

total_samples = int(class_counts.sum())
class_weight_dict = {
    int(i): float(total_samples) / float(NUM_CLASSES * int(count))
    for i, count in enumerate(class_counts)
}

for k, v in class_weight_dict.items():
    assert type(k) is int,   f"Key {k} is not int!"
    assert type(v) is float, f"Value {v} is not float!"

print(f"  Class weights (verified pure Python):")
for i, cls in enumerate(CLASSES):
    print(f"    {cls:<15} → {class_weight_dict[i]:.4f}")

# ─────────────────────────────────────────────
#  BUILD PIPELINES
#  ✅ FIX 1 applied here: preprocess_input() replaces Rescaling(1./255)
#  preprocess_input scales [0,255] → [-1, 1] which is what EfficientNet expects
# ─────────────────────────────────────────────
train_ds = train_ds_raw.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

val_ds = val_ds_raw.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

test_ds = test_ds_raw.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

print(f"\n  Classes : {CLASSES}")

class_indices = {name: i for i, name in enumerate(CLASSES)}
with open(os.path.join(MODEL_DIR, 'class_indices.json'), 'w') as f:
    json.dump(class_indices, f, indent=2)
print(f"  Class indices saved → models/class_indices.json")

# ─────────────────────────────────────────────
#  BUILD MODEL
#  ✅ FIX 3: Dense head simplified — was 512→256→128, now 256 only
#  Too many layers overfit with ~4k samples
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  Building EfficientNetB3 Model")
print("="*55)

def build_model(learning_rate):
    base = EfficientNetB3(
        weights='imagenet',
        include_top=False,
        input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3))

    # Moderate augmentation — applied on GPU during training only
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.15)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    x = layers.RandomContrast(0.1)(x)

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)

    # ✅ FIX 3: Single dense layer — cleaner, less overfit
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.5)(x)

    # dtype=float32 for numerical stability (no mixed precision)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', dtype='float32')(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model, base

model, base_model = build_model(PHASE1_LR)
model.summary()

# ─────────────────────────────────────────────
#  CALLBACKS (unchanged — your version was correct)
# ─────────────────────────────────────────────
def get_callbacks(phase):
    weights_path = os.path.join(MODEL_DIR, f'best_weights_phase{phase}.h5')
    return [
        SafeModelCheckpoint(
            weights_path=weights_path,
            monitor='val_accuracy',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=3,
            min_lr=float(1e-7),
            verbose=1
        ),
        CSVLogger(
            os.path.join(RESULT_DIR, f'training_log_phase{phase}.csv')
        )
    ]

# ─────────────────────────────────────────────
#  PHASE 1 — Train top layers only
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  PHASE 1 — Training top layers (base frozen)")
print("="*55)

history1 = model.fit(
    train_ds,
    epochs=PHASE1_EPOCHS,
    validation_data=val_ds,
    class_weight=class_weight_dict,
    callbacks=get_callbacks(1),
    verbose=1
)

p1_best = max(history1.history['val_accuracy'])
print(f"\n  Phase 1 best val accuracy : {p1_best:.4f} ({p1_best*100:.2f}%)")

# ─────────────────────────────────────────────
#  PHASE 2 — Fine-tune last N layers
# ─────────────────────────────────────────────
print("\n" + "="*55)
print(f"  PHASE 2 — Fine-tuning last {UNFREEZE_LAYERS} layers")
print("="*55)

base_model.trainable = True
for layer in base_model.layers[:-UNFREEZE_LAYERS]:
    layer.trainable = False

trainable = sum([tf.size(w).numpy() for w in model.trainable_weights])
print(f"  Trainable parameters after unfreeze : {trainable:,}")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=float(PHASE2_LR)),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_ds,
    epochs=PHASE2_EPOCHS,
    validation_data=val_ds,
    class_weight=class_weight_dict,
    callbacks=get_callbacks(2),
    verbose=1
)

p2_best = max(history2.history['val_accuracy'])
print(f"\n  Phase 2 best val accuracy : {p2_best:.4f} ({p2_best*100:.2f}%)")

# ─────────────────────────────────────────────
#  SAVE FINAL WEIGHTS
# ─────────────────────────────────────────────
final_weights_path = os.path.join(MODEL_DIR, 'final_weights.h5')
model.save_weights(final_weights_path)
print(f"\n  Final weights saved → {final_weights_path}")
print(f"  To reload: call build_model() then model.load_weights('{final_weights_path}')")

# ─────────────────────────────────────────────
#  EVALUATE ON TEST SET
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  Evaluating on Test Set")
print("="*55)

loss, accuracy = model.evaluate(test_ds, verbose=1)
print(f"\n  Test Loss     : {loss:.4f}")
print(f"  Test Accuracy : {accuracy:.4f}  ({accuracy*100:.2f}%)")

results = {
    "test_loss"       : float(loss),
    "test_accuracy"   : float(accuracy),
    "phase1_best_val" : float(p1_best),
    "phase2_best_val" : float(p2_best),
    "classes"         : CLASSES,
    "class_weights"   : {CLASSES[i]: round(float(w), 4)
                         for i, w in class_weight_dict.items()}
}
with open(os.path.join(RESULT_DIR, 'test_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"  Results saved → results/test_results.json")

# ─────────────────────────────────────────────
#  PLOT TRAINING CURVES
# ─────────────────────────────────────────────
def combine(h1, h2, key):
    return h1.history[key] + h2.history[key]

acc      = combine(history1, history2, 'accuracy')
val_acc  = combine(history1, history2, 'val_accuracy')
loss_h   = combine(history1, history2, 'loss')
val_loss = combine(history1, history2, 'val_loss')
all_ep   = range(1, len(acc) + 1)
split_ep = len(history1.history['accuracy'])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('EfficientNetB3 — Wheat Disease Detection', fontsize=14, fontweight='bold')

axes[0].plot(all_ep, acc,     label='Train', linewidth=2)
axes[0].plot(all_ep, val_acc, label='Val',   linewidth=2)
axes[0].axvline(x=split_ep, color='gray', linestyle='--', alpha=0.6, label='Fine-tune start')
axes[0].set_title('Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(all_ep, loss_h,  label='Train', linewidth=2)
axes[1].plot(all_ep, val_loss,label='Val',   linewidth=2)
axes[1].axvline(x=split_ep, color='gray', linestyle='--', alpha=0.6, label='Fine-tune start')
axes[1].set_title('Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
curve_path = os.path.join(RESULT_DIR, 'training_curves.png')
plt.savefig(curve_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"\n  Curves saved → {curve_path}")

print("\n" + "="*55)
print("  Training Complete!")
print(f"  Phase 1 best val  : {p1_best*100:.2f}%")
print(f"  Phase 2 best val  : {p2_best*100:.2f}%")
print(f"  Final test acc    : {accuracy*100:.2f}%")
print(f"  Weights saved at  : {final_weights_path}")
print("="*55 + "\n")