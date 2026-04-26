"""
Wheat Disease Detection — Grad-CAM Visualization (FIXED)
=========================================================
FIX: grad_model built from efficientnet submodel's input directly,
     bypassing augmentation layers which broke the graph connection.

Output : D:/wheat_disease_detection/results/gradcam/
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ─────────────────────────────────────────────
#  GPU
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"\n  GPU ready : {[g.name for g in gpus]}")
else:
    print("\n  Running on CPU")

# ─────────────────────────────────────────────
#  CONFIGURATION — must match train.py exactly
# ─────────────────────────────────────────────
DATA_DIR        = r"D:\wheat_disease_detection\data\processed"
MODEL_DIR       = r"D:\wheat_disease_detection\models"
RESULT_DIR      = r"D:\wheat_disease_detection\results\gradcam"
WEIGHTS_PATH    = os.path.join(MODEL_DIR, 'final_weights.h5')

IMG_SIZE        = (224, 224)
BATCH_SIZE      = 16
NUM_CLASSES     = 5
SEED            = 42
UNFREEZE_LAYERS = 50

CLASSES = ['brown_rust', 'healthy', 'loose_smut', 'septoria', 'yellow_rust']

Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
#  REBUILD MODEL — same as train.py / evaluate.py
# ─────────────────────────────────────────────
def build_model():
    base = EfficientNetB3(
        weights='imagenet',
        include_top=False,
        input_shape=(*IMG_SIZE, 3)
    )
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
print(f"  Weights loaded ✓")

# ─────────────────────────────────────────────
#  BUILD GRAD-CAM MODEL (FIXED)
#
#  Problem: augmentation layers inside model break the graph.
#  Fix: bypass augmentation by using efficientnet submodel's
#       input directly, then wire the head layers manually.
#
#  grad_model input  : efficientnet's own input (post-augmentation)
#  grad_model output : [last_conv_output, final_predictions]
# ─────────────────────────────────────────────
print("\n  Building Grad-CAM model...")

eff_layer      = model.get_layer('efficientnetb3')
last_conv      = eff_layer.get_layer('top_conv')

# Get head layers (after efficientnet)
gap_layer      = model.get_layer('global_average_pooling2d')
bn_layer       = model.get_layer('batch_normalization')
dense_layer    = model.get_layer('dense')
out_layer      = model.get_layer('dense_1')

# Wire: efficientnet_input → [conv_output, predictions]
eff_input      = eff_layer.input          # shape (None, 224, 224, 3)
conv_out       = last_conv.output         # shape (None, 7, 7, 1536)
eff_out        = eff_layer.output         # shape (None, 7, 7, 1536)

x_head = gap_layer(eff_out)              # (None, 1536)
x_head = bn_layer(x_head)               # (None, 1536)
x_head = dense_layer(x_head)            # (None, 256)
predictions    = out_layer(x_head)       # (None, 5)

grad_model = Model(
    inputs  = eff_input,
    outputs = [conv_out, predictions]
)

print(f"  Grad-CAM target layer : top_conv")
print(f"  Conv output shape     : {conv_out.shape}")
print(f"  grad_model built ✓")

# ─────────────────────────────────────────────
#  GRAD-CAM FUNCTION
# ─────────────────────────────────────────────
def make_gradcam_heatmap(orig_img_uint8, pred_index=None):
    """
    orig_img_uint8 : raw image uint8 (224, 224, 3)
    Returns heatmap (H, W) values in [0, 1]
    """
    # Preprocess: [0,255] → EfficientNet scale, add batch dim
    img = preprocess_input(
        orig_img_uint8.astype(np.float32)[np.newaxis, ...]
    )

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img, training=False)
        tape.watch(conv_outputs)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_index]

    grads       = tape.gradient(class_channel, conv_outputs)
    pooled      = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap     = conv_outputs[0] @ pooled[..., tf.newaxis]
    heatmap     = tf.squeeze(heatmap)
    heatmap     = tf.maximum(heatmap, 0)
    heatmap     = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), preds.numpy()[0]


def overlay_heatmap(orig_img, heatmap, alpha=0.45):
    """Resize heatmap and overlay on original image."""
    h_resized   = cv2.resize(heatmap, (orig_img.shape[1], orig_img.shape[0]))
    h_uint8     = np.uint8(255 * h_resized)
    h_colored   = cv2.applyColorMap(h_uint8, cv2.COLORMAP_JET)
    h_colored   = cv2.cvtColor(h_colored, cv2.COLOR_BGR2RGB)
    result      = cv2.addWeighted(
        orig_img.astype(np.float32),   1 - alpha,
        h_colored.astype(np.float32),  alpha, 0
    )
    return np.clip(result, 0, 255).astype(np.uint8)

# ─────────────────────────────────────────────
#  LOAD TEST IMAGES — 2 per class
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  Collecting test images (2 per class)")
print("="*55)

SAMPLES = 2
selected = {cls: [] for cls in CLASSES}

test_ds_raw = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, 'test'),
    labels='inferred',
    label_mode='categorical',
    class_names=CLASSES,
    image_size=IMG_SIZE,
    batch_size=1,
    shuffle=True,
    seed=SEED
)

for image, label in test_ds_raw:
    cls_idx  = int(np.argmax(label.numpy()))
    cls_name = CLASSES[cls_idx]
    if len(selected[cls_name]) < SAMPLES:
        selected[cls_name].append(image.numpy()[0].astype(np.uint8))
    if all(len(v) == SAMPLES for v in selected.values()):
        break

# ─────────────────────────────────────────────
#  GENERATE GRAD-CAM GRID (all classes)
# ─────────────────────────────────────────────
print("\n  Generating Grad-CAM grid...")

n_cols = SAMPLES * 3     # original | heatmap | overlay  ×  SAMPLES
n_rows = NUM_CLASSES
fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(n_cols * 3.0, n_rows * 3.2))
fig.suptitle('Grad-CAM — What the Model Focuses On',
             fontsize=15, fontweight='bold', y=1.01)

# Column headers
headers = []
for s in range(SAMPLES):
    headers += [f'Sample {s+1}\nOriginal',
                f'Sample {s+1}\nHeatmap',
                f'Sample {s+1}\nOverlay']
for col_i, h in enumerate(headers):
    axes[0, col_i].set_title(h, fontsize=9, fontweight='bold', pad=6)

for row_i, cls_name in enumerate(CLASSES):
    axes[row_i, 0].set_ylabel(
        cls_name.replace('_', '\n'),
        fontsize=10, fontweight='bold',
        rotation=0, labelpad=65, va='center'
    )

    for s_i, orig_img in enumerate(selected[cls_name]):
        col_base = s_i * 3

        heatmap, probs = make_gradcam_heatmap(orig_img)
        pred_idx   = int(np.argmax(probs))
        pred_cls   = CLASSES[pred_idx]
        confidence = probs[pred_idx] * 100
        correct    = pred_cls == cls_name
        color      = '#2ecc71' if correct else '#e74c3c'
        tick       = '✓' if correct else '✗'

        overlay        = overlay_heatmap(orig_img, heatmap)
        heatmap_disp   = plt.cm.jet(heatmap)[..., :3]

        axes[row_i, col_base].imshow(orig_img)
        axes[row_i, col_base].axis('off')
        axes[row_i, col_base].set_xlabel(
            f"{tick} {pred_cls}\n{confidence:.1f}%",
            fontsize=8, color=color, fontweight='bold'
        )

        axes[row_i, col_base+1].imshow(heatmap_disp)
        axes[row_i, col_base+1].axis('off')
        axes[row_i, col_base+1].set_xlabel('activation', fontsize=7, color='gray')

        axes[row_i, col_base+2].imshow(overlay)
        axes[row_i, col_base+2].axis('off')
        axes[row_i, col_base+2].set_xlabel('overlay', fontsize=7, color='gray')

        print(f"  [{cls_name}] sample {s_i+1} → "
              f"{tick} {pred_cls} ({confidence:.1f}%)")

plt.tight_layout()
grid_path = os.path.join(RESULT_DIR, 'gradcam_all_classes.png')
plt.savefig(grid_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"\n  Saved → results/gradcam/gradcam_all_classes.png")

# ─────────────────────────────────────────────
#  INDIVIDUAL HIGH-RES PER CLASS
# ─────────────────────────────────────────────
print("\n  Generating individual Grad-CAMs...")

for cls_name, images in selected.items():
    fig, axes = plt.subplots(len(images), 3,
                             figsize=(10, 4 * len(images)))
    if len(images) == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle(f'Grad-CAM — {cls_name.replace("_", " ").title()}',
                 fontsize=14, fontweight='bold')

    for i, orig_img in enumerate(images):
        heatmap, probs = make_gradcam_heatmap(orig_img)
        pred_idx   = int(np.argmax(probs))
        pred_cls   = CLASSES[pred_idx]
        confidence = probs[pred_idx] * 100
        correct    = pred_cls == cls_name
        color      = '#2ecc71' if correct else '#e74c3c'

        overlay      = overlay_heatmap(orig_img, heatmap)
        heatmap_disp = plt.cm.jet(heatmap)[..., :3]

        axes[i, 0].imshow(orig_img)
        axes[i, 0].set_title('Original', fontsize=11)
        axes[i, 0].axis('off')
        axes[i, 0].set_xlabel(
            f"True: {cls_name}\nPred: {pred_cls} ({confidence:.1f}%)",
            fontsize=9, color=color, fontweight='bold'
        )
        axes[i, 1].imshow(heatmap_disp)
        axes[i, 1].set_title('Activation Heatmap', fontsize=11)
        axes[i, 1].axis('off')

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title('Grad-CAM Overlay', fontsize=11)
        axes[i, 2].axis('off')

    plt.tight_layout()
    path = os.path.join(RESULT_DIR, f'gradcam_{cls_name}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → results/gradcam/gradcam_{cls_name}.png")

# ─────────────────────────────────────────────
#  SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  GRAD-CAM COMPLETE")
print("="*55)
print(f"  gradcam_all_classes.png  ← use this in report")
for cls in CLASSES:
    print(f"  gradcam_{cls}.png")
print(f"\n  All saved in: {RESULT_DIR}")
print("="*55 + "\n")