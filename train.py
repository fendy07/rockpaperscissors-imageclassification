"""Latih ulang MobileNetV2 (sama persis dengan RPS_CNN_Revisi.ipynb) lalu simpan untuk demo Gradio."""
import os, sys, json, shutil
import numpy as np
import splitfolders
import tensorflow as tf
import keras
from keras import layers

SEED = 42
keras.utils.set_random_seed(SEED)
ROOT = os.path.dirname(os.path.abspath(__file__))
# Pemakaian: python train.py [folder_dataset] [folder_output]
SOURCE_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'data', 'rockpaperscissors', 'rps-cv-images')
SPLIT_DIR  = os.path.join(ROOT, 'data', 'rps_split')   # dihapus dan dibuat ulang setiap kali jalan
OUT_DIR    = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'app')
CLASSES    = ['paper', 'rock', 'scissors']
IMG_SIZE   = (160, 240)
BATCH_SIZE = 32
EPOCHS_TL_HEAD = int(os.environ.get('EPOCHS_TL_HEAD', 8))
EPOCHS_TL_FINE = int(os.environ.get('EPOCHS_TL_FINE', 8))

if os.path.isdir(SPLIT_DIR):
    shutil.rmtree(SPLIT_DIR)
splitfolders.ratio(SOURCE_DIR, output=SPLIT_DIR, seed=SEED, ratio=(0.70, 0.15, 0.15))
train_dir, val_dir, test_dir = (os.path.join(SPLIT_DIR, s) for s in ('train', 'val', 'test'))

common = dict(labels='inferred', label_mode='categorical', class_names=CLASSES,
              image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED)
train_ds = keras.utils.image_dataset_from_directory(train_dir, shuffle=True,  **common)
val_ds   = keras.utils.image_dataset_from_directory(val_dir,   shuffle=False, **common)
test_ds  = keras.utils.image_dataset_from_directory(test_dir,  shuffle=False, **common)
class_names = train_ds.class_names
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

data_augmentation = keras.Sequential([
    layers.RandomFlip('horizontal_and_vertical', seed=SEED),
    layers.RandomRotation(0.1, seed=SEED),
    layers.RandomZoom(0.15, seed=SEED),
    layers.RandomTranslation(0.1, 0.1, seed=SEED),
    layers.RandomContrast(0.2, seed=SEED),
], name='augmentasi')

def make_callbacks():
    return [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-6, verbose=1),
    ]

base = keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights='imagenet')
base.trainable = False
inputs = keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(CLASSES), activation='softmax')(x)
tl = keras.Model(inputs, outputs, name='mobilenetv2_tl')

tl.compile(optimizer=keras.optimizers.Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
h1 = tl.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_TL_HEAD, callbacks=make_callbacks(), verbose=2)

base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
tl.compile(optimizer=keras.optimizers.Adam(1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
tl.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_TL_HEAD + EPOCHS_TL_FINE,
       initial_epoch=len(h1.history['loss']), callbacks=make_callbacks(), verbose=2)

loss, acc = tl.evaluate(test_ds, verbose=0)
print(f'TEST loss={loss:.4f} acc={acc:.4f}')

os.makedirs(os.path.join(OUT_DIR, 'models'), exist_ok=True)
model_path = os.path.join(OUT_DIR, 'models', 'rps_mobilenetv2.keras')
tl.save(model_path)
# Simpan ulang tanpa state optimizer supaya file lebih kecil (sekitar 22 MB -> 9,6 MB)
keras.models.load_model(model_path, compile=False).save(model_path)
with open(os.path.join(OUT_DIR, 'models', 'config.json'), 'w') as f:
    json.dump({'class_names': class_names, 'img_size': list(IMG_SIZE),
               'test_accuracy': round(float(acc), 4), 'test_loss': round(float(loss), 4),
               'n_test': int(sum(len(os.listdir(os.path.join(test_dir, c))) for c in CLASSES))}, f, indent=2)
print('saved')
