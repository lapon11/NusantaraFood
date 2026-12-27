
import os
import json
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =====================================
# 1. PENGATURAN
# =====================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

EPOCHS = 20
FINE_TUNE_EPOCHS = 10

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/validation"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

tf.keras.utils.set_random_seed(42)

# =====================================
# 2. MEMUAT DATASET
# =====================================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    rescale=1./255
)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
    seed=42
)

val_data = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# Pastikan urutan kelas sama
if train_data.class_indices != val_data.class_indices:
    raise ValueError(
        "Urutan kelas dataset training dan validation berbeda!"
    )

num_classes = train_data.num_classes

class_names = list(train_data.class_indices.keys())

print("\nDAFTAR KELAS:")
print(class_names)

print("\nJUMLAH DATA:")
print("Training:", train_data.samples)
print("Validation:", val_data.samples)
print("Jumlah kelas:", num_classes)

# Simpan nama kelas
with open(
    os.path.join(MODEL_DIR, "class_names.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(class_names, f, indent=4, ensure_ascii=False)


# =====================================
# 3. CALLBACKS
# =====================================

def create_callbacks(model_name):

    return [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        ModelCheckpoint(
            filepath=os.path.join(
                MODEL_DIR,
                f"{model_name}_best.keras"
            ),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]


# =====================================
# 4. MODEL CUSTOM CNN
# =====================================

def create_cnn():

    model = models.Sequential([

        layers.Input(shape=(224, 224, 3)),

        layers.Conv2D(
            32, 3, activation="relu"
        ),
        layers.MaxPooling2D(),

        layers.Conv2D(
            64, 3, activation="relu"
        ),
        layers.MaxPooling2D(),

        layers.Conv2D(
            128, 3, activation="relu"
        ),
        layers.MaxPooling2D(),

        layers.Flatten(),

        layers.Dense(
            128, activation="relu"
        ),

        layers.Dropout(0.5),

        layers.Dense(
            num_classes,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


print("\n=====================================")
print("TRAINING MODEL CUSTOM CNN")
print("=====================================")

cnn = create_cnn()

cnn_history = cnn.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=create_callbacks("cnn")
)

# Muat model CNN terbaik
cnn = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "cnn_best.keras")
)

cnn.save(
    os.path.join(MODEL_DIR, "cnn_model.keras")
)

print("\nCUSTOM CNN SELESAI!")


# =====================================
# 5. MODEL MOBILENETV2
# =====================================

print("\n=====================================")
print("TRAINING MODEL MOBILENETV2")
print("=====================================")

train_data.reset()
val_data.reset()

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Bekukan seluruh lapisan awal
base_model.trainable = False

inputs = layers.Input(
    shape=(224, 224, 3)
)

# Preprocessing MobileNetV2
x = layers.Rescaling(
    2.0,
    offset=-1
)(inputs)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

mobilenet = models.Model(
    inputs,
    outputs
)

mobilenet.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# =====================================
# TAHAP 1: FEATURE EXTRACTION
# =====================================

print("\nTAHAP 1: FEATURE EXTRACTION")

mobilenet_history = mobilenet.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=create_callbacks("mobilenet_stage1")
)

# Muat model terbaik tahap pertama
stage1_path = os.path.join(
    MODEL_DIR,
    "mobilenet_stage1_best.keras"
)

mobilenet = tf.keras.models.load_model(
    stage1_path
)

val_data.reset()

stage1_results = mobilenet.evaluate(
    val_data,
    verbose=1
)

stage1_val_loss = stage1_results[0]
stage1_val_accuracy = stage1_results[1]

print("\nHASIL TAHAP 1")
print("Validation Loss:", stage1_val_loss)
print("Validation Accuracy:", stage1_val_accuracy)


# =====================================
# TAHAP 2: FINE TUNING
# =====================================

print("\n=====================================")
print("TAHAP 2: FINE TUNING MOBILENETV2")
print("=====================================")

# Buka kembali lapisan MobileNetV2
base_model = mobilenet.get_layer(
    "mobilenetv2_1.00_224"
)

base_model.trainable = True

# Bekukan sebagian besar lapisan
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Batch Normalization tetap dibekukan
for layer in base_model.layers:

    if isinstance(
        layer,
        layers.BatchNormalization
    ):
        layer.trainable = False

print(
    "Jumlah lapisan yang dapat dilatih:",
    sum(
        layer.trainable
        for layer in base_model.layers
    )
)

# Compile ulang dengan learning rate kecil
mobilenet.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

train_data.reset()
val_data.reset()

fine_tune_history = mobilenet.fit(
    train_data,
    validation_data=val_data,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=create_callbacks("mobilenet_stage2")
)

# Muat model terbaik tahap kedua
stage2_path = os.path.join(
    MODEL_DIR,
    "mobilenet_stage2_best.keras"
)

fine_tuned_model = tf.keras.models.load_model(
    stage2_path
)

val_data.reset()

stage2_results = fine_tuned_model.evaluate(
    val_data,
    verbose=1
)

stage2_val_loss = stage2_results[0]
stage2_val_accuracy = stage2_results[1]

print("\nHASIL TAHAP 2")
print("Validation Loss:", stage2_val_loss)
print("Validation Accuracy:", stage2_val_accuracy)


# =====================================
# 6. MEMILIH MODEL TERBAIK
# =====================================

if stage2_val_loss <= stage1_val_loss:

    print("\nFine tuning memberikan hasil lebih baik.")

    best_mobilenet = fine_tuned_model

    selected_stage = "Fine Tuning"

else:

    print("\nFine tuning tidak meningkatkan hasil.")
    print("Menggunakan model terbaik tahap pertama.")

    best_mobilenet = tf.keras.models.load_model(
        stage1_path
    )

    selected_stage = "Feature Extraction"

best_mobilenet.save(
    os.path.join(
        MODEL_DIR,
        "mobilenetv2_model.keras"
    )
)

print("\nMODEL MOBILENETV2 TERBAIK:")
print(selected_stage)


# =====================================
# 7. HASIL TRAINING
# =====================================

def get_best_history(history):

    best_index = int(
        np.argmin(history.history["val_loss"])
    )

    return {
        "train_accuracy": float(
            history.history["accuracy"][best_index]
        ),

        "validation_accuracy": float(
            history.history["val_accuracy"][best_index]
        ),

        "validation_loss": float(
            history.history["val_loss"][best_index]
        )
    }


cnn_results = get_best_history(
    cnn_history
)

stage1_history_results = get_best_history(
    mobilenet_history
)

stage2_history_results = get_best_history(
    fine_tune_history
)

if selected_stage == "Fine Tuning":

    mobilenet_train_accuracy = (
        stage2_history_results["train_accuracy"]
    )

    mobilenet_val_accuracy = stage2_val_accuracy
    mobilenet_val_loss = stage2_val_loss

else:

    mobilenet_train_accuracy = (
        stage1_history_results["train_accuracy"]
    )

    mobilenet_val_accuracy = stage1_val_accuracy
    mobilenet_val_loss = stage1_val_loss


results = {

    "CNN": {
        "train_accuracy": cnn_results["train_accuracy"],
        "validation_accuracy": cnn_results["validation_accuracy"],
        "validation_loss": cnn_results["validation_loss"]
    },

    "MobileNetV2": {
        "selected_stage": selected_stage,
        "train_accuracy": mobilenet_train_accuracy,
        "validation_accuracy": float(mobilenet_val_accuracy),
        "validation_loss": float(mobilenet_val_loss),
        "stage1_validation_accuracy": float(stage1_val_accuracy),
        "stage2_validation_accuracy": float(stage2_val_accuracy)
    }
}

with open(
    os.path.join(MODEL_DIR, "results.json"),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4,
        ensure_ascii=False
    )


# =====================================
# 8. GRAFIK TRAINING
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    cnn_history.history["accuracy"],
    label="CNN Training"
)

plt.plot(
    cnn_history.history["val_accuracy"],
    label="CNN Validation"
)

plt.title("Custom CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(MODEL_DIR, "cnn_accuracy.png")
)

plt.close()


plt.figure(figsize=(10, 5))

plt.plot(
    mobilenet_history.history["accuracy"],
    label="MobileNetV2 Training"
)

plt.plot(
    mobilenet_history.history["val_accuracy"],
    label="MobileNetV2 Validation"
)

plt.plot(
    np.arange(
        len(mobilenet_history.history["accuracy"]),
        len(mobilenet_history.history["accuracy"])
        + len(fine_tune_history.history["accuracy"])
    ),
    fine_tune_history.history["accuracy"],
    label="Fine Tuning Training"
)

plt.plot(
    np.arange(
        len(mobilenet_history.history["val_accuracy"]),
        len(mobilenet_history.history["val_accuracy"])
        + len(fine_tune_history.history["val_accuracy"])
    ),
    fine_tune_history.history["val_accuracy"],
    label="Fine Tuning Validation"
)

plt.title("MobileNetV2 Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(MODEL_DIR, "mobilenetv2_accuracy.png")
)

plt.close()


# =====================================
# 9. SELESAI
# =====================================

print("\n=====================================")
print("TRAINING SELESAI!")
print("=====================================")

print("\nHASIL AKHIR:")

print(
    json.dumps(
        results,
        indent=4,
        ensure_ascii=False
    )
)

print("\nModel tersimpan di folder models/")
print("CNN: models/cnn_model.keras")
print("MobileNetV2: models/mobilenetv2_model.keras")
print("Hasil: models/results.json")
