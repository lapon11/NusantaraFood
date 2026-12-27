import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)

# =====================================
# 1. PENGATURAN
# =====================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

TEST_DIR = "dataset/test"
MODEL_DIR = "models"
RESULT_DIR = "evaluation_results"

os.makedirs(RESULT_DIR, exist_ok=True)

# =====================================
# 2. MEMUAT NAMA KELAS
# =====================================

class_path = os.path.join(MODEL_DIR, "class_names.json")

if not os.path.exists(class_path):
    raise FileNotFoundError(
        "class_names.json tidak ditemukan. Jalankan train.py dahulu."
    )

with open(class_path, "r") as file:
    class_names = json.load(file)

# =====================================
# 3. MEMUAT DATA TEST
# =====================================

test_datagen = ImageDataGenerator(rescale=1./255)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

if test_data.class_indices != {
    name: index for index, name in enumerate(class_names)
}:
    raise ValueError(
        "Nama atau urutan kelas dataset test tidak sesuai dengan training."
    )

y_true = test_data.classes
labels = np.arange(len(class_names))

# =====================================
# 4. DAFTAR MODEL
# =====================================

model_files = {
    "Custom CNN": "cnn_model.keras",
    "MobileNetV2": "mobilenetv2_model.keras"
}

all_results = {}

# =====================================
# 5. EVALUASI MODEL
# =====================================

for model_name, filename in model_files.items():

    print("\n" + "=" * 50)
    print("EVALUASI:", model_name)
    print("=" * 50)

    model_path = os.path.join(MODEL_DIR, filename)

    if not os.path.exists(model_path):
        print("Model tidak ditemukan:", model_path)
        continue

    model = tf.keras.models.load_model(model_path)

    test_data.reset()

    # Menghitung loss dan accuracy
    loss, model_accuracy = model.evaluate(
        test_data,
        verbose=1
    )

    test_data.reset()

    # Prediksi
    predictions = model.predict(
        test_data,
        verbose=1
    )

    y_pred = np.argmax(predictions, axis=1)

    # Menghitung metrik
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")

    plt.savefig(
        os.path.join(
            RESULT_DIR,
            f"confusion_matrix_{safe_name}.png"
        ),
        dpi=300
    )

    plt.close()

    # Menyimpan hasil
    all_results[model_name] = {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "model_evaluate_accuracy": float(model_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "classification_report": report,
        "confusion_matrix": cm.tolist()
    }

    print("\nHasil Evaluasi:")
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")
    print(f"Loss      : {loss:.4f}")

    del model

# =====================================
# 6. PERBANDINGAN MODEL
# =====================================

if not all_results:
    raise RuntimeError("Tidak ada model yang berhasil dievaluasi.")

print("\n" + "=" * 50)
print("PERBANDINGAN HASIL MODEL")
print("=" * 50)

for name, result in all_results.items():
    print(f"\n{name}")
    print(f"Accuracy : {result['accuracy'] * 100:.2f}%")
    print(f"Precision: {result['precision'] * 100:.2f}%")
    print(f"Recall   : {result['recall'] * 100:.2f}%")
    print(f"F1-Score : {result['f1_score'] * 100:.2f}%")

# =====================================
# 7. MENYIMPAN HASIL EVALUASI
# =====================================

result_path = os.path.join(
    RESULT_DIR,
    "evaluation_results.json"
)

with open(result_path, "w") as file:
    json.dump(all_results, file, indent=4)

print("\nEvaluasi selesai!")
print("Hasil tersimpan di folder:", RESULT_DIR)
