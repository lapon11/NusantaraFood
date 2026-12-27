import os
import random
from PIL import Image, ImageEnhance

TRAIN_DIR = "dataset/train"
TARGET_ADDITIONAL = 9

extensions = (".jpg", ".jpeg", ".png")

# Ambil seluruh gambar training
images = []

for root, dirs, files in os.walk(TRAIN_DIR):
    for file in files:
        if file.lower().endswith(extensions):
            images.append(os.path.join(root, file))

if not images:
    raise ValueError("Gambar training tidak ditemukan!")

# Pilih 9 gambar secara acak
selected = random.choices(images, k=TARGET_ADDITIONAL)

for i, image_path in enumerate(selected, start=1):
    image = Image.open(image_path).convert("RGB")

    # Augmentasi sederhana
    image = image.rotate(random.uniform(-15, 15))
    image = ImageEnhance.Brightness(image).enhance(
        random.uniform(0.85, 1.15)
    )

    folder = os.path.dirname(image_path)
    output_path = os.path.join(
        folder, f"augmented_{i}.jpg"
    )

    image.save(output_path)

print("Berhasil membuat 9 gambar augmentasi.")
