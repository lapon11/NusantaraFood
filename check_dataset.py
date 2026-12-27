import os
from PIL import Image

# =====================================
# 1. PENGATURAN DATASET
# =====================================

DATASET_DIR = "dataset"

SPLITS = ["train", "validation", "test"]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# =====================================
# 2. CEK DATASET
# =====================================

dataset_classes = {}

print("=" * 60)
print("          DATASET CHECK - NUSANTARAFOOD")
print("=" * 60)

for split in SPLITS:

    split_path = os.path.join(DATASET_DIR, split)

    print(f"\nDATASET: {split.upper()}")
    print("-" * 60)

    if not os.path.exists(split_path):
        print(f"[ERROR] Folder {split} tidak ditemukan!")
        continue

    classes = sorted([
        folder for folder in os.listdir(split_path)
        if os.path.isdir(os.path.join(split_path, folder))
    ])

    dataset_classes[split] = set(classes)

    total_images = 0
    total_broken = 0

    for class_name in classes:

        class_path = os.path.join(split_path, class_name)

        images = [
            file for file in os.listdir(class_path)
            if file.lower().endswith(IMAGE_EXTENSIONS)
        ]

        valid_images = 0
        broken_images = []

        for image_file in images:

            image_path = os.path.join(class_path, image_file)

            try:
                with Image.open(image_path) as img:
                    img.verify()

                valid_images += 1

            except Exception:
                broken_images.append(image_file)

        total_images += len(images)
        total_broken += len(broken_images)

        print(
            f"{class_name:<20} "
            f"{len(images):>5} gambar | "
            f"{len(broken_images):>3} rusak"
        )

    print("-" * 60)
    print(f"Jumlah kelas  : {len(classes)}")
    print(f"Jumlah gambar : {total_images}")
    print(f"Gambar rusak  : {total_broken}")

# =====================================
# 3. CEK KONSISTENSI KELAS
# =====================================

print("\n" + "=" * 60)
print("          CEK KONSISTENSI KELAS")
print("=" * 60)

if len(dataset_classes) == 3:

    train_classes = dataset_classes["train"]

    for split in ["validation", "test"]:

        missing = train_classes - dataset_classes[split]
        extra = dataset_classes[split] - train_classes

        print(f"\n{split.upper()}:")

        if not missing and not extra:
            print("[OK] Nama kelas sudah sesuai.")
        else:
            print("[WARNING] Ada perbedaan kelas.")

            if missing:
                print("Kelas yang belum tersedia:", sorted(missing))

            if extra:
                print("Kelas tambahan:", sorted(extra))

else:
    print("[WARNING] Tidak semua folder dataset tersedia.")

print("\n" + "=" * 60)
print("          PEMERIKSAAN SELESAI")
print("=" * 60)
