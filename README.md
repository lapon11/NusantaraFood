# 🍛 NusantaraFood – Klasifikasi Citra Makanan Tradisional Indonesia Menggunakan Deep Learning

## 1. Deskripsi Proyek

NusantaraFood merupakan aplikasi Artificial Intelligence berbasis web yang dikembangkan untuk mengidentifikasi dan mengklasifikasikan berbagai jenis makanan tradisional Indonesia menggunakan teknologi Deep Learning.

Pengembangan proyek ini dilatarbelakangi oleh keberagaman kuliner tradisional Indonesia yang memiliki bentuk, warna, tekstur, dan karakteristik visual yang berbeda-beda. Melalui teknologi pengolahan citra digital, sistem ini diharapkan dapat membantu pengguna mengenali berbagai jenis makanan tradisional Indonesia berdasarkan gambar yang diunggah.

Proyek ini menggunakan dua model Deep Learning, yaitu Custom Convolutional Neural Network (CNN) dan MobileNetV2. Kedua model diterapkan untuk melakukan klasifikasi citra makanan dan dibandingkan berdasarkan hasil evaluasi performanya.

Custom CNN digunakan untuk membangun arsitektur jaringan saraf konvolusional secara mandiri, sedangkan MobileNetV2 menggunakan pendekatan Transfer Learning dengan memanfaatkan arsitektur pretrained untuk ekstraksi fitur gambar.

Aplikasi dikembangkan menggunakan Python, TensorFlow, dan Streamlit sehingga pengguna dapat mengunggah gambar makanan tradisional Indonesia dan memperoleh hasil prediksi secara langsung.

### Tujuan Proyek

- Mengembangkan sistem klasifikasi citra makanan tradisional Indonesia.
- Menerapkan algoritma Deep Learning untuk pengenalan gambar.
- Mengimplementasikan model Custom CNN dan MobileNetV2.
- Membandingkan performa kedua model berdasarkan hasil evaluasi.
- Mengevaluasi model menggunakan Accuracy, Precision, Recall, dan F1-Score.
- Mengembangkan aplikasi klasifikasi berbasis web menggunakan Streamlit.
- Mempermudah pengguna dalam mengenali berbagai jenis makanan tradisional Indonesia.

## 2. Teknologi yang Digunakan

Teknologi dan library yang digunakan dalam pengembangan proyek ini meliputi:

- Python
- TensorFlow dan Keras
- Custom Convolutional Neural Network (CNN)
- MobileNetV2
- Transfer Learning
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Pillow

## 3. Struktur Proyek

Struktur direktori proyek NusantaraFood adalah sebagai berikut:

```text
NusantaraFood/
│
├── dataset/
│   ├── test/
│   ├── train/
│   └── validation/
│
├── models/
│   ├── class_names.json
│   ├── cnn_accuracy.png
│   ├── cnn_best.keras
│   ├── cnn_model.keras
│   ├── mobilenet_stage1_best.keras
│   ├── mobilenet_stage1_best.keras
│   ├── mobilenetv2_accuracy.png
│   ├── mobilenetv2_model.keras
│   └── results.json
│
├── evaluation_results/
│   ├── confusion_matrix_custom_cnn.png
│   ├── confusion_matrix_mobilenetv2.png
│   └── evaluation_results.json
│
├── .gitignore
├── app.py
├── augmentation.py
├── check_dataset.py
├── evaluation.py
├── README.md
├── requirements.txt
└── train.py
```

Keterangan:
- `dataset/` : Menyimpan dataset gambar makanan tradisional.
- `train/` : Dataset untuk proses pelatihan model.
- `validation/` : Dataset untuk validasi selama pelatihan.
- `test/` : Dataset untuk pengujian model.
- `models/` : Menyimpan model hasil pelatihan dan file pendukung.
- `cnn_model.keras` : Model Custom CNN.
- `mobilenetv2_model.keras` : Model MobileNetV2.
- `class_names.json` : Menyimpan daftar nama kelas makanan.
- `results.json` : Menyimpan hasil pelatihan model.
- `evaluation_results/` : Menyimpan hasil evaluasi model.
- `app.py` : Program aplikasi web menggunakan Streamlit.
- `train.py` : Program pelatihan model Deep Learning.
- `evaluation.py` : Program evaluasi dan perbandingan model.
- `requirements.txt` : Daftar library yang dibutuhkan.

## 4. Dataset

Dataset yang digunakan dalam proyek ini merupakan kumpulan citra makanan tradisional Indonesia yang dikelompokkan berdasarkan kategori atau jenis makanan.

Dataset terdiri dari 10 kelas makanan berdasarkan hasil pembacaan dataset pada proses pelatihan model.

Dataset dibagi menjadi tiga bagian utama:

**Training Dataset**

Digunakan untuk melatih model agar dapat mempelajari karakteristik dan pola visual dari setiap jenis makanan.

**Validation Dataset**

Digunakan untuk memantau performa model selama proses pelatihan serta membantu mengontrol proses pembelajaran.

**Testing Dataset**

Digunakan untuk menguji kemampuan model dalam mengklasifikasikan gambar baru yang tidak digunakan selama proses pelatihan.

Dataset disusun menggunakan struktur folder berdasarkan nama kelas agar dapat diproses menggunakan ImageDataGenerator dari TensorFlow Keras.

### Data Augmentation

Pada proses pelatihan, diterapkan teknik augmentasi data untuk memperkaya variasi gambar sehingga model dapat mempelajari karakteristik visual yang lebih beragam.

Teknik augmentasi yang digunakan meliputi:

- Rotation Range: 20 derajat.
- Zoom Range: 0.2.
- Horizontal Flip.
- Rescaling: 1./255.

Augmentasi dilakukan untuk membantu mengurangi risiko overfitting dan meningkatkan kemampuan generalisasi model.

**Sumber Dataset:** [Isi tautan dataset Kaggle yang digunakan]

## 5. Deskripsi Model Deep Learning

### 5.1 Custom Convolutional Neural Network (CNN)

Custom CNN merupakan model Deep Learning yang dibangun menggunakan arsitektur Convolutional Neural Network secara mandiri.

Model ini dirancang untuk mempelajari fitur visual makanan tradisional Indonesia melalui beberapa lapisan jaringan saraf.

Arsitektur model terdiri dari:

- Convolutional Layer
- Activation Function
- Max Pooling Layer
- Flatten Layer
- Dense Layer
- Dropout Layer
- Softmax Output Layer

Convolutional Layer digunakan untuk mengekstraksi fitur gambar seperti bentuk, warna, dan tekstur makanan.

Max Pooling digunakan untuk mengurangi dimensi fitur, sedangkan Dense Layer berfungsi melakukan klasifikasi berdasarkan fitur yang telah dipelajari.

Dropout diterapkan untuk membantu mengurangi overfitting selama proses pelatihan.

### 5.2 MobileNetV2

MobileNetV2 merupakan arsitektur Deep Learning yang dikembangkan untuk menghasilkan model klasifikasi gambar yang efisien dan memiliki jumlah parameter relatif ringan.

Pada proyek ini, MobileNetV2 diterapkan menggunakan pendekatan Transfer Learning dengan memanfaatkan bobot pretrained dari ImageNet.

Arsitektur ini digunakan sebagai dasar ekstraksi fitur gambar, kemudian bagian klasifikasi disesuaikan dengan jumlah kelas makanan yang digunakan dalam dataset.

MobileNetV2 digunakan sebagai model pembanding terhadap Custom CNN untuk mengetahui perbedaan performa kedua pendekatan dalam mengklasifikasikan citra makanan tradisional Indonesia.

## 6. Langkah-Langkah Instalasi

### 6.1 Clone Repository

Unduh repository proyek dari GitHub menggunakan perintah:

```bash
git clone https://github.com/lapon11/NusantaraFood.git
```

### 6.2 Masuk ke Folder Proyek

```bash
cd NusantaraFood
```

### 6.3 Membuat Virtual Environment

```bash
python -m venv .venv
```

### 6.4 Mengaktifkan Virtual Environment

Untuk Windows:

```bash
.venv\Scripts\activate
```

### 6.5 Menginstal Dependensi

Instal seluruh library yang dibutuhkan menggunakan perintah:

```bash
pip install -r requirements.txt
```

### 6.6 Menjalankan Aplikasi Web

Jalankan aplikasi menggunakan perintah:

```bash
streamlit run app.py
```

Setelah berhasil dijalankan, aplikasi dapat diakses melalui browser menggunakan alamat lokal yang ditampilkan oleh Streamlit.

### 6.7 Melakukan Training Model

Jika ingin melakukan pelatihan ulang model, pastikan dataset telah tersedia sesuai struktur folder yang dibutuhkan.

Kemudian jalankan:

```bash
python train.py
```

### 6.8 Melakukan Evaluasi Model

Untuk menjalankan proses evaluasi terhadap model yang telah dilatih, gunakan perintah:

```bash
python evaluation.py
```

Hasil evaluasi akan digunakan untuk menganalisis dan membandingkan performa model Custom CNN dan MobileNetV2.

## 7. Hasil dan Analisis

Evaluasi dilakukan untuk mengetahui kemampuan model dalam mengklasifikasikan gambar makanan tradisional Indonesia.

Pengujian dilakukan dengan membandingkan performa Custom CNN dan MobileNetV2 berdasarkan beberapa metrik evaluasi.

Metrik yang digunakan meliputi:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

### 7.1 Tabel Perbandingan Model

Berikut merupakan format tabel perbandingan hasil evaluasi kedua model.

| Metrik Evaluasi | Custom CNN | MobileNetV2 |
|---|---|---|
| Loss | [1.0330] | [0.3419] |
| Accuracy | [0.6506] | [0.9036] |
| Evaluate Accuracy| [0.6506] | [0.9036] |
| Precision | [0.6601] | [0.9047] |
| Recall | [0.6506] | [0.9036] |
| F1-Score | [0.6497] | [0.9037] |


### 7.2 Grafik Perbandingan Model

Hasil evaluasi kedua model dapat ditampilkan dalam bentuk grafik untuk mempermudah analisis perbandingan performa.

Tambahkan grafik hasil evaluasi apabila tersedia:

```markdown
![Perbandingan Model](evaluation_results/perbandingan_model.png)
```

### 7.3 Confusion Matrix

Confusion Matrix digunakan untuk mengetahui jumlah prediksi yang benar maupun kesalahan klasifikasi pada setiap kategori makanan.

Visualisasi Confusion Matrix membantu mengidentifikasi kelas makanan yang memiliki tingkat kesalahan prediksi lebih tinggi.

**Custom CNN:**

```markdown
![Confusion Matrix CNN](evaluation_results/confusion_CNN.png)
```

**MobileNetV2:**

```markdown
![Confusion Matrix MobileNetV2](evaluation_results/confusion_MobileNetV2.png)
```

### 7.4 Analisis Hasil

Berdasarkan hasil pengujian, kedua model dianalisis untuk mengetahui kemampuan masing-masing dalam mengklasifikasikan citra makanan tradisional Indonesia.

Analisis dilakukan dengan memperhatikan nilai Accuracy, Precision, Recall, F1-Score, serta hasil Confusion Matrix.

Perbandingan tersebut digunakan untuk mengetahui model yang memiliki performa terbaik berdasarkan hasil pengujian aktual pada data testing.

## 8. Fitur Aplikasi Web

Aplikasi NusantaraFood memiliki beberapa fitur utama yang dirancang untuk mempermudah pengguna dalam melakukan klasifikasi citra makanan tradisional Indonesia.

### 8.1 Beranda

Halaman Beranda merupakan halaman utama aplikasi yang menampilkan informasi umum mengenai NusantaraFood.

Halaman ini memberikan gambaran mengenai tujuan dan fungsi aplikasi dalam mengenali makanan tradisional Indonesia menggunakan teknologi Deep Learning.

### 8.2 Prediksi Makanan

Halaman Prediksi Makanan merupakan fitur utama aplikasi.

Fitur yang tersedia meliputi:

- Mengunggah gambar makanan melalui perangkat pengguna.
- Memilih model Custom CNN atau MobileNetV2.
- Melakukan prediksi gambar secara otomatis.
- Menampilkan nama makanan hasil klasifikasi.
- Menampilkan tingkat keyakinan atau confidence dalam bentuk persentase.
- Menampilkan informasi hasil prediksi model.

### 8.3 Evaluasi Model

Halaman Evaluasi Model digunakan untuk menampilkan hasil evaluasi dan perbandingan performa model.

Informasi yang ditampilkan meliputi:

- Perbandingan performa Custom CNN dan MobileNetV2.
- Nilai Accuracy.
- Nilai Precision.
- Nilai Recall.
- Nilai F1-Score.
- Visualisasi hasil evaluasi.
- Confusion Matrix.

### 8.4 Tentang Proyek

Halaman Tentang Proyek berisi informasi mengenai pengembangan aplikasi NusantaraFood.

Informasi yang disajikan meliputi:

- Latar belakang proyek.
- Tujuan pengembangan.
- Teknologi yang digunakan.
- Penjelasan model Deep Learning.
- Informasi mengenai klasifikasi makanan tradisional Indonesia.

## 9. Demo Aplikasi

Aplikasi NusantaraFood dikembangkan menggunakan Streamlit dan direncanakan dapat diakses secara online melalui Streamlit Community Cloud.

**Link Demo:** https://nusantarafood-uulmwhfdhnyktepvwvuvdj.streamlit.app/

## 10. Repository GitHub

Source code dan file pendukung proyek dapat diakses melalui repository GitHub berikut:

**GitHub Repository:**

https://github.com/lapon11/NusantaraFood

Repository ini berisi program pelatihan model, evaluasi, aplikasi web, konfigurasi dependensi, dan dokumentasi proyek.

## 11. Penutup

NusantaraFood merupakan penerapan teknologi Artificial Intelligence dan Deep Learning dalam bidang pengenalan citra makanan tradisional Indonesia.

Melalui implementasi dan perbandingan model Custom Convolutional Neural Network (CNN) dan MobileNetV2, proyek ini bertujuan untuk mengetahui pendekatan yang memberikan performa terbaik dalam mengklasifikasikan berbagai jenis makanan tradisional Indonesia.

Pengembangan aplikasi berbasis web menggunakan Streamlit diharapkan dapat mempermudah pengguna dalam mengenali berbagai jenis makanan tradisional Indonesia melalui teknologi klasifikasi citra.

Dengan adanya proyek ini, teknologi Deep Learning diharapkan dapat memberikan kontribusi dalam pengenalan dan pelestarian keberagaman kuliner tradisional Indonesia.