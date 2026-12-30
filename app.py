import os
import json
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from PIL import Image

# ==================================================
# 1. KONFIGURASI APLIKASI
# ==================================================

st.set_page_config(
    page_title="NusantaraFood",
    page_icon="🍛",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
EVALUATION_DIR = os.path.join(BASE_DIR, "evaluation_results")

CLASS_FILE = os.path.join(MODEL_DIR, "class_names.json")

CNN_PATH = os.path.join(MODEL_DIR, "cnn_model.keras")
MOBILENET_PATH = os.path.join(
    MODEL_DIR, "mobilenetv2_model.keras"
)

RESULTS_PATH = os.path.join(MODEL_DIR, "results.json")

EVALUATION_PATH = os.path.join(
    EVALUATION_DIR, "evaluation_results.json"
)

IMG_SIZE = (224, 224)


# ==================================================
# 2. STYLE APLIKASI - AESTHETIC NUSANTARA
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    color-scheme: light !important;
    --cream: #F7F4ED;
    --paper: #FFFEFA;
    --ink: #26352B;
    --muted: #758074;
    --forest: #294B3B;
    --forest-dark: #1D382C;
    --olive: #78845A;
    --terracotta: #C87955;
    --line: #E7E2D7;
    --soft-green: #EAF0E7;
}

html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--cream) !important;
    color: var(--ink) !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stMain"] > div {
    padding-top: 2rem;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span,
[data-testid="stText"] {
    color: var(--ink);
    line-height: 1.75;
}

h1, h2, h3, h4, h5, h6,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    color: var(--forest) !important;
    font-family: 'Playfair Display', Georgia, serif !important;
    letter-spacing: -0.3px;
}

h1 { font-size: 2.45rem !important; }
h2 { font-size: 1.8rem !important; }
h3 { font-size: 1.35rem !important; }

/* Header beranda */
.main-title {
    color: var(--forest) !important;
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: clamp(2.8rem, 5vw, 4.3rem) !important;
    font-weight: 800;
    letter-spacing: -2px;
    line-height: 1.15;
    margin: 0 0 0.25rem 0;
}
.subtitle {
    color: var(--terracotta) !important;
    font-size: 1.08rem;
    font-weight: 600;
    letter-spacing: 0.2px;
    margin-top: 0;
}

/* Sidebar bernuansa hijau gelap */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background: var(--forest-dark) !important;
}
[data-testid="stSidebar"] * {
    color: #F7F4ED !important;
}
[data-testid="stSidebar"] h1 {
    color: #F4D9C7 !important;
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 29px !important;
    line-height: 1.2 !important;
    white-space: nowrap !important;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #F4D9C7 !important;
    font-family: 'Playfair Display', Georgia, serif !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255,255,255,0.055);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 11px;
    padding: 0.55rem 0.7rem;
    margin: 0.22rem 0;
    transition: all 0.2s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,0.13);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: #F7F4ED !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #355A46 !important;
    border: 1px solid #6D8A70 !important;
    border-radius: 13px !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #FFFFFF !important;
}

/* Garis dan pembatas */
hr {
    border: none !important;
    border-top: 1px solid var(--line) !important;
    margin: 1.5rem 0 !important;
}

/* Metrik dibuat seperti kartu */
[data-testid="stMetric"] {
    background: var(--paper) !important;
    border: 1px solid var(--line) !important;
    border-radius: 18px !important;
    padding: 1.1rem 1.25rem !important;
    box-shadow: 0 5px 18px rgba(45, 55, 42, 0.045);
}
[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-weight: 600 !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"],
[data-testid="stMetric"] [data-testid="stMetricValue"] * {
    color: var(--forest) !important;
    font-family: 'Playfair Display', Georgia, serif !important;
}

/* Kontainer, expander dan tabel */
[data-testid="stExpander"],
[data-testid="stExpander"] details {
    background: var(--paper) !important;
    border: 1px solid var(--line) !important;
    border-radius: 14px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *,
[data-testid="stExpander"] p {
    color: var(--ink) !important;
}
[data-testid="stDataFrame"],
[data-testid="stDataFrame"] > div {
    background: var(--paper) !important;
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
}

/* Selectbox dan input */
[data-testid="stSelectbox"] label,
[data-testid="stFileUploader"] label,
.stTextInput label,
.stNumberInput label,
.stTextArea label {
    color: var(--forest) !important;
    font-weight: 700 !important;
}
[data-baseweb="select"] > div,
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: var(--paper) !important;
    color: var(--ink) !important;
    border: 1px solid #D8D6C9 !important;
    border-radius: 11px !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] * {
    background: var(--paper) !important;
    color: var(--ink) !important;
}

/* Area upload */
[data-testid="stFileUploader"] section {
    background: var(--paper) !important;
    border: 1.5px dashed #B8BDA8 !important;
    border-radius: 16px !important;
    padding: 1rem !important;
}
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section * {
    color: var(--ink) !important;
}
[data-testid="stFileUploader"] button {
    background: var(--forest) !important;
    border: 1px solid var(--forest) !important;
    border-radius: 9px !important;
}
[data-testid="stFileUploader"] button,
[data-testid="stFileUploader"] button * {
    color: #FFFFFF !important;
}
[data-testid="stFileUploaderFile"] {
    background: var(--soft-green) !important;
    border: 1px solid #CBD8C8 !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploaderFile"] * {
    color: var(--forest-dark) !important;
}

/* Tombol utama */
.stButton button,
.stDownloadButton button {
    background: var(--forest) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--forest) !important;
    border-radius: 11px !important;
    padding: 0.55rem 1.1rem !important;
    font-weight: 700 !important;
    transition: all 0.2s ease;
}
.stButton button:hover,
.stDownloadButton button:hover {
    background: var(--terracotta) !important;
    border-color: var(--terracotta) !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
}
.stButton button *,
.stDownloadButton button * {
    color: #FFFFFF !important;
}

/* Pesan status: warna teks mengikuti jenis pesan agar tetap terbaca */
[data-testid="stAlert"] {
    border-radius: 13px !important;
    border: 1px solid var(--line) !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    color: var(--ink) !important;
}
[data-testid="stAlert"][kind="success"] {
    background: #E8F1E7 !important;
    border-color: #C6D9C2 !important;
}
[data-testid="stAlert"][kind="warning"] {
    background: #FFF2DF !important;
    border-color: #EBD2A8 !important;
}
[data-testid="stAlert"][kind="error"] {
    background: #FBE9E4 !important;
    border-color: #E8C2B6 !important;
}
[data-testid="stAlert"][kind="info"] {
    background: #EAF0F3 !important;
    border-color: #CAD9DF !important;
}

/* PERBAIKAN TEKS HASIL PREDIKSI */
[data-testid="stAlert"]:has(svg) {
    background-color: #294B3B !important;
    border: 1px solid #294B3B !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"]:has(svg) p,
[data-testid="stAlert"]:has(svg) div,
[data-testid="stAlert"]:has(svg) span,
[data-testid="stAlert"]:has(svg) strong {
    color: #FFFFFF !important;
}

/* Progress bar dan caption */
[data-testid="stProgress"] > div > div > div {
    background: var(--terracotta) !important;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: var(--muted) !important;
}
a { color: var(--terracotta) !important; }
pre, code {
    background: #F0EEE7 !important;
    color: var(--forest-dark) !important;
    border-radius: 8px !important;
}
footer { visibility: hidden; }

/* Gambar */
[data-testid="stImage"] img {
    border-radius: 15px;
}

/* Jarak antarbagian agar tampilan lebih lega */
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] {
    gap: 0.35rem;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. FUNGSI MEMBACA FILE JSON
# ==================================================

def load_json(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)
        except Exception:
            return None

    return None


# ==================================================
# 4. MEMUAT NAMA KELAS
# ==================================================

class_data = load_json(CLASS_FILE)

if class_data is None:
    st.error(
        "File models/class_names.json tidak ditemukan. "
        "Jalankan train.py terlebih dahulu."
    )
    st.stop()

# Mendukung format list maupun dictionary
if isinstance(class_data, list):
    class_names = class_data

elif isinstance(class_data, dict):
    if "class_names" in class_data:
        class_names = class_data["class_names"]
    else:
        class_names = [
            name for name, index in sorted(
                class_data.items(),
                key=lambda item: item[1]
            )
        ]
else:
    st.error("Format class_names.json tidak sesuai.")
    st.stop()


# ==================================================
# 5. MEMUAT MODEL
# ==================================================

@st.cache_resource
def load_model(model_path):
    if not os.path.exists(model_path):
        return None

    return tf.keras.models.load_model(model_path)


# ==================================================
# 6. SIDEBAR NAVIGASI
# ==================================================

st.sidebar.title("🍛 NusantaraFood")

st.sidebar.caption(
    "Sistem Klasifikasi Citra Makanan Nusantara"
)

page = st.sidebar.radio(
    "Navigasi",
    [
        "Beranda",
        "Prediksi Makanan",
        "Evaluasi Model",
        "Tentang Proyek"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Proyek Deep Learning menggunakan "
    "Custom CNN dan MobileNetV2."
)


# ==================================================
# 7. HALAMAN BERANDA
# ==================================================

if page == "Beranda":

    st.markdown(
        '<p class="main-title">🍛 NusantaraFood</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">'
        'Sistem Klasifikasi Citra Makanan Nusantara '
        'Berbasis Deep Learning'
        '</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Selamat Datang di NusantaraFood!")

    st.write("""
    NusantaraFood merupakan aplikasi berbasis Deep Learning
    yang dirancang untuk mengenali dan mengklasifikasikan
    gambar makanan khas Indonesia secara otomatis.

    Aplikasi ini menggunakan dua pendekatan model,
    yaitu Custom Convolutional Neural Network (CNN)
    dan MobileNetV2 dengan metode Transfer Learning.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Jumlah Kelas",
            len(class_names)
        )

    with col2:
        st.metric(
            "Model Deep Learning",
            "2"
        )

    with col3:
        st.metric(
            "Ukuran Gambar",
            "224 × 224"
        )

    st.divider()

    st.subheader("Model yang Digunakan")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 1. Custom CNN")

        st.write("""
        Custom CNN merupakan model Convolutional Neural
        Network yang dibangun sendiri menggunakan beberapa
        lapisan konvolusi dan pooling untuk mengekstraksi
        fitur gambar makanan.
        """)

    with col2:
        st.markdown("### 2. MobileNetV2")

        st.write("""
        MobileNetV2 merupakan model Transfer Learning
        yang memanfaatkan bobot pretrained ImageNet
        untuk membantu proses ekstraksi fitur gambar.
        """)

    st.divider()

    st.subheader("Daftar Kelas Makanan")

    cols = st.columns(2)

    for i, name in enumerate(class_names):
        with cols[i % 2]:
            st.write(f"🍽️ {name}")


# ==================================================
# 8. HALAMAN PREDIKSI
# ==================================================

elif page == "Prediksi Makanan":

    st.title("🔍 Prediksi Klasifikasi Makanan")

    st.write(
        "Unggah gambar makanan untuk mengetahui "
        "hasil klasifikasi menggunakan model Deep Learning."
    )

    model_choice = st.selectbox(
        "Pilih Model",
        [
            "Custom CNN",
            "MobileNetV2"
        ]
    )

    uploaded_file = st.file_uploader(
        "Unggah Gambar Makanan",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Gambar yang Diunggah")
            st.image(
                image,
                caption="Gambar makanan",
                use_container_width=True
            )

        model_path = (
            CNN_PATH
            if model_choice == "Custom CNN"
            else MOBILENET_PATH
        )

        model = load_model(model_path)

        if model is None:
            st.error(
                f"Model {model_choice} tidak ditemukan. "
                "Pastikan file model sudah tersedia di folder models."
            )

        else:
            with st.spinner("Sedang melakukan prediksi..."):

                image_resized = image.resize(IMG_SIZE)

                image_array = np.array(
                    image_resized,
                    dtype=np.float32
                )

               # Kedua model dilatih menggunakan input gambar 0-1.
                # MobileNetV2 melakukan normalisasi lanjutan
                # melalui layer Rescaling internal.
                image_array = image_array / 255.0

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                prediction = model.predict(
                    image_array,
                    verbose=0
                )

                probabilities = prediction[0]

                predicted_index = int(
                    np.argmax(probabilities)
                )

                predicted_class = class_names[
                    predicted_index
                ]

                confidence = float(
                    probabilities[predicted_index] * 100
                )

            with col2:
                st.subheader("Hasil Prediksi")

                st.markdown(
                    f"""
                    <div style="
                        background-color: #294B3B;
                        padding: 20px;
                        border-radius: 14px;
                        margin-bottom: 18px;
                    ">
                        <p style="
                            color: #FFFFFF !important;
                            font-size: 17px;
                            font-weight: 700;
                            margin: 0;
                        ">
                            Hasil: {predicted_class}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.metric(
                    "Tingkat Keyakinan Model",
                    f"{confidence:.2f}%"
                )

                if confidence >= 80:
                    message = "Keyakinan prediksi tinggi."
                    bg = "#E3F1E5"
                    color = "#205C35"

                elif confidence >= 50:
                    message = "Keyakinan prediksi sedang."
                    bg = "#FFF0D9"
                    color = "#80551B"

                else:
                    message = (
                        "Keyakinan prediksi rendah. "
                        "Periksa kembali gambar."
                    )
                    bg = "#FBE7E3"
                    color = "#963F32"

                st.markdown(
                    f"""
                    <div style="
                        background-color: {bg};
                        padding: 15px;
                        border-radius: 12px;
                        margin-top: 12px;
                    ">
                        <p style="
                            color: {color} !important;
                            font-weight: 700;
                            margin: 0;
                        ">
                            {message}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.divider()

            st.subheader("Top 3 Prediksi")

            top_indices = np.argsort(
                probabilities
            )[-3:][::-1]

            for index in top_indices:
                score = float(probabilities[index] * 100)

                st.write(
                    f"**{class_names[index]}** — {score:.2f}%"
                )

                st.progress(
                    min(max(score / 100, 0.0), 1.0)
                )

            st.caption(
                "Persentase merupakan skor keluaran model, "
                "bukan jaminan bahwa prediksi selalu benar."
            )


# ==================================================
# 9. HALAMAN EVALUASI MODEL
# ==================================================

elif page == "Evaluasi Model":

    st.title("📊 Evaluasi dan Perbandingan Model")

    st.write("""
    Halaman ini menampilkan hasil evaluasi model
    Custom CNN dan MobileNetV2 berdasarkan data testing.
    """)

    evaluation_data = load_json(EVALUATION_PATH)

    training_data = load_json(RESULTS_PATH)

    if evaluation_data is None:
        st.warning(
            "Data evaluasi belum ditemukan. "
            "Jalankan evaluation.py terlebih dahulu."
        )

    else:
        st.subheader("Hasil Evaluasi")

        # Menampilkan seluruh data evaluasi yang tersimpan
        # agar sesuai dengan struktur JSON evaluation.py.
        if isinstance(evaluation_data, dict):

            for model_name, metrics in evaluation_data.items():

                st.markdown(f"### {model_name}")

                if isinstance(metrics, dict):

                    # Menampilkan metrik numerik utama
                    metric_values = {}

                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            metric_values[key] = value

                    if metric_values:
                        cols = st.columns(
                            min(len(metric_values), 4)
                        )

                        for i, (key, value) in enumerate(
                            metric_values.items()
                        ):
                            with cols[i % len(cols)]:
                                st.metric(
                                    key.replace("_", " ").title(),
                                    f"{value:.4f}"
                                    if isinstance(value, float)
                                    else value
                                )

                    # Detail laporan klasifikasi dan confusion matrix
                    with st.expander(
                        f"Lihat detail {model_name}"
                    ):
                        st.code(
                            json.dumps(metrics, indent=4, ensure_ascii=False),
                            language=None
                        )

                else:
                    st.write(metrics)

        else:
            st.code(
                json.dumps(evaluation_data, indent=4, ensure_ascii=False),
                language=None
            )

    st.divider()

    st.subheader("Confusion Matrix")

    col1, col2 = st.columns(2)

    confusion_images = [
        (
            "Custom CNN",
            os.path.join(
                EVALUATION_DIR,
                "confusion_matrix_custom_cnn.png"
            )
        ),
        (
            "MobileNetV2",
            os.path.join(
                EVALUATION_DIR,
                "confusion_matrix_mobilenetv2.png"
            )
        )
    ]

    for i, (name, path) in enumerate(confusion_images):

        with (col1 if i == 0 else col2):
            st.markdown(f"### {name}")

            if os.path.exists(path):
                st.image(
                    path,
                    caption=f"Confusion Matrix {name}",
                    use_container_width=True
                )
            else:
                st.info(
                    f"Confusion matrix {name} belum tersedia."
                )

    st.divider()

    st.subheader("Grafik Training")

    if training_data is not None:
        st.code(
            json.dumps(training_data, indent=4, ensure_ascii=False),
            language=None
        )

    else:
        st.info(
            "File results.json belum ditemukan."
        )


# ==================================================
# 10. HALAMAN TENTANG PROYEK
# ==================================================

elif page == "Tentang Proyek":

    st.title("📚 Tentang NusantaraFood")

    st.subheader("Deskripsi Proyek")

    st.write("""
    NusantaraFood merupakan proyek klasifikasi citra
    makanan tradisional Indonesia menggunakan teknologi
    Deep Learning.

    Tujuan proyek ini adalah mengembangkan sistem yang
    dapat mengenali kategori makanan berdasarkan gambar
    yang diberikan oleh pengguna.
    """)

    st.divider()

    st.subheader("Teknologi yang Digunakan")

    technologies = pd.DataFrame({
        "Teknologi": [
            "Python",
            "TensorFlow",
            "Keras",
            "Streamlit",
            "NumPy",
            "Pandas",
            "Matplotlib",
            "Scikit-learn"
        ],
        "Fungsi": [
            "Bahasa pemrograman",
            "Framework Deep Learning",
            "Pembangunan model neural network",
            "Pembuatan aplikasi web",
            "Pengolahan data numerik",
            "Pengolahan data",
            "Visualisasi grafik",
            "Evaluasi performa model"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Metode yang Digunakan")

    st.markdown("""
    **1. Image Classification**

    Mengklasifikasikan gambar makanan ke dalam
    kategori yang telah ditentukan.

    **2. Convolutional Neural Network (CNN)**

    Menggunakan lapisan konvolusi untuk mengekstraksi
    fitur visual pada gambar.

    **3. Transfer Learning**

    Menggunakan MobileNetV2 dengan bobot pretrained
    untuk membantu proses pembelajaran model.

    **4. Model Evaluation**

    Mengukur performa model menggunakan:
    - Accuracy
    - Precision
    - Recall
    - F1-Score
    - Confusion Matrix
    """)

    st.divider()

    st.subheader("Tujuan Pengembangan")

    st.write("""
    - Mengenali berbagai jenis makanan Nusantara.
    - Menerapkan metode Deep Learning.
    - Membandingkan performa Custom CNN dan MobileNetV2.
    - Mengembangkan aplikasi klasifikasi berbasis web.
    """)

    st.divider()

    st.caption(
        "NusantaraFood | Proyek Deep Learning "
        "Klasifikasi Citra Makanan Nusantara"
    )


# ==================================================
# 11. FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption(
    "© NusantaraFood - Deep Learning Project"
)

