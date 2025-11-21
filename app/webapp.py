import streamlit as st

st.set_page_config(page_title="Identifikasi BP-ST",
                   layout="centered",
                   initial_sidebar_state="collapsed")

# --- CUSTOM BUTTON STYLE ---
st.markdown("""
    <style>
    .stButton>button {
        background-color: #54C488 !important;
        color: white !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 0.6rem 1.2rem !important;
        font-weight: 600 !important;
        cursor: pointer !important;
    }
    .stButton>button:hover { background-color: #45A874 !important; }
    </style>
""", unsafe_allow_html=True)

import joblib
from extract_hog import HOGTransformer   # perlu untuk pipeline
import tempfile
from PIL import Image
import numpy as np
import cv2


# --- LOAD MODEL PIPELINE ---
MODEL_PATH = "saved_model/SVM_GD_73_RBF_HOG_best_model.pkl"
model = joblib.load(MODEL_PATH)


# --- HEADER ---
st.title("Identifikasi Wajah Gejala Stroke vs Bell’s Palsy")
st.write("Silahkan unggah foto wajah yang ingin diklasifikasi. (Format: JPG/JPEG/PNG)")

# --- INPUT MODE ---
mode = st.radio("Pilih metode input:", ["📁 Upload", "📷 Kamera"])

uploaded = None
img_path = None


# MODE 1: UPLOAD FILE
if mode == "📁 Upload":
    uploaded = st.file_uploader("Upload JPG/PNG", type=["jpg","jpeg","png"], key="file_upload")
    
    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(uploaded.read())
            img_path = tmp.name

        st.image(img_path, use_container_width=True)


# MODE 2: CAMERA INPUT
elif mode == "📷 Kamera":
    camera_image = st.camera_input("Ambil Foto Wajah", key="camera_input")
    
    if camera_image:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(camera_image.getvalue())
            img_path = tmp.name
        
        st.image(img_path, use_container_width=True)



# CLASSIFICATION PROCESS
if img_path is not None:
    with st.spinner("⏳ Memproses gambar..."):

        # Baca gambar
        img = cv2.imread(img_path)

        if img is None:
            st.error("Gambar tidak valid atau corrupt.")
            st.stop()

        # Resize untuk konsistensi
        img = cv2.resize(img, (96, 96))

        # Pipeline expects list of images
        img_batch = [img]

        try:
            pred = model.predict(img_batch)[0]
            label = "Bell’s Palsy" if pred == "BP" else "Stroke"
            st.success(f"**✅ Hasil Klasifikasi: {label}**")
        
        except Exception as e:
            st.error(f"Error saat prediksi: {e}")



# FOOTER
st.markdown(
    """
    <div style='text-align:center; color:#FF4B4B; font-weight:600; margin-top:25px;'>
    PERINGATAN! <br>
    Hasil belum dapat dijadikan acuan utama dalam diagnosis. <br>
    Silakan konsultasikan lebih lanjut ke tenaga medis profesional.
    <br><br>
    <span style='font-weight:400; font-size:14px; color:#888;'>Universitas Bunda Mulia 2025 @Chelsea Effendi_32220030</span>
    </div>
    """,
    unsafe_allow_html=True
)
