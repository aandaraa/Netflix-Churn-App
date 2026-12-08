from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model_churn_netflix.pkl"
LOGO_PATH = Path(__file__).parent / "netflix_logo.png"

# Biaya bulanan mengikuti jenis paket (sesuai pola di dataset)
HARGA_PAKET = {"Basic": 8.99, "Standard": 13.99, "Premium": 17.99}

ikon = str(LOGO_PATH) if LOGO_PATH.exists() else "🎬"
st.set_page_config(page_title="Prediksi Churn Netflix", page_icon=ikon, layout="centered")

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 0% 0%, rgba(229, 9, 20, 0.45) 0%, transparent 40%),
            radial-gradient(circle at 100% 100%, rgba(178, 7, 16, 0.40) 0%, transparent 40%),
            #0b0b0b;
        background-attachment: fixed;
    }
    .st-key-kartu_profil, .st-key-kartu_aktivitas {
        background: #221F1F;
        border: 1px solid rgba(229, 9, 20, 0.35);
        border-radius: 12px;
        padding: 1.5rem;
    }
    [data-testid="stSidebar"] {
        background: rgba(20, 20, 20, 0.85);
    }
    .stButton button {
        border-radius: 10px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    kiri, tengah, kanan = st.columns([1, 2, 1])
    with tengah:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=120)
    st.header("**Tentang Aplikasi**")
    st.write(
        "Aplikasi ini memprediksi apakah seorang pelanggan Netflix berpotensi "
        "**berhenti berlangganan (churn)**."
    )
    st.markdown(
        "- Algoritma: Random Forest Classifier\n"
        "- Data: Netflix Customer Churn (Kaggle)\n"
        "- Framework: CRISP-DM\n"
        "- Tugas Besar Machine Learning"
    )
    st.caption("Hasil prediksi bersifat ilustrasi untuk keperluan tugas kuliah.")

# ---------------------------------------------------------------- Header
kol_logo, kol_judul = st.columns([1, 8], vertical_alignment="center")
with kol_logo:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=60)
with kol_judul:
    st.title("Prediksi Berhentinya Berlangganan Pelanggan Netflix")
st.write("Isi data pelanggan di bawah ini, lalu klik **Prediksi**.")

# Model harus ada di folder yang sama dengan app.py
if not MODEL_PATH.exists():
    st.error(
        "File model `model_churn_netflix.pkl` tidak ditemukan. "
        "Letakkan file model dari Google Colab di folder yang sama dengan `app.py`."
    )
    st.stop()

model = muat_model()

# ---------------------------------------------------------------- Input: Profil Pelanggan
with st.container(key="kartu_profil"):
    st.subheader("**Profil Pelanggan**")
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Usia", min_value=18, max_value=70, value=40, step=1)
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        region = st.selectbox(
            "Wilayah",
            ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"],
            index=1,
        )
    with c2:
        subscription_type = st.selectbox("Jenis Paket", ["Basic", "Standard", "Premium"], index=1)
        payment_method = st.selectbox(
            "Metode Pembayaran",
            ["Credit Card", "Crypto", "Debit Card", "Gift Card", "PayPal"],
        )
        number_of_profiles = st.number_input("Jumlah Profil", min_value=1, max_value=5, value=3, step=1)

# ---------------------------------------------------------------- Input: Aktivitas Penggunaan
with st.container(key="kartu_aktivitas"):
    st.subheader("**Aktivitas Penggunaan**")
    c3, c4 = st.columns(2)
    with c3:
        watch_hours = st.number_input(
            "Total Jam Menonton", min_value=0.0, max_value=120.0, value=8.0, step=0.5
        )
        last_login_days = st.number_input(
            "Hari Sejak Login Terakhir", min_value=0, max_value=60, value=15, step=1
        )
        avg_watch_time_per_day = st.number_input(
            "Rata-rata Waktu Menonton Per-Hari (Jam)",
            min_value=0.0, max_value=100.0, value=0.3, step=0.05,
        )
    with c4:
        device = st.selectbox("Perangkat Utama", ["Desktop", "Laptop", "Mobile", "TV", "Tablet"], index=2)
        favorite_genre = st.selectbox(
            "Genre Favorit",
            ["Action", "Comedy", "Documentary", "Drama", "Horror", "Romance", "Sci-Fi"],
        )
        monthly_fee = HARGA_PAKET[subscription_type]
        st.info(f"Biaya Bulanan Paket {subscription_type}: **${monthly_fee:.2f}**")

# Tombol berada di bawah kedua kartu
submitted = st.button("Prediksi", type="primary", use_container_width=True)

# ---------------------------------------------------------------- Prediksi
if submitted:
    data = pd.DataFrame(
        [{
            "age": age,
            "gender": gender,
            "subscription_type": subscription_type,
            "watch_hours": watch_hours,
            "last_login_days": last_login_days,
            "region": region,
            "device": device,
            "monthly_fee": monthly_fee,
            "payment_method": payment_method,
            "number_of_profiles": number_of_profiles,
            "avg_watch_time_per_day": avg_watch_time_per_day,
            "favorite_genre": favorite_genre,
        }]
    )

    hasil = int(model.predict(data)[0])
    idx_churn = list(model.classes_).index(1)
    prob_churn = float(model.predict_proba(data)[0][idx_churn])

    st.divider()
    st.subheader("Hasil prediksi")

    if hasil == 1:
        st.error("⚠️ Pelanggan **Berpotensi Churn** (Berhenti Berlangganan).")
        st.write(
            "Saran: pelanggan ini layak diprioritaskan tim retensi, misalnya dengan "
            "promo atau rekomendasi konten yang sesuai."
        )
    else:
        st.success("✅ Pelanggan Diprediksi **Tidak Churn** (Tetap Berlangganan).")
        st.write("Saran: pelanggan ini relatif aman, tetap jaga kepuasan penggunaannya.")

    st.metric("Probabilitas churn", f"{prob_churn * 100:.1f}%")
    st.progress(prob_churn)

    with st.expander("Lihat Data Yang Dimasukkan"):
        st.dataframe(data, use_container_width=True, hide_index=True)
