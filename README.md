# Prediksi Berhentinya Berlangganan Pelanggan Netflix

Aplikasi web sederhana (Streamlit) untuk memprediksi apakah pelanggan Netflix berpotensi
**churn** (berhenti berlangganan). Dibuat untuk Tugas Besar Machine Learning (Part 3).

- Algoritma: Random Forest Classifier (hasil tuning dari Part 2)
- Dataset: Netflix Customer Churn (Kaggle), 5.000 data pelanggan
- Framework proyek: CRISP-DM

## Isi repository
| File | Keterangan |
|---|---|
| `app.py` | Kode aplikasi Streamlit (UI + prediksi) |
| `model_churn_netflix.pkl` | Model hasil training di Google Colab |
| `requirements.txt` | Daftar library yang dibutuhkan |

## Cara menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```
Aplikasi akan terbuka di browser (`http://localhost:8501`).

## Penulis
Andara Dwi Hartana, NPM 202343501592, Teknik Informatika
