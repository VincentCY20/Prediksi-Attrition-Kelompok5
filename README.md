# Aplikasi Prediksi Risiko Karyawan Keluar dari Perusahaan Berdasarkan Karakteristik Pekerjaan

Final Project (UAS) Machine Learning, Kelompok 5 Nagoya.

**Aplikasi online:** https://attrition-kelompok5-nagoya.streamlit.app

**Repository GitHub:** https://github.com/VincentCY20/Prediksi-Attrition-Kelompok5

![Tampilan aplikasi](screenshot_aplikasi.png)

## Anggota

| Nama | NPM |
|---|---|
| Vincent Colin Yang | 250210002 |
| Alvina Nur Fazrin | 250210017 |
| Imanuel Cristhyan Arung | 250210071 |
| Darren Justien Purwanto | 250210105 |
| Muhammad Aghyal Magribi | 250210051 |

## Deskripsi

Aplikasi ini membantu HR menentukan karyawan yang perlu didekati lebih dulu. Halaman pembuka berisi penjelasan singkat dan peraturan penggunaan. Setelah menyetujuinya, pengguna mengisi 30 data karyawan, lalu aplikasi menampilkan prediksi **Yes** (berisiko keluar) atau **No** (cenderung bertahan) beserta skor risiko 0-100.

Fitur aplikasi:

- **Navigasi zoom:** setiap bagian adalah satu layar. Layar yang ditinggalkan mengecil dan menunggu di tepi; arahkan kursor untuk mengintip, klik untuk kembali.
- **Halaman pembuka interaktif:** maskot Beji menjelaskan data dan model saat diklik.
- **Pemeriksaan input:** isian kosong, tidak masuk akal, atau salah satuan ditolak dengan pesan yang jelas.
- **Alasan di balik skor:** faktor yang paling menaikkan dan menurunkan skor, dibaca dari koefisien Logistic Regression.
- **Simulasi:** pengguna mengubah kondisi kerja dan melihat reaksi model. Hasilnya bukan bukti sebab-akibat.

## Dataset

IBM Employee Attrition, 1.470 baris dan 35 kolom, target `Attrition`. Dataset ini **fiktif** dan dibuat IBM untuk latihan.

- Sumber: https://github.com/IBM/employee-attrition-aif360/blob/master/data/emp_attrition.csv
- Lisensi data: ODbL dan DbCL (menurut README sumber)

## Model

Tiga algoritma dibandingkan dengan validasi silang 5 fold pada data latih. Metrik utamanya F1 kelas Yes.

| Model | F1 validasi | Recall | Precision |
|---|:---:|:---:|:---:|
| Logistic Regression, awal | 0,499 ± 0,018 | 0,742 | 0,377 |
| Decision Tree | 0,379 ± 0,016 | 0,547 | 0,297 |
| Random Forest | 0,461 ± 0,101 | 0,379 | 0,621 |
| **Logistic Regression, dioptimasi (final)** | **0,577 ± 0,039** | 0,626 | 0,538 |

Hasil model final pada data uji (294 baris): F1 **0,549**, recall 0,596, precision 0,509, accuracy 0,844.

## Isi repository

| Berkas | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `.streamlit/config.toml` | Tema warna aplikasi |
| `model_final.joblib` | Pipeline final yang dipakai aplikasi |
| `train_model.py` | Program pembuat model |
| `Nagoya_Kelompok05_UAS.ipynb` | Notebook lengkap: EDA, audit, tiga model, optimasi, evaluasi |
| `emp_attrition.csv` | Dataset |
| `requirements.txt` | Pustaka untuk aplikasi |
| `requirements-notebook.txt` | Pustaka tambahan untuk menjalankan notebook |

## Menjalankan di komputer sendiri

Gunakan Python 3.13. Buka Command Prompt di folder proyek:

```
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address=127.0.0.1
```

Buka http://127.0.0.1:8501 di browser. Tekan `Ctrl+C` untuk berhenti.

Untuk membuat ulang model: `python train_model.py`

Untuk menjalankan notebook:

```
python -m pip install -r requirements-notebook.txt
python -m notebook Nagoya_Kelompok05_UAS.ipynb
```

## Versi pustaka

Python 3.13, streamlit 1.68.0, scikit-learn 1.8.0, pandas 2.2.3, numpy 2.3.5, scipy 1.17.0, joblib 1.5.3.

## Batas penggunaan

- Dataset fiktif, sehingga hasil tidak mewakili perusahaan nyata.
- Sekitar 4 dari 10 karyawan yang keluar masih terlewat, dan sekitar separuh peringatan adalah salah alarm.
- Hasil bukan tanggal atau kepastian pengunduran diri, dan bukan dasar untuk promosi, sanksi, atau pemecatan.
- Model memakai usia, jenis kelamin, dan status pernikahan, sehingga hasilnya bisa bias.
- Nilai uang mengikuti skala dataset, bukan Rupiah.
