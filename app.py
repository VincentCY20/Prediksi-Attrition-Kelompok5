"""Aplikasi prediksi risiko karyawan keluar - Kelompok 5 Nagoya.

Alur: input pengguna -> pemeriksaan -> pipeline model tersimpan -> hasil.
Jalankan lokal:  python -m streamlit run app.py --server.address=127.0.0.1
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FILE_MODEL = Path(__file__).resolve().parent / "model_final.joblib"

st.set_page_config(page_title="Prediksi Risiko Karyawan Keluar", page_icon="🏢", layout="wide")


@st.cache_resource
def muat_model():
    return joblib.load(FILE_MODEL)


if not FILE_MODEL.exists():
    st.error("Model belum tersedia. Pastikan model_final.joblib berada satu folder dengan app.py.")
    st.stop()
try:
    paket = muat_model()
except Exception as e:
    st.error("Model gagal dimuat. Cocokkan versi pustaka dengan requirements.txt.")
    st.exception(e)
    st.stop()

model = paket["model"]
RENTANG = paket["rentang_latih"]

# Pilihan bertingkat yang di dataset disimpan sebagai angka
TINGKAT = {1: "1 - Low", 2: "2 - Medium", 3: "3 - High", 4: "4 - Very High"}
PILIHAN_ANGKA = {
    "JobInvolvement": TINGKAT,
    "RelationshipSatisfaction": TINGKAT,
    "PerformanceRating": {3: "3 - Excellent", 4: "4 - Outstanding"},
    "JobLevel": {i: f"Level {i}" for i in range(1, 6)},
    "StockOptionLevel": {i: f"Level {i}" for i in range(4)},
}
# Teks yang lebih mudah dibaca; nilai yang dikirim ke model tetap nilai asli dataset
TAMPILAN = {
    "Yes": "Ya", "No": "Tidak", "Male": "Laki-laki", "Female": "Perempuan",
    "Single": "Belum menikah", "Married": "Menikah", "Divorced": "Bercerai",
    "Non-Travel": "Tidak pernah", "Travel_Rarely": "Jarang", "Travel_Frequently": "Sering",
}

# Bagian form -> daftar (nama fitur, label yang dilihat pengguna)
BAGIAN = {
    "Data pribadi": [
        ("Age", "Usia (tahun)"),
        ("Gender", "Jenis kelamin"),
        ("MaritalStatus", "Status pernikahan"),
        ("DistanceFromHome", "Jarak rumah ke kantor (mil)"),
        ("Education", "Tingkat pendidikan"),
        ("EducationField", "Bidang pendidikan"),
    ],
    "Pekerjaan": [
        ("Department", "Departemen"),
        ("JobRole", "Jabatan"),
        ("JobLevel", "Level jabatan"),
        ("OverTime", "Sering lembur?"),
        ("BusinessTravel", "Perjalanan dinas"),
        ("TrainingTimesLastYear", "Pelatihan tahun lalu (kali)"),
    ],
    "Kompensasi (skala dataset, bukan Rupiah)": [
        ("MonthlyIncome", "Pendapatan bulanan"),
        ("DailyRate", "Tarif harian (DailyRate)"),
        ("HourlyRate", "Tarif per jam (HourlyRate)"),
        ("MonthlyRate", "Tarif bulanan (MonthlyRate)"),
        ("PercentSalaryHike", "Kenaikan gaji terakhir (%)"),
        ("StockOptionLevel", "Level opsi saham"),
    ],
    "Masa kerja": [
        ("TotalWorkingYears", "Total pengalaman kerja (tahun)"),
        ("NumCompaniesWorked", "Jumlah perusahaan sebelumnya"),
        ("YearsAtCompany", "Lama di perusahaan ini (tahun)"),
        ("YearsInCurrentRole", "Lama di posisi sekarang (tahun)"),
        ("YearsSinceLastPromotion", "Sejak promosi terakhir (tahun)"),
        ("YearsWithCurrManager", "Lama dengan manajer sekarang (tahun)"),
    ],
    "Kepuasan dan kinerja": [
        ("JobSatisfaction", "Kepuasan kerja"),
        ("EnvironmentSatisfaction", "Kepuasan lingkungan kerja"),
        ("RelationshipSatisfaction", "Kepuasan hubungan kerja"),
        ("WorkLifeBalance", "Keseimbangan kerja-hidup"),
        ("JobInvolvement", "Keterlibatan kerja"),
        ("PerformanceRating", "Penilaian kinerja"),
    ],
}
LABEL = {fitur: label for daftar in BAGIAN.values() for fitur, label in daftar}


def isi_form(nilai):
    """Mengisi form dengan contoh, atau mengosongkannya bila nilai None."""
    for fitur in paket["fitur"]:
        st.session_state[fitur] = None if nilai is None else nilai[fitur]


def buat_input(fitur, label):
    if fitur in paket["kategori"]:
        return st.selectbox(label, paket["kategori"][fitur], index=None, key=fitur,
                            placeholder="Pilih", format_func=lambda v: TAMPILAN.get(v, v))
    if fitur in PILIHAN_ANGKA:
        peta = PILIHAN_ANGKA[fitur]
        return st.selectbox(label, list(peta), index=None, key=fitur,
                            placeholder="Pilih", format_func=lambda v: peta[v])
    bawah, atas = RENTANG[fitur]
    return st.number_input(label, value=None, step=1, key=fitur, placeholder=f"{bawah} - {atas}",
                           help=f"Rentang pada data latih: {bawah} sampai {atas}")


def periksa(d):
    """Mengembalikan (daftar kesalahan, daftar peringatan)."""
    kosong = [label for f, label in LABEL.items() if d[f] is None]
    if kosong:
        lainnya = f", dan {len(kosong) - 5} lainnya" if len(kosong) > 5 else ""
        return [f"Masih ada {len(kosong)} isian kosong: {', '.join(kosong[:5])}{lainnya}."], []

    salah, ingat = [], []
    if not 18 <= d["Age"] <= 70:
        salah.append("Usia harus antara 18 dan 70 tahun.")
    for f, (bawah, atas) in RENTANG.items():
        if f == "Age" and not 18 <= d[f] <= 70:
            continue
        if d[f] < 0:
            salah.append(f"{LABEL[f]} tidak boleh negatif.")
        elif f == "MonthlyIncome" and d[f] == 0:
            salah.append(f"{LABEL[f]} harus lebih dari 0.")
        elif d[f] > 2 * atas:
            salah.append(f"{LABEL[f]} terlalu jauh dari data latih (maksimum {atas}). Periksa satuannya.")
        elif not bawah <= d[f] <= atas:
            ingat.append(f"{LABEL[f]} = {d[f]} berada di luar data latih ({bawah} - {atas}).")

    if d["TotalWorkingYears"] > d["Age"] - 18 and d["Age"] >= 18:
        salah.append("Total pengalaman kerja melebihi usia dikurangi 18 tahun.")
    if d["YearsAtCompany"] > d["TotalWorkingYears"]:
        salah.append("Lama di perusahaan ini melebihi total pengalaman kerja.")
    for f in ("YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"):
        if d[f] > d["YearsAtCompany"]:
            salah.append(f"{LABEL[f]} melebihi lama di perusahaan ini.")
    if d["Department"] not in paket["jabatan_departemen"][d["JobRole"]]:
        ingat.append(f"Jabatan {d['JobRole']} di departemen {d['Department']} tidak ada di data latih.")
    return salah, ingat


st.title("Prediksi Risiko Karyawan Keluar dari Perusahaan")
st.write(
    "Aplikasi ini membantu HR menentukan karyawan yang perlu didekati lebih dulu, "
    "berdasarkan karakteristik pekerjaannya. Isi 30 data karyawan, lalu tekan **Prediksi**."
)

k1, k2, k3, _ = st.columns([1, 1, 1, 3])
for kolom, (nama, isi) in zip((k1, k2), paket["contoh"].items()):
    kolom.button(f"Isi {nama}", on_click=isi_form, args=(isi,), width="stretch")
k3.button("Kosongkan", on_click=isi_form, args=(None,), width="stretch")

data = {}
with st.form("form_karyawan"):
    for judul, daftar in BAGIAN.items():
        st.subheader(judul)
        kolom = st.columns(3)
        for i, (fitur, label) in enumerate(daftar):
            with kolom[i % 3]:
                data[fitur] = buat_input(fitur, label)
    tombol = st.form_submit_button("Prediksi", type="primary")

if tombol:
    salah, ingat = periksa(data)
    if salah:
        st.error("Prediksi belum dijalankan. Perbaiki isian berikut:\n\n" + "\n".join(f"- {s}" for s in salah))
    else:
        # Nama dan urutan kolom harus sama dengan saat training
        data_baru = pd.DataFrame([data])[paket["fitur"]]
        hasil = paket["label"][int(model.predict(data_baru)[0])]
        skor = model.predict_proba(data_baru)[0, 1] * 100

        if ingat:
            st.warning("Hasil kurang dapat diandalkan karena:\n\n" + "\n".join(f"- {s}" for s in ingat))
        if hasil == "Yes":
            st.error(f"**Hasil prediksi: berisiko keluar (Yes)**. Skor risiko {skor:.1f} dari 100.")
        else:
            st.success(f"**Hasil prediksi: cenderung bertahan (No)**. Skor risiko {skor:.1f} dari 100.")
        st.progress(min(int(skor), 100))
        st.caption("Batas keputusan 50. Skor ini alat pengurut risiko, bukan peluang pasti karyawan akan keluar.")

with st.expander("Tentang model dan batas penggunaan"):
    m = paket["metrik"]
    st.markdown(
        f"""
- **Model:** Logistic Regression yang sudah dioptimasi, dilatih dengan dataset IBM Employee Attrition (1.470 baris).
- **Kinerja pada data uji (kelas Yes):** F1 {m['f1_uji']:.3f}, recall {m['recall_uji']:.3f}, precision {m['precision_uji']:.3f}.
  Artinya sekitar 4 dari 10 karyawan yang keluar masih terlewat, dan sekitar separuh peringatan adalah salah alarm.
- **Dataset fiktif untuk latihan.** Hasil tidak mewakili perusahaan nyata, termasuk di Indonesia.
- Hasil **bukan tanggal atau kepastian** pengunduran diri, dan bukan dasar untuk promosi, sanksi, atau pemecatan.
- Model memakai usia, jenis kelamin, dan status pernikahan, sehingga hasilnya bisa bias.
- Data yang diisi hanya dipakai untuk menghitung prediksi; kode aplikasi ini tidak menyimpannya.
"""
    )
st.caption("Kelompok 5 Nagoya - Final Project Machine Learning")
