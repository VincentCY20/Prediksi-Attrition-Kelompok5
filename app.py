"""Aplikasi prediksi risiko karyawan keluar - Kelompok 5 Nagoya.

Alur: halaman panduan -> input pengguna -> pemeriksaan -> pipeline model tersimpan -> hasil.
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


CSS = """
<style>
.pembuka {background:#17324D; color:#F3F7FA; border-radius:6px; padding:2.6rem 2.4rem;
          display:grid; grid-template-columns:1.25fr 1fr; gap:2.6rem; align-items:center;}
.pembuka .judul {font-size:clamp(1.9rem,3.6vw,2.9rem); font-weight:700; line-height:1.12; margin:0 0 1rem; text-wrap:balance;}
.pembuka p {font-size:1.08rem; line-height:1.55; margin:0; color:#D5E2EC; max-width:34rem;}
.orang {display:grid; grid-template-columns:repeat(20,1fr); gap:5px 3px;}
.orang svg {width:100%; height:auto; fill:#6F9BBE;}
.orang svg.keluar {fill:#FFB454;}
.pembuka .ket {font-size:.95rem; margin-top:.9rem;}
.pembuka .ket b {color:#FFB454;}
.banding {margin:0 0 1.15rem;}
.banding .nama {font-weight:600; margin-bottom:.3rem;}
.baris {display:grid; grid-template-columns:8.5rem 1fr 3.4rem; gap:.6rem; align-items:center; font-size:.95rem; line-height:1.6;}
.baris .jalur {display:block; height:12px;}
.baris .isi {display:block; height:12px; border-radius:0 4px 4px 0; background:#4A86B8;}
.baris .isi.tinggi {background:#D9822B;}
.baris .angka {font-variant-numeric:tabular-nums;}
.hasil {border-left:6px solid var(--w); background:color-mix(in srgb, var(--w) 13%, transparent); padding:1.3rem 1.5rem 1.5rem; border-radius:0 6px 6px 0;}
.hasil .putusan {font-size:1.45rem; font-weight:700; line-height:1.3;}
.hasil .skor {margin:.25rem 0 1.9rem;}
.skala {position:relative; height:12px; border-radius:4px; background:rgba(128,128,128,.28);}
.skala .isi {height:12px; border-radius:4px; background:var(--w);}
.skala .batas {position:absolute; left:50%; top:-6px; height:24px; width:2px; background:currentColor;}
.skala .teks {position:absolute; left:50%; top:-1.75rem; transform:translateX(-50%); font-size:.85rem; white-space:nowrap;}
.hasil .saran {margin-top:1rem;}
.hasil {margin-bottom:.8rem;}
[data-testid="stBaseButton-primary"]:not(:disabled), [data-testid="stBaseButton-primaryFormSubmit"] {background:#2B6A9E; border-color:#2B6A9E; color:#fff;}
[data-testid="stBaseButton-primary"]:not(:disabled):hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {background:#17324D; border-color:#4A86B8; color:#fff;}
@media (max-width:760px) {
  .pembuka {grid-template-columns:1fr; padding:1.7rem 1.3rem; gap:1.6rem;}
  .baris {grid-template-columns:7rem 1fr 3.2rem;}
}
</style>
"""

# Persentase karyawan yang keluar menurut kelompok (data latih, sama dengan notebook bagian 3.2)
TEMUAN = [
    ("Lembur", ("Lembur", 28.5), ("Tidak lembur", 11.1)),
    ("Perjalanan dinas", ("Sering", 25.3), ("Tidak pernah", 7.3)),
    ("Status pernikahan", ("Belum menikah", 25.5), ("Menikah", 12.2)),
    ("Kepuasan kerja", ("Rendah", 22.1), ("Sangat tinggi", 11.2)),
]


def pindah(halaman):
    st.session_state["halaman"] = halaman
    st.session_state["ke_atas"] = True


def gambar_orang():
    """100 orang, 16 di antaranya ditandai keluar (proporsi pada dataset: 16,1%)."""
    svg = '<svg class="{}" viewBox="0 0 10 20"><circle cx="5" cy="3.4" r="3"/><path d="M1 19V11a4 3.6 0 0 1 8 0v8z"/></svg>'
    return "".join(svg.format("keluar" if i >= 84 else "tetap") for i in range(100))


def halaman_panduan():
    st.markdown(
        f"""
<div class="pembuka">
  <div>
    <div class="judul">Siapa yang mungkin akan keluar dari perusahaan?</div>
    <p>Aplikasi ini memperkirakan risiko seorang karyawan keluar berdasarkan karakteristik pekerjaannya,
    supaya HR tahu siapa yang perlu diajak bicara lebih dulu.</p>
  </div>
  <div>
    <div class="orang" role="img" aria-label="16 dari 100 karyawan keluar">{gambar_orang()}</div>
    <p class="ket">Di dataset ini, sekitar <b>16 dari 100 karyawan</b> keluar.</p>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.write("")

    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        st.subheader("Siapa yang lebih sering keluar?")
        st.write("Persentase karyawan yang keluar di tiap kelompok, dari data latih.")
        isi = ""
        for nama, *kelompok in TEMUAN:
            isi += f'<div class="banding"><div class="nama">{nama}</div>'
            for i, (label, nilai) in enumerate(kelompok):
                angka = f"{nilai:.1f}%".replace(".", ",")
                isi += (f'<div class="baris" title="{label}: {angka} keluar"><span>{label}</span>'
                        f'<span class="jalur"><span class="isi{" tinggi" if i == 0 else ""}" '
                        f'style="width:{nilai / 30 * 100:.1f}%"></span></span>'
                        f'<span class="angka">{angka}</span></div>')
            isi += "</div>"
        st.markdown(isi, unsafe_allow_html=True)
        st.caption("Ini pola di data, bukan bukti sebab-akibat. Lembur belum tentu penyebab seseorang keluar.")
    with kanan:
        m = paket["metrik"]
        st.subheader("Yang perlu kamu tahu")
        st.markdown(
            f"""
**Employee attrition** adalah keluarnya karyawan dari perusahaan. Setiap kepergian berarti biaya
rekrutmen, pelatihan, dan adaptasi pengganti.

**Datanya fiktif.** Model belajar dari IBM Employee Attrition, 1.470 karyawan rekaan yang dibuat IBM untuk latihan.

**Modelnya Logistic Regression.** Model ini dipilih setelah dibandingkan dengan Decision Tree dan
Random Forest, lalu dioptimasi.

**Modelnya bisa salah.** Pada data uji, model menangkap sekitar {m['recall_uji'] * 100:.0f}% karyawan yang keluar.
Dari semua yang diberi peringatan, sekitar {m['precision_uji'] * 100:.0f}% benar-benar keluar.

**Skor 0 sampai 100 adalah skor risiko.** Skor di atas 50 dibaca "berisiko keluar". Skor 70 bukan berarti
peluangnya pasti 70%.
"""
        )

    st.divider()
    st.subheader("Peraturan penggunaan")
    st.markdown(
        """
- **Gunakan untuk belajar.** Hasilnya tidak mewakili perusahaan nyata, termasuk di Indonesia.
- **Jangan jadikan dasar hukuman.** Hasil tidak boleh dipakai untuk memecat, memberi sanksi, atau menunda promosi.
- **Jangan masukkan data karyawan asli** tanpa izin orangnya. Pakai data contoh atau data rekaan.
- **Keputusan tetap di tangan manusia.** Gunakan hasilnya sebagai alasan untuk mengajak bicara, bukan sebagai vonis.
- **Waspadai bias.** Model memakai usia, jenis kelamin, dan status pernikahan, sehingga bisa tidak adil bagi kelompok tertentu.
- **Isi sesuai satuan.** Jarak dalam mil, dan nilai uang mengikuti skala dataset, bukan Rupiah.
"""
    )
    setuju = st.checkbox("Saya sudah membaca dan menyetujui peraturan di atas")
    st.button("Masuk ke aplikasi", type="primary", disabled=not setuju, on_click=pindah, args=("prediksi",))
    st.caption("Kelompok 5 Nagoya - Final Project Machine Learning")


st.markdown(CSS, unsafe_allow_html=True)
if st.session_state.pop("ke_atas", False):
    # Halaman baru dibaca dari atas, bukan dari posisi gulir sebelumnya
    st.html(
        "<script>document.querySelector('[data-testid=\"stMain\"]')?.scrollTo(0, 0)</script>",
        unsafe_allow_javascript=True,
    )
if st.session_state.get("halaman", "panduan") == "panduan":
    halaman_panduan()
    st.stop()

st.button("Kembali ke panduan", on_click=pindah, args=("panduan",))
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
            warna, putusan = "#D9822B", "berisiko keluar (Yes)"
            saran = "Ajak karyawan ini bicara lebih dulu untuk memahami kondisinya."
        else:
            warna, putusan = "#4A86B8", "cenderung bertahan (No)"
            saran = "Skor rendah bukan jaminan. Model masih melewatkan sebagian karyawan yang keluar."
        st.markdown(
            f"""
<div class="hasil" style="--w:{warna}">
  <div class="putusan">Hasil prediksi: {putusan}</div>
  <div class="skor">Skor risiko {skor:.1f} dari 100</div>
  <div class="skala"><div class="isi" style="width:{skor:.1f}%"></div><div class="batas"></div><div class="teks">Batas 50</div></div>
  <div class="saran">{saran}</div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.caption("Skor ini alat pengurut risiko, bukan peluang pasti karyawan akan keluar.")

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
