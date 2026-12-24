"""Aplikasi prediksi risiko karyawan keluar - Kelompok 5 Nagoya.

Alur: panduan dan persetujuan -> input -> pemeriksaan -> pipeline model tersimpan
      -> hasil -> alasan di balik skor -> simulasi.
Setiap bagian adalah satu "layar". Layar yang ditinggalkan mengecil dan menunggu di tepi.
Jalankan lokal:  python -m streamlit run app.py --server.address=127.0.0.1
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FILE_MODEL = Path(__file__).resolve().parent / "model_final.joblib"

st.set_page_config(page_title="Prediksi Risiko Karyawan Keluar", page_icon="🪪", layout="wide")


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
    "Kompensasi": [
        ("MonthlyIncome", "Pendapatan bulanan"),
        ("DailyRate", "Tarif harian (DailyRate)"),
        ("HourlyRate", "Tarif per jam (HourlyRate)"),
        ("MonthlyRate", "Tarif bulanan (MonthlyRate)"),
        ("PercentSalaryHike", "Kenaikan gaji terakhir (%)"),
        ("StockOptionLevel", "Level opsi saham"),
    ],
    "Masa kerja": [
        ("TotalWorkingYears", "Pengalaman kerja (tahun)"),
        ("NumCompaniesWorked", "Perusahaan sebelumnya"),
        ("YearsAtCompany", "Lama di perusahaan ini (tahun)"),
        ("YearsInCurrentRole", "Lama di posisi sekarang (tahun)"),
        ("YearsSinceLastPromotion", "Sejak promosi terakhir (tahun)"),
        ("YearsWithCurrManager", "Lama dengan manajer (tahun)"),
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
        salah.append("Pengalaman kerja melebihi usia dikurangi 18 tahun.")
    if d["YearsAtCompany"] > d["TotalWorkingYears"]:
        salah.append("Lama di perusahaan ini melebihi pengalaman kerja.")
    for f in ("YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"):
        if d[f] > d["YearsAtCompany"]:
            salah.append(f"{LABEL[f]} melebihi lama di perusahaan ini.")
    if d["Department"] not in paket["jabatan_departemen"][d["JobRole"]]:
        ingat.append(f"Jabatan {d['JobRole']} di departemen {d['Department']} tidak ada di data latih.")
    return salah, ingat



# ----------------------------------------------------------------- tampilan
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bodoni+Moda:opsz,wght@6..96,400..700&family=Hanken+Grotesk:wght@400..700&display=swap');
:root {--dasar:#0F2621; --panel:#17372F; --garis:#335A4E; --gading:#F3EDDF; --redup:#B4C6BC; --emas:#E2C58B; --risiko:#DB6B3A; --aman:#35A79A;}
.stApp, [data-testid="stHeader"] {background:var(--dasar);}
.stApp {color:var(--gading);}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button,
[data-testid="stMarkdownContainer"] :is(div,span,b,dt,dd) {font-family:'Hanken Grotesk',sans-serif;}
.stApp h1, .stApp h2, .stApp h3, .serif {font-family:'Bodoni Moda',Didot,Georgia,serif !important; font-weight:500 !important; letter-spacing:-.01em; color:var(--gading);}
.stApp :is(h1,h2,h3,.serif) * {font-family:inherit !important;}
.stApp h3 {font-size:1.9rem;}
[data-testid="stWidgetLabel"] p, [data-testid="stCheckbox"] p, [data-testid="stCaptionContainer"] p {color:var(--gading);}
[data-testid="stCaptionContainer"] p {color:var(--redup);}
[data-testid="stMainBlockContainer"] {max-width:1180px; padding-top:4.2rem;}

/* Panggung: tiap layar satu kanvas, posisi dan ukurannya diatur skrip GERAK */
.st-key-panggung {opacity:0; animation:cadangan .1s 3s forwards;}
@keyframes cadangan {to {opacity:1;}}
.berlayar .st-key-panggung {opacity:1; animation:none; position:fixed; inset:0; z-index:5; overflow:hidden; background:radial-gradient(75% 75% at 50% 45%, #1B4438, #081713);}
.berlayar .st-key-panggung > [data-testid="stLayoutWrapper"] {display:contents;}
.berlayar [data-testid="stMain"] {overflow:hidden;}
.berlayar [data-testid="stHeader"] {background:transparent; pointer-events:none;}
.berlayar [data-testid="stHeader"] :is(button,a) {pointer-events:auto;}
.berlayar [class*="st-key-layar"] {position:absolute; top:0; left:0; width:var(--w); max-width:none; height:var(--h); box-sizing:border-box; flex-wrap:nowrap; justify-content:safe center;
  padding:44px max(116px, calc((var(--w) - 1240px) / 2)) 30px; background:var(--dasar); overflow:hidden auto; transform-origin:50% 50%;
  transition:transform .75s cubic-bezier(.22,.8,.2,1), opacity .6s, border-radius .6s;}
.berlayar [class*="st-key-layar"] > * {flex-shrink:0;}
.berlayar .st-key-panggung::after {content:""; position:absolute; inset:0; z-index:40; pointer-events:none; background:radial-gradient(460px circle at var(--mx,72%) var(--my,30%), rgba(226,197,139,.12), transparent 70%);}
.dok button {position:fixed; z-index:60; background:none; border:0; padding:0; cursor:pointer; color:#F3EDDF; font:500 14px 'Hanken Grotesk',sans-serif; outline:none;}
.dok button span {position:absolute; white-space:nowrap; opacity:0; transition:opacity .3s; pointer-events:none;}
.dok button.tahan span, .dok button:focus-visible span {opacity:1;}
.dok button i {position:absolute; height:2px; width:0; background:#E2C58B; pointer-events:none;}
.dok button.tahan i {width:var(--panjang); transition:width 1.1s .15s linear;}
.dok .petunjuk {position:fixed; z-index:61; left:104px; top:50%; transform:translateY(-50%); background:#F3EDDF; color:#0F2621; padding:.7rem 1rem; border-radius:2px; font:500 15px/1.4 'Hanken Grotesk',sans-serif; max-width:15rem; pointer-events:none;}
@keyframes melayang {50% {translate:0 -7px;}}
.maju {display:inline-block; border:1px solid var(--emas); color:var(--emas); padding:.75rem 1.7rem; cursor:pointer; border-radius:2px; font-weight:550; transition:background .2s, color .2s;}
.maju:hover, .maju:focus-visible {background:var(--emas); color:#0F2621; outline:none;}

[data-testid="stForm"] {border:0; border-top:1px solid var(--garis); border-radius:0; padding:.9rem 0 0;}
[data-testid="stForm"] h3 {font-size:1.3rem; padding:0 0 .7rem;}
[data-testid="stForm"] [data-testid="stVerticalBlock"] {gap:.55rem;}
[data-testid="stForm"] [data-testid="stHorizontalBlock"] {gap:1.4rem;}
@media (min-width:821px) {
  .berlayar .st-key-pesan:has([data-testid="stAlert"]) {position:absolute; z-index:3; top:22px; left:max(116px, calc((var(--w) - 1240px) / 2)); width:calc(min(var(--w) - 232px, 1240px) * .54); max-height:112px; overflow:auto; background:var(--dasar);}
  .berlayar .st-key-layar5:has(.st-key-pesan [data-testid="stAlert"]) .sapaan {visibility:hidden;}
  .berlayar .st-key-pesan:not(:has([data-testid="stAlert"])) {display:none;}
  [data-testid="stForm"] [data-testid="stHorizontalBlock"] {flex-wrap:nowrap;}
  [data-testid="stForm"] [data-testid="stColumn"] {min-width:0; flex:1 1 0;}
}
[data-testid^="stBaseButton-secondary"] {background:transparent; border:1px solid var(--garis); border-radius:2px; color:var(--gading);}
[data-testid^="stBaseButton-secondary"]:hover {border-color:var(--emas); color:var(--emas);}
[data-testid^="stBaseButton-primary"] {border-radius:2px; padding:.7rem 2rem;}
[data-testid^="stBaseButton-primary"]:not(:disabled) {background:var(--emas); border-color:var(--emas); color:#0F2621;}
[data-testid^="stBaseButton-primary"]:not(:disabled) p {font-weight:650;}
[data-testid^="stBaseButton-primary"]:not(:disabled):hover {background:var(--gading); border-color:var(--gading); color:#0F2621;}

.pembuka {display:grid; grid-template-columns:1.2fr 1fr; gap:2rem; align-items:end; border-bottom:1px solid var(--garis);}
.pembuka .maju {margin-bottom:3.2rem;}
.pembuka .judul {font-size:clamp(2.7rem,6.2vw,5.1rem); line-height:1.02; margin:0 0 1.5rem; text-wrap:balance;}
.pembuka p {font-size:1.15rem; line-height:1.6; color:var(--redup); max-width:31rem; margin:0 0 1.7rem;}
.pintu {position:relative; height:470px; display:flex; justify-content:center; align-items:flex-end;}
.pintu::before {content:""; position:absolute; bottom:0; width:310px; height:440px; border-radius:155px 155px 0 0; background:linear-gradient(#F0DDB4,#D9B777);}
.pintu::after {content:""; position:absolute; bottom:0; width:270px; height:420px; border-radius:135px 135px 0 0; border:1px solid rgba(15,38,33,.35); border-bottom:0;}
.pintu svg.beji {position:relative; z-index:1; width:236px; margin-bottom:-4px;}
.pintu .ucapan {position:absolute; z-index:2; left:0; top:26px; max-width:11rem; background:var(--gading); color:#0F2621; padding:.8rem 1rem; line-height:1.4; font-weight:550; border-radius:2px;}
svg.beji {overflow:visible;}
.pintu {--badan:#2F6757;}
svg.beji {cursor:pointer; outline:none; transition:transform .25s ease-out;}
svg.beji:focus-visible {outline:2px solid var(--emas); outline-offset:6px;}
.beji .badan {transform-origin:100px 246px; animation:napas 3.4s ease-in-out infinite;}
.beji .mata {transition:transform .12s ease-out;}
.beji .kedip {transform-origin:100px 112px; animation:kedip 4.6s infinite;}
.beji .lambai {transform-origin:160px 128px; animation:lambai 5s ease-in-out infinite;}
.beji.senang .badan {animation:girang 1.5s ease-in-out infinite;}
.beji.cemas .badan {animation:gelisah 2.6s ease-in-out infinite;}
.beji .keringat {animation:tetes 2.2s ease-in infinite;}
@keyframes napas {50% {transform:scale(1.015,.982);}}
@keyframes kedip {0%,94%,100% {transform:scaleY(1);} 97% {transform:scaleY(.08);}}
@keyframes lambai {0%,42%,100% {transform:rotate(0);} 7%,21%,35% {transform:rotate(17deg);} 14%,28% {transform:rotate(-12deg);}}
@keyframes girang {0%,56%,100% {transform:none;} 10% {transform:scale(1.05,.92);} 30% {transform:translateY(-17px) scale(.98,1.03);} 48% {transform:scale(1.04,.94);}}
@keyframes gelisah {0%,60%,100% {transform:none;} 66%,78%,90% {transform:rotate(-1.6deg);} 72%,84% {transform:rotate(1.6deg);}}
@keyframes tetes {0% {transform:translateY(-6px); opacity:0;} 25% {opacity:1;} 80% {opacity:1;} 100% {transform:translateY(26px); opacity:0;}}

.kata {display:inline-block; overflow:hidden; vertical-align:top; padding-bottom:.16em; margin-bottom:-.16em;}
.kata > span {display:inline-block; animation:naik .95s cubic-bezier(.2,.75,.2,1) both; animation-delay:var(--d);}
@keyframes naik {from {transform:translateY(110%);}}
.daun {position:absolute; bottom:0; z-index:1; width:310px; height:440px; border-radius:155px 155px 0 0; overflow:hidden; perspective:1100px; pointer-events:none;}
.daun i {position:absolute; top:0; bottom:0; width:50%; background:#1D453B; border:1px solid #D9B777; animation:buka 1.7s .75s cubic-bezier(.6,0,.2,1) both;}
.daun i:first-child {left:0; transform-origin:left; --putar:-104deg;}
.daun i:last-child {right:0; transform-origin:right; --putar:104deg;}
.daun i::after {content:""; position:absolute; top:58%; width:11px; height:11px; border-radius:50%; background:#E2C58B;}
.daun i:first-child::after {right:12px;} .daun i:last-child::after {left:12px;}
@keyframes buka {0% {transform:none; opacity:1;} 85% {opacity:1;} 100% {transform:rotateY(var(--putar)); opacity:0;}}
.masuk {position:relative; z-index:1; display:flex; justify-content:center; animation:masuk .9s 1.5s cubic-bezier(.3,1.5,.5,1) both;}
.masuk {transform-origin:bottom;}
@keyframes masuk {from {transform:scale(.72); opacity:0;} 40% {opacity:1;}}
.pintu .ucapan {animation:muncul .45s 2.5s cubic-bezier(.3,1.5,.5,1) both; transform-origin:right bottom;}
@keyframes muncul {from {transform:scale(.4); opacity:0;}}
.orang svg {transition:transform .25s, fill .25s;}
.orang svg:hover {transform:translateY(-6px); fill:var(--emas);}

.dua {display:grid; grid-template-columns:1fr 1fr; gap:2rem 4.5rem; align-items:center;}
.dua.atas {align-items:start;}
.dua .orang {margin-top:1.8rem;}
.kaki {margin-top:1.4rem;}
.catatan {font-size:.9rem; line-height:1.5; color:var(--redup);}
.tajuk {font-size:2.2rem; line-height:1.15; margin-bottom:1rem;}
.dua .besar {font-size:clamp(1.9rem,3.4vw,2.8rem); line-height:1.12; text-wrap:balance;}
.dua .kecil {margin-top:.9rem; line-height:1.6; color:var(--redup);}
.orang {display:grid; grid-template-columns:repeat(20,1fr); gap:9px 6px;}
.orang svg {width:100%; height:auto; fill:#4F7A6C;}
.orang svg.keluar {fill:var(--risiko);}

.banding {margin:0 0 1.3rem;}
.banding .nama {font-weight:600; margin-bottom:.3rem;}
.baris {display:grid; grid-template-columns:8.5rem 1fr 3.4rem; gap:.7rem; align-items:center; line-height:1.65;}
.baris .isi {display:block; height:10px; border-radius:0 4px 4px 0; background:var(--aman);}
.baris .isi.tinggi {background:var(--risiko);}
.fakta {margin:0;}
.fakta dt {font-weight:600; padding-top:1rem; border-top:1px solid var(--garis);}
.fakta dd {margin:.2rem 0 1rem; color:var(--redup); line-height:1.6;}

.aturan {display:grid; grid-template-columns:1fr 1fr; gap:0 3.5rem; margin-bottom:1.6rem;}
.aturan .kepala {font-size:1.5rem; padding-bottom:.6rem;}
.aturan .butir {border-top:1px solid var(--garis); padding:.95rem 0 1.05rem; line-height:1.55; color:var(--redup);}
.aturan .butir b {display:block; color:var(--gading); font-weight:600;}

.sapaan {display:flex; align-items:center; gap:1.2rem;}
.sapaan svg.beji {width:70px; flex:none;}
.sapaan > div {line-height:1.6; color:var(--redup); max-width:38rem;}

.hasil {display:grid; grid-template-columns:130px minmax(240px,320px) 1fr; gap:2.2rem; align-items:center; background:var(--panel); border-top:3px solid var(--w); padding:1.3rem 2.2rem; margin:0 0 .6rem;}
.hasil svg.beji {width:100%;}
.hasil .putusan {font-size:2.1rem; line-height:1.15; text-wrap:balance;}
.hasil .saran {margin-top:.9rem; line-height:1.6; color:var(--redup);}
.dial {width:100%; display:block;}
.dial .nilai {stroke-dasharray:var(--n) 100;}
.dial text {font-family:'Hanken Grotesk',sans-serif; fill:var(--redup); font-size:11px;}
.dial text.angka {font-family:'Bodoni Moda',Didot,Georgia,serif; font-size:54px; fill:var(--gading);}

.alasan {display:grid; grid-template-columns:1fr 1fr; gap:0 3rem; margin:.4rem 0 .8rem;}
.alasan .kepala {font-weight:600; padding-bottom:.5rem;}
.alasan .faktor {display:grid; grid-template-columns:1fr 38%; gap:1rem; align-items:center; border-top:1px solid var(--garis); padding:.45rem 0; line-height:1.35;}
.alasan .faktor i {display:block; height:10px; border-radius:0 4px 4px 0;}
.banding2 {display:grid; grid-template-columns:7rem 1fr 3.6rem; gap:.5rem .9rem; align-items:center; margin:1rem 0 .4rem;}
.banding2 .jalur {position:relative; height:14px; background:#23493F;}
.banding2 .jalur i {display:block; height:14px; border-radius:0 4px 4px 0; transition:width .5s;}
.banding2 .jalur::after {content:""; position:absolute; left:50%; top:-4px; height:22px; width:2px; background:var(--gading);}
.simpulan {font-size:1.6rem; line-height:1.25; margin-top:1rem;}

@media (max-width:820px) {
  .pembuka, .dua, .aturan, .alasan, .hasil {grid-template-columns:1fr;}
  .pembuka p {margin-bottom:1.4rem;}
  .pintu {height:400px;}
  .pintu::before, .daun {width:260px; height:370px;} .pintu::after {width:226px; height:352px;}
  .pintu svg.beji {width:200px;}
  .orang {gap:6px 3px;}
  .berlayar [class*="st-key-layar"] {padding:52px 20px 64px; justify-content:flex-start;}
  .dok button {width:26px; height:26px;} .dok button::after {content:""; position:absolute; inset:8px; border-radius:50%; background:#5E8577; transition:.3s;}
  .dok button[aria-current="true"]::after {background:#E2C58B; inset:6px;} .dok button :is(span,i) {display:none;}
  .aturan .kepala {padding-top:1.4rem;} .alasan .kepala {padding-top:1.2rem;}
  .hasil {padding:1.4rem; gap:1.2rem;} .hasil svg.beji {width:110px; margin:auto;}
  .baris {grid-template-columns:7.2rem 1fr 3.2rem;}
  .banding2 {grid-template-columns:5rem 1fr 3rem;}
}
@media (prefers-reduced-motion:reduce) {.stApp *, .stApp ::before {animation:none !important;} .daun {display:none;} .banding2 .jalur i {transition:none;}}
</style>
"""

# Persentase karyawan yang keluar menurut kelompok (data latih, sama dengan notebook bagian 3.2)
TEMUAN = [
    ("Lembur", ("Lembur", 28.5), ("Tidak lembur", 11.1)),
    ("Perjalanan dinas", ("Sering", 25.3), ("Tidak pernah", 7.3)),
    ("Status pernikahan", ("Belum menikah", 25.5), ("Menikah", 12.2)),
    ("Kepuasan kerja", ("Rendah", 22.1), ("Sangat tinggi", 11.2)),
]
RISIKO, AMAN = "#DB6B3A", "#35A79A"


# Gerak dan interaksi. Tanpa JavaScript pun seluruh isi halaman tetap terbaca.
GERAK = """
<script>
(() => {
  if (window.__beji) return;
  window.__beji = true;
  const tenang = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const cerita = [
    'Aku belajar dari 1.176 karyawan di data latih.',
    'Karyawan yang lembur lebih sering keluar: 28,5% berbanding 11,1%.',
    'Di data uji, aku mengenali 28 dari 47 karyawan yang keluar. Aku masih bisa salah, ya.',
    'Skor di atas 50 artinya perlu diajak bicara, bukan dihukum.',
    'Aku menang dari Decision Tree dan Random Forest pada F1 validasi silang.',
    'Aku paling sering keliru pada karyawan yang tidak lembur dan yang berusia 41 tahun ke atas.'
  ];
  let ke = 0, x = 0, y = 0, antre = false;

  // Mata dan badan Beji mengikuti kursor, cahaya latar ikut bergeser
  addEventListener('pointermove', e => {
    x = e.clientX; y = e.clientY;
    if (tenang || antre) return;
    antre = true;
    requestAnimationFrame(() => {
      antre = false;
      const app = document.querySelector('.stApp');
      if (app) { app.style.setProperty('--mx', x + 'px'); app.style.setProperty('--my', y + 'px'); }
      document.querySelectorAll('svg.beji').forEach(b => {
        const k = b.getBoundingClientRect();
        const dx = Math.max(-1, Math.min(1, (x - k.left - k.width / 2) / 420));
        const dy = Math.max(-1, Math.min(1, (y - k.top - k.height * .45) / 320));
        const mata = b.querySelector('.mata');
        if (mata) mata.style.transform = `translate(${dx * 7}px, ${dy * 5}px)`;
        b.style.transform = `perspective(700px) rotateY(${dx * 13}deg) rotateX(${-dy * 6}deg)`;
      });
    });
  });

  // Klik Beji: melompat dan bercerita
  const sapa = b => {
    if (!tenang) b.querySelector('.badan').animate([
      {transform: 'none'}, {transform: 'scale(1.08,.86)', offset: .18},
      {transform: 'translateY(-34px) scale(.95,1.06)', offset: .5},
      {transform: 'scale(1.07,.9)', offset: .82}, {transform: 'none'}], {duration: 620, easing: 'ease-out'});
    const balon = b.closest('.pintu, .sapaan')?.querySelector('.ucapan');
    if (!balon || !balon.firstChild) return;
    balon.firstChild.nodeValue = cerita[ke++ % cerita.length];
    if (!tenang) balon.animate([{transform: 'scale(.92)'}, {transform: 'none'}], {duration: 260, easing: 'ease-out'});
  };
  addEventListener('click', e => { const b = e.target.closest?.('svg.beji'); if (b) sapa(b); });
  addEventListener('keydown', e => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.matches?.('svg.beji')) { e.preventDefault(); sapa(e.target); }
  });

  // Panggung: satu layar aktif, layar sebelumnya menunggu di tepi kiri dan berikutnya di tepi kanan
  const nama = ['Kenali', 'Data', 'Model', 'Aturan', 'Isi data', 'Hasil', 'Simulasi'];
  const layar = i => document.querySelector('.st-key-layar' + i);
  const ada = () => nama.map((_, i) => i + 1).filter(layar);
  const gaya = document.head.appendChild(document.createElement('style'));
  const dok = document.body.appendChild(document.createElement('nav'));
  dok.className = 'dok'; dok.setAttribute('aria-label', 'Pindah layar');
  let pernahPindah = false, pose = {}, aktif = 1, intip = 0, jeda = 0, sibuk = 0, susunan = '';

  // Pose: titik tengah layar (x, y), skala k, dan kemiringan r. Urutan fungsi selalu sama agar gerakannya halus.
  const tulisPose = q => `translate(${q.x.toFixed(2)}px,${q.y.toFixed(2)}px) translate(-50%,-50%) perspective(1500px) rotateY(${q.r.toFixed(2)}deg) scale(${q.k.toFixed(5)})`;

  const susun = () => {
    const daftar = ada();
    if (!daftar.length) return;
    const vw = innerWidth, vh = innerHeight, kecil = vw <= 820;
    const s = kecil ? 1 : Math.min(1.7, vh / 760, vw / 1240);
    const w = vw / s, h = vh / s, k = 158 / w, tinggi = h * k;
    let css = `.berlayar{--w:${w}px;--h:${h}px}`;
    const urut = {'-1': daftar.filter(i => i < aktif), '1': daftar.filter(i => i > aktif)};
    pose = {};
    daftar.forEach((i, n) => {
      let q = {x: vw / 2, y: vh / 2, r: 0, k: s}, z = 5, lain = 'border-radius:0;';
      let b = dok.querySelector(`[data-ke="${i}"]`);
      if (!b) {
        b = document.createElement('button');
        b.dataset.ke = i; b.type = 'button'; b.setAttribute('aria-label', 'Layar ' + nama[i - 1]);
        const teks = document.createElement('span');
        teks.textContent = nama[i - 1];
        b.append(document.createElement('i'), teks);
        b.onclick = () => pindah(i);
        b.onpointerenter = e => {
          if (e.pointerType === 'touch' || i === aktif || Date.now() < sibuk) return;
          intip = i; b.classList.add('tahan'); susun();
          clearTimeout(jeda); jeda = setTimeout(() => pindah(i), 1350);
        };
        b.onpointerleave = () => { clearTimeout(jeda); b.classList.remove('tahan'); if (intip === i) { intip = 0; susun(); } };
        dok.append(b);
      }
      if (kecil) {
        if (i !== aktif) { q = {x: vw / 2 + (i < aktif ? -vw : vw), y: vh / 2, r: 0, k: s * .7}; z = 3; lain = 'visibility:hidden;'; }
        b.style.cssText = `left:${vw / 2 - daftar.length * 14 + n * 28}px;top:${vh - 40}px`;
      } else if (i !== aktif) {
        const sisi = i < aktif ? -1 : 1, grup = urut[sisi], ke = grup.indexOf(i);
        const jarak = Math.min(tinggi + 26, (vh - 140) / grup.length);
        const y = vh / 2 + (ke - (grup.length - 1) / 2) * jarak;
        const tepi = d => sisi < 0 ? d : vw - d;
        if (i === intip) {
          const p = 430 / w, py = Math.max(h * p / 2 + 24, Math.min(vh - h * p / 2 - 56, y));
          q = {x: tepi(96 + 215), y: py, r: 0, k: p}; z = 30;
          lain = `border-radius:${14 / p}px;opacity:1;overflow:hidden;box-shadow:0 0 0 ${1.5 / p}px #E2C58B, 0 ${26 / p}px ${70 / p}px rgba(0,0,0,.6);`;
          const x0 = sisi < 0 ? 96 : vw - 96 - 430, bawah = py + h * p / 2;
          b.style.setProperty('--panjang', '430px');
          const kx = sisi < 0 ? 0 : vw - 526, ky = y - jarak / 2;
          b.lastChild.style.cssText = `left:${x0 - kx}px;top:${bawah + 14 - ky}px`;
          b.firstChild.style.cssText = `left:${x0 - kx}px;top:${bawah + 6 - ky}px`;
          b.style.cssText = `--panjang:430px;left:${kx}px;top:${ky}px;width:526px;height:${jarak}px`;
        } else {
          q = {x: tepi(12), y, r: sisi * -38, k}; z = 10 + ke;
          lain = `border-radius:${10 / k}px;opacity:.72;overflow:hidden;box-shadow:0 0 0 ${1 / k}px #4C7466, 0 ${12 / k}px ${30 / k}px rgba(0,0,0,.45);animation:melayang ${5 + ke % 3}s ${-ke * 1.3}s ease-in-out infinite;`;
          b.style.cssText = `left:${sisi < 0 ? 0 : vw - 92}px;top:${y - jarak / 2}px;width:92px;height:${jarak}px`;
        }
      } else b.style.cssText = 'left:-200px;top:0;width:0;height:0';
      pose[i] = q;
      css += `.berlayar .st-key-layar${i}{transform:${tulisPose(q)};z-index:${z};${lain}}`;
      b.setAttribute('aria-current', i === aktif);
      b.tabIndex = i === aktif ? -1 : 0;
      const l = layar(i);
      if (l.inert !== (i !== aktif)) l.inert = i !== aktif;
    });
    dok.querySelectorAll('button').forEach(b => { if (!daftar.includes(+b.dataset.ke)) b.remove(); });
    if (css !== susunan) gaya.textContent = susunan = css;
  };

  // Gerak kamera: mundur, meluncur ke samping, lalu maju. Lintasan dihitung per titik supaya tidak patah.
  const LAMA = 1450;
  const halus = t => { t = Math.max(0, Math.min(1, t)); return t < .5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2; };
  const terbang = (el, a, b, mundur) => {
    const titik = [], N = 40, sudut = 26;
    for (let n = 0; n <= N; n++) {
      const t = n / N;
      const g = mundur ? halus((t - .1) / .9) : halus(t / .9);
      const z = mundur ? halus(t / .88) : halus((t - .12) / .88);
      const lengkung = Math.sin(Math.PI * g) * innerHeight * .035;
      const kini = a.k * (b.k / a.k) ** z, muncul = Math.min(1, (mundur ? t : 1 - t) * 7);
      titik.push({
        transform: tulisPose({x: a.x + (b.x - a.x) * g, y: a.y + (b.y - a.y) * g - lengkung,
                              r: a.r + (b.r - a.r) * g, k: kini}),
        boxShadow: `0 0 0 ${muncul / kini}px #4C7466, 0 ${24 / kini}px ${64 / kini}px rgba(0,0,0,${muncul * .5})`,
        borderRadius: muncul * sudut / Math.max(.35, kini) + 'px'
      });
    }
    el.animate(titik, {duration: LAMA, easing: 'linear'});
    el.animate(mundur ? [{zIndex: 24, opacity: 1}, {zIndex: 24, opacity: 1, offset: .6}, {zIndex: 24, opacity: .72}]
                      : [{zIndex: 26, opacity: .9}, {zIndex: 26, opacity: 1, offset: .3}, {zIndex: 26, opacity: 1}], {duration: LAMA});
  };

  const tumbuh = (el, tunda) => el.animate([{width: 0}, {}], {duration: 850, delay: tunda, easing: 'cubic-bezier(.2,.75,.2,1)', fill: 'backwards'});
  const pindah = i => {
    if (i === aktif || !layar(i)) return;
    clearTimeout(jeda);
    dok.querySelectorAll('.tahan').forEach(b => b.classList.remove('tahan'));
    const lama = aktif, dulu = {...pose};
    aktif = i; intip = 0; sibuk = Date.now() + LAMA;
    susun();
    layar(i).scrollTop = 0;
    if (tenang) return;
    if (layar(lama) && dulu[lama]) terbang(layar(lama), dulu[lama], pose[lama], true);
    terbang(layar(i), dulu[i] || {x: innerWidth * 1.1, y: innerHeight / 2, r: -38, k: pose[i].k * .12}, pose[i], false);
    if (!pernahPindah && innerWidth > 820) {
      pernahPindah = true;
      const p = document.createElement('div');
      p.className = 'petunjuk'; p.textContent = 'Halaman yang lewat menunggu di tepi. Arahkan kursor ke sana untuk kembali.';
      dok.append(p);
      p.animate([{opacity: 0}, {opacity: 1, offset: .08}, {opacity: 1, offset: .92}, {opacity: 0}],
                {duration: 5200, delay: LAMA, fill: 'both'}).onfinish = () => p.remove();
    }
    // Grafik di layar tujuan bergerak setiap kali layarnya dibuka
    layar(i).querySelectorAll('.batang, .baris .isi, .faktor i').forEach((e, n) => tumbuh(e, 850 + n * 70));
    layar(i).querySelectorAll('.orang .keluar').forEach((k, n) => k.animate(
      [{fill: '#4F7A6C', transform: 'none'}, {fill: '#E2C58B', transform: 'translateY(-14px)', offset: .5}, {fill: '#DB6B3A', transform: 'none'}],
      {duration: 700, delay: 1050 + n * 90, easing: 'ease-in-out', fill: 'backwards'}));
  };
  const geser = arah => {
    const daftar = ada(), n = daftar.indexOf(aktif) + arah;
    if (daftar[n]) pindah(daftar[n]);
  };
  addEventListener('resize', susun);
  addEventListener('click', e => { if (e.target.closest?.('.maju')) geser(1); });
  addEventListener('keydown', e => {
    if (e.target.matches?.('.maju') && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); return geser(1); }
    if (e.target.closest?.('input, textarea, [role="combobox"], [role="listbox"]') && e.target.type !== 'checkbox') return;
    if (e.key === 'ArrowRight' || e.key === 'PageDown') geser(1);
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') geser(-1);
  });
  // Roda mouse di layar panduan: maju dan mundur, bukan menggulir
  addEventListener('wheel', e => {
    if (aktif > 4 || innerWidth <= 820 || Date.now() < sibuk + 250 || Math.abs(e.deltaY) < 12) return;
    const l = layar(aktif), arah = e.deltaY > 0 ? 1 : -1;
    if (l && l.scrollHeight > l.clientHeight + 4) return;
    if (aktif + arah <= 4) geser(arah);
  }, {passive: true});

  const tampilHasil = h => {
    const angka = h.querySelector('.angka'), busur = h.querySelector('.nilai');
    pindah(6);
    if (tenang || !angka || !busur) return;
    const teks = angka.textContent, akhir = parseFloat(teks), mulai = performance.now() + 900, lama = 1500;
    busur.animate([{strokeDasharray: '0 100'}, {strokeDasharray: akhir + ' 100'}], {duration: lama, delay: 900, fill: 'backwards', easing: 'cubic-bezier(.2,.7,.2,1)'});
    const node = angka.firstChild, giliran = h.className;
    const hitung = t => {
      if (h.className !== giliran) return;
      const p = Math.max(0, Math.min(1, (t - mulai) / lama));
      node.nodeValue = p < 1 ? (akhir * (1 - Math.pow(1 - p, 3))).toFixed(1) : teks;
      if (p < 1) requestAnimationFrame(hitung);
    };
    requestAnimationFrame(hitung);
  };

  let hasil = null, sudahMasuk = false, adaGalat = false;
  const periksa = () => {
    if (!layar(1)) return;
    document.documentElement.classList.add('berlayar');
    if (!layar(aktif)) { aktif = ada().filter(i => i < aktif).pop() || 1; }
    susun();
    if (layar(5) && !sudahMasuk) { sudahMasuk = true; pindah(5); }
    const galat = document.querySelector('.st-key-layar5 [data-testid="stAlert"]');
    if (galat && !adaGalat) layar(5).scrollTop = 0;
    adaGalat = !!galat;
    const h = document.querySelector('.hasil');
    if (!h) hasil = null;
    else if (h.className !== hasil) { hasil = h.className; tampilHasil(h); }
  };
  let tunggu = false;
  new MutationObserver(() => {
    if (tunggu) return;
    tunggu = true;
    requestAnimationFrame(() => { tunggu = false; periksa(); });
  }).observe(document.body, {childList: true, subtree: true, attributes: true, attributeFilter: ['class']});
  periksa();
})();
</script>
"""


def tulis(html):
    """Menampilkan HTML; indentasi dibuang supaya tidak dibaca sebagai blok kode."""
    st.markdown(" ".join(b.strip() for b in html.splitlines()), unsafe_allow_html=True)


def masuk():
    st.session_state["masuk"] = True


def beji(suasana="sapa"):
    """Maskot Beji, kartu identitas karyawan. suasana: sapa, senang, atau cemas."""
    emas, tua, krem, tembaga = "var(--badan,#D9B777)", "#0F2621", "#F7F1E3", "#DB6B3A"

    def lengan(d, x, y, kelas="diam"):
        return (f'<g class="{kelas}"><path d="{d}" fill="none" style="stroke:{emas}" stroke-width="11" stroke-linecap="round"/>'
                f'<circle cx="{x}" cy="{y}" r="10" style="fill:{emas}"/></g>')

    mata = (f'<g class="mata"><g class="kedip"><ellipse cx="78" cy="112" rx="7" ry="9.5" fill="{tua}"/><ellipse cx="122" cy="112" rx="7" ry="9.5" fill="{tua}"/>'
            '<circle cx="80.5" cy="108" r="2.6" fill="#fff"/><circle cx="124.5" cy="108" r="2.6" fill="#fff"/></g></g>')
    if suasana == "cemas":
        tangan = lengan("M42 140 Q20 138 34 162", 40, 166) + lengan("M158 140 Q180 138 166 162", 160, 166)
        wajah = (mata + f'<path d="M66 97 L86 91 M134 97 L114 91" stroke="{tua}" stroke-width="4.5" stroke-linecap="round"/>'
                 f'<path d="M84 140 Q92 131 100 137 Q108 143 116 134" fill="none" stroke="{tua}" stroke-width="4.5" stroke-linecap="round"/>'
                 '<path class="keringat" d="M146 84 Q138 98 146 101 Q154 98 146 84 Z" fill="#5DB4C9"/>')
    elif suasana == "senang":
        tangan = lengan("M42 130 Q18 116 16 88", 15, 82) + lengan("M158 130 Q182 116 184 88", 185, 82)
        wajah = (f'<path d="M69 114 Q78 102 87 114 M113 114 Q122 102 131 114" fill="none" stroke="{tua}" stroke-width="5" stroke-linecap="round"/>'
                 f'<path d="M84 126 H116 Q114 146 100 146 Q86 146 84 126 Z" fill="{tua}"/>'
                 f'<path d="M91 141 Q100 134 109 141 Q105 146 100 146 Q95 146 91 141 Z" fill="{tembaga}"/>')
    else:
        tangan = lengan("M42 134 Q18 146 28 168", 30, 172) + lengan("M158 130 Q180 122 182 94", 183, 88, "lambai")
        wajah = mata + f'<path d="M84 128 Q100 146 116 128" fill="none" stroke="{tua}" stroke-width="5" stroke-linecap="round"/>'
    return (
        '<svg class="beji '+suasana+'" viewBox="0 0 200 250" role="button" tabindex="0" aria-label="Beji, maskot kartu identitas karyawan. Klik untuk menyapa.">'
        '<g class="badan">'
        f'<path d="M70 0 L96 46 M130 0 L104 46" stroke="{tembaga}" stroke-width="10"/>'
        f'<path d="M80 200 V236 M120 200 V236" style="stroke:{emas}" stroke-width="12"/>'
        f'<path d="M62 246 Q62 232 86 232 V246 Z M138 246 Q138 232 114 232 V246 Z" fill="{tembaga}"/>'
        f'{tangan}'
        f'<rect x="40" y="54" width="120" height="152" rx="18" fill="{krem}" style="stroke:{emas}" stroke-width="5"/>'
        f'<path d="M42 82 V72 Q42 56 58 56 H142 Q158 56 158 72 V82 Z" style="fill:{emas}"/>'
        f'<rect x="84" y="64" width="32" height="8" rx="4" fill="{tua}"/><rect x="92" y="42" width="16" height="26" rx="4" fill="#CFC7B2"/>'
        f'<circle cx="62" cy="128" r="7" fill="#F0B79A"/><circle cx="138" cy="128" r="7" fill="#F0B79A"/>'
        f'{wajah}'
        f'<path d="M92 156 H108 L104 167 L111 190 L100 200 L89 190 L96 167 Z" fill="{tembaga}"/>'
        f'<path d="M54 174 H78 M54 186 H72 M122 174 H146 M128 186 H146" stroke="#CFC7B2" stroke-width="5" stroke-linecap="round"/>'
        '</g></svg>'
    )


def gambar_orang():
    """100 orang, 16 di antaranya ditandai keluar (proporsi pada dataset: 16,1%)."""
    svg = '<svg class="{}" viewBox="0 0 10 20"><circle cx="5" cy="3.4" r="3"/><path d="M1 19V11a4 3.6 0 0 1 8 0v8z"/></svg>'
    return "".join(svg.format("keluar" if i >= 84 else "tetap") for i in range(100))


def gambar_dial(skor, warna):
    """Setengah lingkaran 0-100 dengan tanda batas keputusan di 50."""
    busur = 'd="M20 130 A110 110 0 0 1 240 130" pathLength="100" fill="none" stroke-width="14"'
    return (f'<svg class="dial" viewBox="0 0 260 152" role="img" aria-label="Skor risiko {skor:.1f} dari 100">'
            f'<path {busur} stroke="#2B5247"/><path class="nilai" {busur} stroke="{warna}" style="--n:{skor:.1f}"/>'
            '<path d="M130 8 V34" stroke="#F3EDDF" stroke-width="2"/><text x="130" y="50" text-anchor="middle">batas 50</text>'
            f'<text class="angka" x="130" y="118" text-anchor="middle">{skor:.1f}</text>'
            '<text x="20" y="149" text-anchor="middle">0</text><text x="240" y="149" text-anchor="middle">100</text>'
            '<text x="130" y="138" text-anchor="middle">skor risiko dari 100</text></svg>')


# ----------------------------------------------------------------- model
def hitung(d):
    """Prediksi dan skor risiko untuk satu karyawan. Urutan kolom sama dengan training."""
    data_baru = pd.DataFrame([d])[paket["fitur"]]
    hasil = paket["label"][int(model.predict(data_baru)[0])]
    return hasil, float(model.predict_proba(data_baru)[0, 1] * 100)


def teks_nilai(fitur, nilai):
    if fitur in PILIHAN_ANGKA:
        return PILIHAN_ANGKA[fitur][nilai].split(" - ")[-1]
    return TAMPILAN.get(nilai, nilai)


def alasan_skor(d):
    """Sumbangan tiap fitur pada skor Logistic Regression.

    Angka: koefisien x selisih dari rata-rata data latih (dalam simpangan baku).
    Kategori: koefisien pilihan dikurangi rata-rata koefisien semua pilihan fitur itu.
    """
    pre, koef = model.named_steps["pre_proc"], model.named_steps["model"].coef_[0]
    angka, kategori = pre.transformers_[0][2], pre.transformers_[1][2]
    skala, encoder = pre.named_transformers_["num"], pre.named_transformers_["cat"]
    hasil = {f: koef[i] * (d[f] - skala.mean_[i]) / skala.scale_[i] for i, f in enumerate(angka)}
    awal = len(angka)
    for f, pilihan in zip(kategori, encoder.categories_):
        k = koef[awal:awal + len(pilihan)]
        hasil[f] = k[list(pilihan).index(d[f])] - k.mean()
        awal += len(pilihan)
    return hasil


def tampil_alasan(d):
    st.subheader("Mengapa skornya segini?")
    sumbangan = sorted(alasan_skor(d).items(), key=lambda s: s[1])
    turun = [s for s in sumbangan if s[1] < 0][:4]
    naik = [s for s in reversed(sumbangan) if s[1] > 0][:4]
    terbesar = max(abs(n) for _, n in turun + naik)
    kolom = ""
    for judul, daftar, warna in (("Menaikkan risiko", naik, RISIKO), ("Menurunkan risiko", turun, AMAN)):
        kolom += f'<div><div class="kepala">{judul}</div>'
        for f, n in daftar:
            label = LABEL[f].split(" (")[0].rstrip("?")
            kolom += (f'<div class="faktor" title="Sumbangan {n:+.2f}"><span>{label}: <b>{teks_nilai(f, d[f])}</b></span>'
                      f'<i style="width:{abs(n) / terbesar * 100:.0f}%; background:{warna}"></i></div>')
        kolom += "</div>"
    tulis(f'<div class="alasan">{kolom}</div>')
    st.caption("Dibaca langsung dari koefisien Logistic Regression, dibandingkan dengan nilai rata-rata. "
               "Ini cara model menghitung, bukan penyebab seseorang keluar.")
    tulis('<div><span class="maju" role="button" tabindex="0">Coba simulasi</span></div>')


SIMULASI = ["OverTime", "BusinessTravel", "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "StockOptionLevel"]


@st.fragment
def tampil_simulasi(d, skor_awal):
    """Ubah kondisi kerja dan lihat reaksi model. Hanya bagian ini yang dijalankan ulang."""
    tulis('<div class="tajuk serif">Bagaimana kalau kondisinya berubah?</div>')
    st.write("Ubah kondisi kerja di bawah ini. Skornya dihitung ulang oleh model yang sama.")
    ubah, kolom = dict(d), st.columns(3)
    for i, f in enumerate(SIMULASI):
        pilihan = paket["kategori"].get(f) or list(PILIHAN_ANGKA[f])
        ubah[f] = kolom[i % 3].selectbox(LABEL[f], pilihan, index=pilihan.index(d[f]), key=f"sim_{f}",
                                         format_func=lambda v, f=f: teks_nilai(f, v))
    hasil, skor = hitung(ubah)
    selisih = skor - skor_awal
    if ubah == d:
        kalimat = "Belum ada yang diubah."
    elif abs(selisih) < 0.05:
        kalimat = "Skornya hampir tidak berubah."
    else:
        kalimat = f"Skor {'turun' if selisih < 0 else 'naik'} {abs(selisih):.1f} poin, sekarang {TEKS_HASIL[hasil]}."
    baris = "".join(
        f'<span>{nama}</span><span class="jalur"><i style="width:{n:.1f}%; background:{RISIKO if n > 50 else AMAN}"></i></span><b>{n:.1f}</b>'
        for nama, n in (("Sekarang", skor_awal), ("Simulasi", skor)))
    tulis(f'<div class="banding2">{baris}</div><div class="simpulan serif">{kalimat}</div>')
    st.caption("Garis tegak adalah batas 50. Simulasi menunjukkan reaksi model, bukan jaminan bahwa "
               "mengubah kondisi itu akan membuat karyawan bertahan.")


TEKS_HASIL = {"Yes": "berisiko keluar (Yes)", "No": "cenderung bertahan (No)"}


# ----------------------------------------------------------------- layar panduan
# F1 (Yes) validasi silang 5 fold, sama dengan notebook bagian 6.4 dan 6.5
PERBANDINGAN = [
    ("Logistic Regression, dioptimasi", 0.577),
    ("Logistic Regression, awal", 0.499),
    ("Random Forest", 0.461),
    ("Decision Tree", 0.379),
]


def layar_kenali():
    judul = " ".join(f'<span class="kata"><span style="--d:{.15 + i * .11:.2f}s">{k}</span></span>'
                     for i, k in enumerate("Kenali risikonya sebelum mereka pamit.".split()))
    tulis(f"""
<div class="pembuka">
  <div>
    <div class="judul serif">{judul}</div>
    <p>Aplikasi ini memperkirakan risiko seorang karyawan keluar berdasarkan karakteristik pekerjaannya,
    supaya HR tahu siapa yang perlu diajak bicara lebih dulu.</p>
    <span class="maju" role="button" tabindex="0">Lihat datanya</span>
  </div>
  <div class="pintu"><div class="ucapan">Halo, aku Beji. Klik aku, aku punya cerita!</div><div class="masuk">{beji("sapa")}</div><div class="daun"><i></i><i></i></div></div>
</div>
""")


def layar_data():
    isi = ""
    for nama, *kelompok in TEMUAN:
        isi += f'<div class="banding"><div class="nama">{nama}</div>'
        for i, (label, nilai) in enumerate(kelompok):
            angka = f"{nilai:.1f}%".replace(".", ",")
            isi += (f'<div class="baris" title="{label}: {angka} keluar"><span>{label}</span>'
                    f'<span><span class="isi{" tinggi" if i == 0 else ""}" style="width:{nilai / 30 * 100:.1f}%"></span></span>'
                    f'<span>{angka}</span></div>')
        isi += "</div>"
    tulis(f"""
<div class="dua">
  <div>
    <div class="besar serif">Sekitar 16 dari 100 karyawan di dataset ini keluar.</div>
    <div class="kecil">Mereka yang berwarna tembaga. Tugas model adalah mengenali mereka lebih awal.</div>
    <div class="orang" role="img" aria-label="16 dari 100 karyawan keluar">{gambar_orang()}</div>
  </div>
  <div>
    <div class="tajuk serif">Siapa yang lebih sering keluar?</div>
    {isi}
    <div class="catatan">Persentase karyawan yang keluar di tiap kelompok, dari data latih. Ini pola, bukan bukti sebab-akibat.</div>
  </div>
</div>
<div class="kaki"><span class="maju" role="button" tabindex="0">Kenali modelnya</span></div>
""")


def layar_model():
    m = paket["metrik"]
    batang = "".join(
        f'<div class="banding"><div class="nama">{nama}</div><div class="baris" style="grid-template-columns:1fr 3.4rem">'
        f'<span><span class="isi batang" style="width:{f1 / .6 * 100:.1f}%; background:{"#E2C58B" if i == 0 else "#4F7A6C"}"></span></span>'
        f'<span>{f"{f1:.3f}".replace(".", ",")}</span></div></div>' for i, (nama, f1) in enumerate(PERBANDINGAN))
    tulis(f"""
<div class="dua atas">
  <div>
    <div class="tajuk serif">Yang perlu kamu tahu</div>
    <dl class="fakta">
    <dt>Employee attrition</dt><dd>Keluarnya karyawan dari perusahaan. Akibatnya ada biaya rekrutmen, pelatihan, dan adaptasi pengganti.</dd>
    <dt>Datanya fiktif</dt><dd>Model belajar dari IBM Employee Attrition, 1.470 karyawan rekaan yang dibuat IBM untuk latihan.</dd>
    <dt>Modelnya bisa salah</dt><dd>Pada data uji, model menangkap sekitar {m['recall_uji'] * 100:.0f}% karyawan yang keluar.
    Dari semua yang diberi peringatan, sekitar {m['precision_uji'] * 100:.0f}% benar-benar keluar.</dd>
    <dt>Skor 0 sampai 100 adalah skor risiko</dt><dd>Di atas 50 dibaca berisiko keluar. Skor 70 bukan berarti peluangnya pasti 70%.</dd>
    </dl>
  </div>
  <div>
    <div class="tajuk serif">Mengapa Logistic Regression?</div>
    <div class="kecil" style="margin:0 0 1.5rem">Nilai F1-nya paling tinggi saat diuji dengan validasi silang, lalu dinaikkan lagi lewat optimasi.</div>
    {batang}
    <div class="catatan">F1 menggabungkan ketepatan peringatan dan kemampuan menemukan karyawan yang keluar. Nilai terbaiknya 1.</div>
  </div>
</div>
<div class="kaki"><span class="maju" role="button" tabindex="0">Baca peraturannya</span></div>
""")


def layar_aturan():
    tulis("""
<div class="tajuk serif">Peraturan penggunaan</div>
<div class="aturan">
<div><div class="kepala serif">Lakukan</div>
<div class="butir"><b>Gunakan untuk belajar</b>Hasilnya tidak mewakili perusahaan nyata, termasuk di Indonesia.</div>
<div class="butir"><b>Biarkan manusia yang memutuskan</b>Hasilnya alasan untuk mengajak bicara, bukan vonis atau tanggal pasti seseorang keluar.</div>
<div class="butir"><b>Isi sesuai satuan</b>Jarak dalam mil, dan nilai uang mengikuti skala dataset, bukan Rupiah.</div></div>
<div><div class="kepala serif">Jangan lakukan</div>
<div class="butir"><b>Menjadikannya dasar hukuman</b>Tidak boleh dipakai untuk memecat, memberi sanksi, atau menunda promosi.</div>
<div class="butir"><b>Memasukkan data karyawan asli</b>Data sungguhan butuh izin orangnya. Pakai data contoh atau rekaan.</div>
<div class="butir"><b>Mengabaikan bias</b>Model memakai usia, jenis kelamin, dan status pernikahan, sehingga bisa tidak adil.</div></div>
</div>
""")
    setuju = st.checkbox("Saya sudah membaca dan menyetujui peraturan di atas")
    st.button("Masuk ke aplikasi", type="primary", disabled=not setuju, on_click=masuk)
    st.caption("Kelompok 5 Nagoya - Final Project Machine Learning")


# ----------------------------------------------------------------- layar prediksi
def layar_isi():
    """Form 30 isian. Mengembalikan (tombol ditekan, data, tempat pesan kesalahan)."""
    kiri, k1, k2, k3 = st.columns([4, 1, 1, 1], vertical_alignment="center")
    with kiri:
        tulis(f"""<div class="sapaan">{beji("sapa")}<div class="ucapan">Isi 30 data karyawan, lalu tekan Prediksi.
Baru pertama kali? Coba Isi Contoh A atau B dulu. Nilai uang mengikuti skala dataset, bukan Rupiah.</div></div>""")
    for kolom, (nama, isi) in zip((k1, k2), paket["contoh"].items()):
        kolom.button(f"Isi {nama}", on_click=isi_form, args=(isi,), width="stretch")
    k3.button("Kosongkan", on_click=isi_form, args=(None,), width="stretch")
    pesan = st.container(key="pesan")

    data = {}
    with st.form("form_karyawan"):
        for kolom, (judul, daftar) in zip(st.columns(len(BAGIAN)), BAGIAN.items()):
            with kolom:
                st.subheader(judul, anchor=False)
                for fitur, label in daftar:
                    data[fitur] = buat_input(fitur, label)
        tombol = st.form_submit_button("Prediksi", type="primary")
    return tombol, data, pesan


def layar_hasil(data, hasil, skor, ingat):
    if ingat:
        st.warning("Hasil kurang dapat diandalkan karena:\n\n" + "\n".join(f"- {s}" for s in ingat))
    if hasil == "Yes":
        warna, suasana, saran = RISIKO, "cemas", "Ajak karyawan ini bicara lebih dulu untuk memahami kondisinya."
    else:
        warna, suasana, saran = AMAN, "senang", "Skor rendah bukan jaminan. Model masih melewatkan sebagian karyawan yang keluar."
    tulis(f"""
<div class="hasil ke-{st.session_state["urutan"]}" style="--w:{warna}">
  {beji(suasana)}
  {gambar_dial(skor, warna)}
  <div><div class="putusan serif">Hasil prediksi: {TEKS_HASIL[hasil]}</div><div class="saran">{saran}
  Skor ini alat pengurut risiko, bukan peluang pasti.</div></div>
</div>
""")
    tampil_alasan(data)


# ----------------------------------------------------------------- alur aplikasi
st.markdown(CSS, unsafe_allow_html=True)
st.html(GERAK, unsafe_allow_javascript=True)

panggung = st.container(key="panggung")
with panggung:
    for nomor, isi_layar in enumerate((layar_kenali, layar_data, layar_model, layar_aturan), start=1):
        with st.container(key=f"layar{nomor}"):
            isi_layar()

    if st.session_state.get("masuk"):
        with st.container(key="layar5"):
            tombol, data, pesan = layar_isi()

        if tombol:
            salah, ingat = periksa(data)
            if salah:
                pesan.error("Prediksi belum dijalankan. Perbaiki isian berikut:\n\n" + "\n".join(f"- {s}" for s in salah))
            else:
                hasil, skor = hitung(data)
                st.session_state["urutan"] = st.session_state.get("urutan", 0) + 1
                with st.container(key="layar6"):
                    layar_hasil(data, hasil, skor, ingat)
                for f in SIMULASI:  # simulasi selalu mulai dari data yang baru diprediksi
                    st.session_state.pop(f"sim_{f}", None)
                with st.container(key="layar7"):
                    tampil_simulasi(data, skor)
