"""Melatih, membandingkan, mengoptimasi, menguji, dan menyimpan model attrition.

Jalankan dari folder proyek:  python train_model.py
Hasil: model_final.joblib (dipakai oleh app.py)

Langkah dan angkanya sama dengan notebook Nagoya_Kelompok05_UAS.ipynb.
"""
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

FOLDER = Path(__file__).resolve().parent
FILE_DATA = FOLDER / "emp_attrition.csv"
FILE_MODEL = FOLDER / "model_final.joblib"
SEED = 42

# Kode angka -> label teks, mengikuti kamus data sumber
PETA_KATEGORI = {
    "Education": {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"},
    "EnvironmentSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "JobSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "WorkLifeBalance": {1: "Bad", 2: "Good", 3: "Better", 4: "Best"},
}
KOLOM_DIBUANG = ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]


def main():
    # 1. Baca data, ubah kode menjadi label, pisahkan X dan y
    df = pd.read_csv(FILE_DATA)
    for kolom, peta in PETA_KATEGORI.items():
        df[kolom] = df[kolom].map(peta)
    X = df.drop(columns=KOLOM_DIBUANG + ["Attrition"])
    y = (df["Attrition"] == "Yes").astype(int)

    # 2. Bagi data 80:20 dengan stratifikasi
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    kolom_num = x_train.select_dtypes(include="number").columns.tolist()
    kolom_cat = x_train.select_dtypes(exclude="number").columns.tolist()

    def buat_pipeline(model):
        pre_proc = ColumnTransformer([
            ("num", StandardScaler(), kolom_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), kolom_cat),
        ])
        return Pipeline([("pre_proc", pre_proc), ("model", model)])

    # 3. Bandingkan tiga algoritma dengan fold dan metrik yang sama
    kandidat = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print("Validasi silang 5-fold, F1 (Yes):")
    for nama, model in kandidat.items():
        skor = cross_validate(buat_pipeline(model), x_train, y_train, cv=skf, scoring="f1")["test_score"]
        print(f"  {nama:20s} {skor.mean():.3f} ± {skor.std():.3f}")

    # 4. Optimasi kandidat terbaik, hanya memakai data latih
    pencarian = GridSearchCV(
        buat_pipeline(kandidat["Logistic Regression"]),
        param_grid={
            "model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10],
            "model__class_weight": ["balanced", {0: 1, 1: 3}, {0: 1, 1: 4}],
        },
        scoring="f1", cv=skf,
    )
    pencarian.fit(x_train, y_train)
    model_final = pencarian.best_estimator_
    print(f"Parameter terbaik: {pencarian.best_params_} | F1 CV: {pencarian.best_score_:.3f}")

    # 5. Uji akhir pada holdout
    pred = model_final.predict(x_test)
    print("\nHasil data uji:")
    print(classification_report(y_test, pred, target_names=["No", "Yes"], digits=3))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))

    # 6. Simpan pipeline beserta keterangan yang dibutuhkan aplikasi
    urutan = {k: list(v.values()) for k, v in PETA_KATEGORI.items()}
    benar_no = x_test[(y_test == 0) & (pred == 0)].iloc[0]
    benar_yes = x_test[(y_test == 1) & (pred == 1)].iloc[0]
    paket = {
        "model": model_final,
        "fitur": x_train.columns.tolist(),
        "kategori": {k: urutan.get(k, sorted(x_train[k].unique())) for k in kolom_cat},
        "rentang_latih": {k: (int(x_train[k].min()), int(x_train[k].max())) for k in kolom_num},
        "label": {0: "No", 1: "Yes"},
        "jabatan_departemen": {k: sorted(v.unique()) for k, v in x_train.groupby("JobRole")["Department"]},
        "contoh": {
            "Contoh A": {k: v if isinstance(v, str) else int(v) for k, v in benar_no.items()},
            "Contoh B": {k: v if isinstance(v, str) else int(v) for k, v in benar_yes.items()},
        },
        "metrik": {
            "f1_cv": float(pencarian.best_score_),
            "f1_uji": float(f1_score(y_test, pred)),
            "recall_uji": float(recall_score(y_test, pred)),
            "precision_uji": float(precision_score(y_test, pred)),
        },
        "versi": {
            "python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "joblib": joblib.__version__,
        },
    }
    joblib.dump(paket, FILE_MODEL)

    # 7. Muat kembali dan pastikan hasilnya sama
    muat = joblib.load(FILE_MODEL)
    assert np.array_equal(muat["model"].predict_proba(x_test), model_final.predict_proba(x_test))
    print(f"\nModel disimpan ke {FILE_MODEL.name} dan lolos uji muat ulang.")
    for nama, isi in muat["contoh"].items():
        data = pd.DataFrame([isi])[muat["fitur"]]
        hasil = muat["label"][int(muat["model"].predict(data)[0])]
        print(f"{nama}: prediksi {hasil}, skor risiko {muat['model'].predict_proba(data)[0, 1] * 100:.1f}")


if __name__ == "__main__":
    main()
