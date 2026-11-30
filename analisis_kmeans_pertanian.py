# ================================================================
# ANALISIS PENGELOMPOKAN KOMODITAS HASIL PERTANIAN
# Menggunakan Algoritma K-Means Clustering + CRISP-DM
# ================================================================
# Struktur data penelitian:
# - 7 komoditas sebagai OBJECT/objek clustering
# - 34 provinsi sebagai FEATURES/fitur
# - Tahun digunakan untuk membentuk karakteristik produksi
# - Nilai fitur = rata-rata produksi tahunan komoditas pada provinsi
#
# Letakkan file archive.zip pada folder yang sama dengan script ini.
# Script akan mengekstrak CSV secara otomatis.
# ================================================================

from pathlib import Path
import zipfile
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# ================================================================
# KONFIGURASI
# ================================================================
BASE_DIR = Path(__file__).resolve().parent
ZIP_PATH = BASE_DIR / "archive.zip"
DATA_DIR = BASE_DIR / "data_pertanian"
OUTPUT_DIR = BASE_DIR / "hasil_crisp_dm"

# Jumlah cluster yang diuji.
# Karena hanya ada 7 komoditas, K=2 s.d. 5 lebih mudah diinterpretasikan.
K_MIN = 2
K_MAX = 5
RANDOM_STATE = 42
N_INIT = 20
MAX_ITER = 300

# Scaling yang digunakan sesuai rancangan penelitian: Min-Max Scaling.
USE_MINMAX_SCALING = True

# Penanganan outlier dibuat opsional agar tidak otomatis mengubah data asli.
# Jika dosen meminta penanganan outlier secara eksplisit, ubah menjadi True.
HANDLE_OUTLIERS = False
OUTLIER_METHOD = "winsorize"  # hanya digunakan jika HANDLE_OUTLIERS=True

COMMODITY_FILES = {
    "Padi": "Padi.csv",
    "Jagung": "Jagung.csv",
    "Kedelai": "Kedelai.csv",
    "Kacang Tanah": "KacangTanah.csv",
    "Kacang Hijau": "KacangHijau.csv",
    "Ubi Jalar": "UbiJalar.csv",
    "Ubi Kayu": "UbiKayu.csv",
}

# ================================================================
# UTILITAS
# ================================================================
def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def prepare_directories():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_dataset():
    """TAHAP 1 - Pengumpulan Data: ekstraksi archive.zip."""
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan: {ZIP_PATH}\n"
            "Letakkan archive.zip di folder yang sama dengan script."
        )

    if not any(DATA_DIR.glob("*.csv")):
        with zipfile.ZipFile(ZIP_PATH, "r") as z:
            z.extractall(DATA_DIR)
        print(f"Dataset berhasil diekstrak ke: {DATA_DIR}")
    else:
        print(f"Dataset sudah tersedia di: {DATA_DIR}")


def load_raw_data():
    """TAHAP 2 - Data Understanding: membaca seluruh CSV."""
    raw = {}
    for commodity, filename in COMMODITY_FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"CSV tidak ditemukan: {path}")
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        if "Provinsi" not in df.columns:
            raise ValueError(f"Kolom 'Provinsi' tidak ditemukan pada {filename}")
        raw[commodity] = df
    return raw


# ================================================================
# TAHAP 1 CRISP-DM - BUSINESS / DOMAIN UNDERSTANDING
# ================================================================
def business_domain_understanding():
    """Dokumentasi tujuan analisis; tidak ada perhitungan model di tahap ini."""
    return {
        "tujuan": "Mengelompokkan komoditas hasil pertanian berdasarkan kemiripan karakteristik produksi.",
        "objek_clustering": "7 komoditas",
        "fitur": "34 provinsi",
        "algoritma": "K-Means Clustering",
        "evaluasi": "Elbow Method dan Silhouette Score",
    }


# ================================================================
# TAHAP 2 CRISP-DM - DATA UNDERSTANDING / EDA
# ================================================================
def data_summary(raw):
    rows = []
    for commodity, df in raw.items():
        year_cols = [c for c in df.columns if str(c).isdigit()]
        rows.append({
            "Komoditas": commodity,
            "Jumlah Provinsi": df["Provinsi"].nunique(),
            "Tahun Awal": min(map(int, year_cols)),
            "Tahun Akhir": max(map(int, year_cols)),
            "Jumlah Tahun": len(year_cols),
            "Missing Value": int(df[year_cols].isna().sum().sum()),
            "Baris": len(df),
            "Kolom": len(df.columns),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "01_ringkasan_dataset.csv", index=False)
    return summary


def check_province_consistency(raw):
    province_sets = [set(df["Provinsi"].astype(str).str.strip()) for df in raw.values()]
    reference = province_sets[0]
    result = []
    for commodity, df in raw.items():
        provinces = set(df["Provinsi"].astype(str).str.strip())
        result.append({
            "Komoditas": commodity,
            "Jumlah Provinsi": len(provinces),
            "Sama dengan dataset pertama": provinces == reference,
            "Provinsi Berbeda": ", ".join(sorted(provinces.symmetric_difference(reference))),
        })
    result = pd.DataFrame(result)
    result.to_csv(OUTPUT_DIR / "02_konsistensi_provinsi.csv", index=False)
    return result


def plot_raw_distributions(raw):
    """EDA sederhana: distribusi rata-rata produksi per komoditas."""
    records = []
    for commodity, df in raw.items():
        year_cols = [c for c in df.columns if str(c).isdigit()]
        numeric = df[year_cols].apply(pd.to_numeric, errors="coerce")
        province_mean = numeric.mean(axis=1)
        for value in province_mean.dropna():
            records.append({"Komoditas": commodity, "Rata-rata Produksi": value})

    eda_df = pd.DataFrame(records)
    eda_df.to_csv(OUTPUT_DIR / "03_eda_rata_rata_produksi.csv", index=False)

    plt.figure(figsize=(12, 6))
    eda_df.boxplot(column="Rata-rata Produksi", by="Komoditas", grid=False, rot=35)
    plt.suptitle("")
    plt.title("Distribusi Rata-rata Produksi per Komoditas")
    plt.xlabel("Komoditas")
    plt.ylabel("Rata-rata Produksi")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_distribusi_komoditas.png", dpi=300, bbox_inches="tight")
    plt.close()


# ================================================================
# TAHAP 3 CRISP-DM - DATA PREPARATION
# ================================================================
def clean_numeric_columns(df):
    """Mengubah kolom tahun menjadi numerik."""
    df = df.copy()
    year_cols = [c for c in df.columns if str(c).isdigit()]
    for col in year_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Provinsi"] = df["Provinsi"].astype(str).str.strip()
    return df, year_cols


def handle_missing_values(df, year_cols):
    """Imputasi median per tahun jika ditemukan missing value."""
    df = df.copy()
    missing_before = int(df[year_cols].isna().sum().sum())

    for col in year_cols:
        median_value = df[col].median()
        if pd.notna(median_value):
            df[col] = df[col].fillna(median_value)

    missing_after = int(df[year_cols].isna().sum().sum())
    return df, missing_before, missing_after


def detect_outliers_iqr(df, year_cols):
    """Mendeteksi outlier per tahun berdasarkan IQR antarprovinsi."""
    records = []
    for year in year_cols:
        q1 = df[year].quantile(0.25)
        q3 = df[year].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[year] < lower) | (df[year] > upper)
        for idx in df.index[mask]:
            records.append({
                "Tahun": year,
                "Provinsi": df.loc[idx, "Provinsi"],
                "Nilai": df.loc[idx, year],
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Batas Bawah": lower,
                "Batas Atas": upper,
            })
    return pd.DataFrame(records)


def winsorize_iqr(df, year_cols):
    """Membatasi nilai ekstrem ke batas IQR; digunakan hanya jika diaktifkan."""
    df = df.copy()
    for year in year_cols:
        q1 = df[year].quantile(0.25)
        q3 = df[year].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[year] = df[year].clip(lower=lower, upper=upper)
    return df


def prepare_raw_data(raw):
    cleaned = {}
    outlier_records = []
    prep_summary = []

    for commodity, original_df in raw.items():
        df, year_cols = clean_numeric_columns(original_df)
        df, missing_before, missing_after = handle_missing_values(df, year_cols)

        outliers = detect_outliers_iqr(df, year_cols)
        if not outliers.empty:
            outliers.insert(0, "Komoditas", commodity)
            outlier_records.append(outliers)

        if HANDLE_OUTLIERS:
            if OUTLIER_METHOD == "winsorize":
                df = winsorize_iqr(df, year_cols)
            else:
                raise ValueError("OUTLIER_METHOD belum didukung.")

        cleaned[commodity] = (df, year_cols)
        prep_summary.append({
            "Komoditas": commodity,
            "Missing sebelum": missing_before,
            "Missing sesudah": missing_after,
            "Jumlah outlier IQR": len(outliers),
            "Outlier ditangani": HANDLE_OUTLIERS,
        })

        # Simpan data cleaned per komoditas
        df.to_csv(OUTPUT_DIR / f"cleaned_{commodity.lower().replace(' ', '_')}.csv", index=False)

    prep_summary = pd.DataFrame(prep_summary)
    prep_summary.to_csv(OUTPUT_DIR / "04_ringkasan_preprocessing.csv", index=False)

    if outlier_records:
        pd.concat(outlier_records, ignore_index=True).to_csv(
            OUTPUT_DIR / "05_deteksi_outlier_iqr.csv", index=False
        )
    else:
        pd.DataFrame(columns=["Komoditas", "Tahun", "Provinsi", "Nilai"]).to_csv(
            OUTPUT_DIR / "05_deteksi_outlier_iqr.csv", index=False
        )

    return cleaned


def build_clustering_matrix(cleaned):
    """
    Membentuk matriks akhir:
    baris = 7 komoditas
    kolom = 34 provinsi
    nilai = rata-rata produksi tahunan pada provinsi.
    """
    province_order = None
    rows = []

    for commodity, (df, year_cols) in cleaned.items():
        provinces = df["Provinsi"].tolist()
        if province_order is None:
            province_order = provinces
        elif set(provinces) != set(province_order):
            raise ValueError(f"Daftar provinsi untuk {commodity} tidak konsisten.")

        # Urutkan mengikuti daftar provinsi referensi.
        df = df.set_index("Provinsi").loc[province_order]
        province_means = df[year_cols].mean(axis=1)
        row = province_means.to_dict()
        row["Komoditas"] = commodity
        rows.append(row)

    matrix = pd.DataFrame(rows).set_index("Komoditas")
    matrix = matrix[province_order]
    matrix.to_csv(OUTPUT_DIR / "06_matriks_clustering_7x34.csv")
    return matrix


def scale_features(matrix):
    if not USE_MINMAX_SCALING:
        return matrix.copy(), None

    scaler = MinMaxScaler()
    scaled_array = scaler.fit_transform(matrix.values)
    scaled = pd.DataFrame(
        scaled_array,
        index=matrix.index,
        columns=matrix.columns,
    )
    scaled.to_csv(OUTPUT_DIR / "07_matriks_minmax_scaled.csv")
    return scaled, scaler


# ================================================================
# TAHAP 4 CRISP-DM - MODELING K-MEANS
# ================================================================
def run_kmeans_for_k_values(X, k_values):
    records = []
    models = {}

    for k in k_values:
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=N_INIT,
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
        )
        labels = model.fit_predict(X)

        sil = silhouette_score(X, labels) if k >= 2 and k < len(X) else np.nan
        records.append({
            "K": k,
            "Inertia_WCSS": model.inertia_,
            "Silhouette_Score": sil,
            "Iterasi": model.n_iter_,
        })
        models[k] = model

    metrics = pd.DataFrame(records)
    metrics.to_csv(OUTPUT_DIR / "08_evaluasi_semua_k.csv", index=False)
    return metrics, models


def plot_elbow(metrics):
    plt.figure(figsize=(8, 5))
    plt.plot(metrics["K"], metrics["Inertia_WCSS"], marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Jumlah Cluster (K)")
    plt.ylabel("WCSS / Inertia")
    plt.xticks(metrics["K"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "elbow_method.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_silhouette(metrics):
    plt.figure(figsize=(8, 5))
    plt.plot(metrics["K"], metrics["Silhouette_Score"], marker="o")
    plt.title("Silhouette Score pada Berbagai Nilai K")
    plt.xlabel("Jumlah Cluster (K)")
    plt.ylabel("Silhouette Score")
    plt.xticks(metrics["K"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "silhouette_score.png", dpi=300, bbox_inches="tight")
    plt.close()


def choose_best_k(metrics):
    """
    K utama dipilih berdasarkan Silhouette Score tertinggi.
    Elbow digunakan sebagai pembanding/konfirmasi secara visual.
    Keputusan akhir tetap perlu dilihat bersama konteks interpretasi cluster.
    """
    best_row = metrics.loc[metrics["Silhouette_Score"].idxmax()]
    return int(best_row["K"])


def fit_final_model(X, matrix, best_k):
    model = KMeans(
        n_clusters=best_k,
        init="k-means++",
        n_init=N_INIT,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
    )
    labels = model.fit_predict(X)

    result = matrix.copy()
    result["Cluster"] = labels + 1
    result = result.reset_index()
    result = result.rename(columns={"index": "Komoditas"})
    result.to_csv(OUTPUT_DIR / "09_hasil_clustering.csv", index=False)

    centroids = pd.DataFrame(
        model.cluster_centers_,
        columns=matrix.columns,
        index=[f"Cluster {i+1}" for i in range(best_k)],
    )
    centroids.to_csv(OUTPUT_DIR / "10_centroid_cluster_scaled.csv")

    return model, result, centroids


# ================================================================
# TAHAP 5 CRISP-DM - EVALUATION
# ================================================================
def evaluate_final_model(model, X, best_k):
    labels = model.labels_
    sil = silhouette_score(X, labels) if best_k >= 2 and best_k < len(X) else np.nan

    evaluation = pd.DataFrame([{
        "K_Final": best_k,
        "WCSS_Final": model.inertia_,
        "Silhouette_Final": sil,
        "Jumlah_Cluster": best_k,
        "Jumlah_Objek": len(X),
    }])
    evaluation.to_csv(OUTPUT_DIR / "11_evaluasi_model_final.csv", index=False)
    return evaluation


# ================================================================
# TAHAP 6 CRISP-DM - DEPLOYMENT / VISUALISASI & ANALISIS
# ================================================================
def visualize_cluster_profiles(result, matrix, scaled_matrix, model, best_k):
    # 1. PCA 2D untuk visualisasi posisi 7 komoditas.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(scaled_matrix.values)
    pca_df = pd.DataFrame(coords, columns=["PC1", "PC2"], index=scaled_matrix.index)
    pca_df["Cluster"] = result.set_index("Komoditas").loc[pca_df.index, "Cluster"]
    pca_df.to_csv(OUTPUT_DIR / "12_pca_visualisasi.csv")

    plt.figure(figsize=(9, 6))
    for cluster in sorted(pca_df["Cluster"].unique()):
        subset = pca_df[pca_df["Cluster"] == cluster]
        plt.scatter(subset["PC1"], subset["PC2"], label=f"Cluster {cluster}", s=80)
        for commodity, row in subset.iterrows():
            plt.annotate(commodity, (row["PC1"], row["PC2"]), xytext=(5, 5), textcoords="offset points")
    plt.title("Visualisasi Cluster Komoditas Menggunakan PCA")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "13_pca_cluster.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Profil cluster berdasarkan rata-rata fitur scaled.
    profile = scaled_matrix.copy()
    profile["Cluster"] = result.set_index("Komoditas").loc[profile.index, "Cluster"]
    profile_mean = profile.groupby("Cluster").mean()
    profile_mean.to_csv(OUTPUT_DIR / "14_profil_cluster_scaled.csv")

    # 3. Grafik profil cluster menggunakan rata-rata seluruh provinsi.
    overall_profile = profile_mean.mean(axis=1)
    plt.figure(figsize=(9, 5))
    plt.bar(overall_profile.index.astype(str), overall_profile.values)
    plt.title("Profil Rata-rata Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Rata-rata Nilai Fitur (Min-Max)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "15_profil_rata_rata_cluster.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Heatmap sederhana tanpa seaborn.
    plt.figure(figsize=(15, 5))
    plt.imshow(scaled_matrix.values, aspect="auto", interpolation="nearest")
    plt.colorbar(label="Nilai Min-Max")
    plt.yticks(range(len(scaled_matrix.index)), scaled_matrix.index)
    plt.xticks(range(len(scaled_matrix.columns)), scaled_matrix.columns, rotation=70, ha="right")
    plt.title("Heatmap Karakteristik Produksi Komoditas per Provinsi")
    plt.xlabel("Provinsi")
    plt.ylabel("Komoditas")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "16_heatmap_komoditas_provinsi.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_interpretation_table(result, matrix):
    rows = []
    for _, row in result.iterrows():
        commodity = row["Komoditas"]
        values = matrix.loc[commodity]
        rows.append({
            "Komoditas": commodity,
            "Cluster": int(row["Cluster"]),
            "Rata-rata seluruh provinsi": values.mean(),
            "Produksi minimum antarprovinsi": values.min(),
            "Produksi maksimum antarprovinsi": values.max(),
            "Provinsi produksi tertinggi": values.idxmax(),
            "Provinsi produksi terendah": values.idxmin(),
        })

    interpretation = pd.DataFrame(rows).sort_values(["Cluster", "Komoditas"])
    interpretation.to_csv(OUTPUT_DIR / "17_tabel_interpretasi_cluster.csv", index=False)
    return interpretation


# ================================================================
# MAIN PIPELINE
# ================================================================
def main():
    prepare_directories()

    # Tahap awal: Pengumpulan Data
    print_header("TAHAP AWAL - PENGUMPULAN DATA")
    info = business_domain_understanding()
    print("Tujuan:", info["tujuan"])
    extract_dataset()

    # Tahap 1 CRISP-DM: Business / Domain Understanding
    print_header("TAHAP 1 CRISP-DM - BUSINESS / DOMAIN UNDERSTANDING")
    for key, value in info.items():
        print(f"{key}: {value}")

    # Tahap 2 CRISP-DM: Data Understanding
    print_header("TAHAP 2 CRISP-DM - DATA UNDERSTANDING")
    raw = load_raw_data()
    summary = data_summary(raw)
    consistency = check_province_consistency(raw)
    plot_raw_distributions(raw)
    print(summary.to_string(index=False))
    print("\nKonsistensi provinsi:")
    print(consistency.to_string(index=False))

    # Tahap 3 CRISP-DM: Data Preparation
    print_header("TAHAP 3 CRISP-DM - DATA PREPARATION")
    cleaned = prepare_raw_data(raw)
    matrix = build_clustering_matrix(cleaned)
    scaled_matrix, scaler = scale_features(matrix)
    print("Matriks clustering:", matrix.shape)
    print("(Baris = komoditas, kolom = provinsi)")
    print(matrix.round(2))

    # Tahap 4 CRISP-DM: Modeling
    print_header("TAHAP 4 CRISP-DM - MODELING (K-MEANS)")
    k_values = list(range(K_MIN, K_MAX + 1))
    metrics, models = run_kmeans_for_k_values(scaled_matrix.values, k_values)
    plot_elbow(metrics)
    plot_silhouette(metrics)
    print(metrics.round(4).to_string(index=False))

    # Tahap 5 CRISP-DM: Evaluation
    print_header("TAHAP 5 CRISP-DM - EVALUATION")
    best_k = choose_best_k(metrics)
    print(f"K terbaik berdasarkan Silhouette Score tertinggi: {best_k}")
    print("Catatan: keputusan final sebaiknya dikonfirmasi dengan grafik Elbow dan interpretasi cluster.")

    final_model, result, centroids = fit_final_model(
        scaled_matrix.values, matrix, best_k
    )
    evaluation = evaluate_final_model(final_model, scaled_matrix.values, best_k)
    print(evaluation.round(4).to_string(index=False))

    # Tahap 6 CRISP-DM: Deployment / Visualisasi & Analisis
    print_header("TAHAP 6 CRISP-DM - DEPLOYMENT (VISUALISASI & ANALISIS)")
    visualize_cluster_profiles(result, matrix, scaled_matrix, final_model, best_k)
    interpretation = make_interpretation_table(result, matrix)
    print("\nHasil clustering:")
    print(result[["Komoditas", "Cluster"]].sort_values("Cluster").to_string(index=False))
    print("\nTabel interpretasi:")
    print(interpretation.round(2).to_string(index=False))

    print_header("SELESAI")
    print(f"Semua hasil tersimpan di: {OUTPUT_DIR}")
    print("File utama:")
    print("- 01_ringkasan_dataset.csv")
    print("- 06_matriks_clustering_7x34.csv")
    print("- 07_matriks_minmax_scaled.csv")
    print("- 08_evaluasi_semua_k.csv")
    print("- 09_hasil_clustering.csv")
    print("- 11_evaluasi_model_final.csv")
    print("- 17_tabel_interpretasi_cluster.csv")
    print("- elbow_method.png")
    print("- silhouette_score.png")
    print("- 13_pca_cluster.png")
    print("- 15_profil_rata_rata_cluster.png")
    print("- 16_heatmap_komoditas_provinsi.png")


if __name__ == "__main__":
    main()
