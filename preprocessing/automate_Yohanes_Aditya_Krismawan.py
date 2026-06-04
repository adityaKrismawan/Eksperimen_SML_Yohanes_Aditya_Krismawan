import argparse
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "Salary_Data.csv"
OUTPUT_PATH = ROOT_DIR / "preprocessing" / "Salary_Data_Preprocess.csv"


def preprocess_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Melakukan preprocessing pada DataFrame data gaji.

    Langkah-langkah preprocessing meliputi:
    1. Menghapus data duplikat.
    2. Menangani nilai yang hilang (menghapus baris).
    3. Standardisasi kolom 'Education Level'.
    4. Penanganan 'Job Title' (menggabungkan job title yang jarang ke 'Other').
    5. Encoding Data Kategorikal (One-Hot Encoding).
    6. Scaling Fitur Numerik (StandardScaler).

    Args:
        df_raw (pd.DataFrame): DataFrame mentah yang belum diproses.

    Returns:
        pd.DataFrame: DataFrame yang telah diproses, siap untuk pemodelan.
    """

    df_processed = df_raw.copy()

    # 1. Menghapus data duplikat
    df_processed.drop_duplicates(inplace=True)

    # 2. Menangani nilai yang hilang (dropping rows with any missing values)
    df_processed.dropna(inplace=True)

    # 3. Standardisasi kolom 'Education Level'
    df_processed['Education Level'] = df_processed['Education Level'].str.lower()
    education_mapping = {
        "bachelor's degree": "bachelor's",
        "master's degree": "master's",
        "phd": "phd"
    }
    df_processed['Education Level'] = df_processed['Education Level'].replace(education_mapping)

    # 4. Penanganan 'Job Title' (menggabungkan job title yang jarang ke 'Other')
    top_n_job_titles = 20  # Sama seperti di EDA
    job_title_counts = df_processed['Job Title'].value_counts()
    top_job_titles = job_title_counts.head(top_n_job_titles).index
    df_processed['Job Title'] = df_processed['Job Title'].apply(lambda x: x if x in top_job_titles else 'Other')

    # 5. Encoding Data Kategorikal (One-Hot Encoding)
    # Kolom kategorikal yang akan di-encode: 'Gender', 'Education Level', 'Job Title'
    df_processed = pd.get_dummies(df_processed, columns=['Gender', 'Education Level', 'Job Title'], drop_first=True)

    # 6. Scaling Fitur Numerik (StandardScaler)
    # Identifikasi kolom numerik yang perlu di-scale (selain kolom hasil encoding dan Salary)
    # Pastikan 'Salary' tidak ikut di-scale jika itu adalah target
    numeric_features = ['Age', 'Years of Experience']
    
    # Kolom 'Salary' bisa saja tidak ada jika fungsi ini digunakan untuk data inferensi tanpa target
    if 'Salary' in df_processed.columns:
        features_to_scale = [col for col in numeric_features if col in df_processed.columns and col != 'Salary']
    else:
        features_to_scale = [col for col in numeric_features if col in df_processed.columns]

    if features_to_scale:
        scaler = StandardScaler()
        df_processed[features_to_scale] = scaler.fit_transform(df_processed[features_to_scale])

    return df_processed

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Salary dataset preprocessing automation")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Path to the raw CSV file")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="Path to save the processed CSV")
    args = parser.parse_args()

    input_path = args.input if args.input.is_absolute() else (ROOT_DIR / args.input)
    output_path = args.output if args.output.is_absolute() else (ROOT_DIR / args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset raw tidak ditemukan: {input_path}")

    df_raw = pd.read_csv(input_path)
    df_processed = preprocess_data(df_raw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_processed.to_csv(output_path, index=False)

    print(f"Dataset mentah: {df_raw.shape[0]} baris, {df_raw.shape[1]} kolom")
    print(f"Dataset hasil preprocessing: {df_processed.shape[0]} baris, {df_processed.shape[1]} kolom")
    print(f"Dataset siap dilatih disimpan ke: {output_path}")


if __name__ == "__main__":
    main()
