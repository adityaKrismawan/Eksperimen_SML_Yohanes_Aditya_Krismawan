import pandas as pd
from sklearn.preprocessing import StandardScaler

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

# Contoh penggunaan (ini hanya akan berjalan jika script dieksekusi secara langsung)
if __name__ == "__main__":
    # Anda perlu mengganti ini dengan jalur ke file CSV mentah Anda
    # atau memuat data secara manual di sini
    try:
        df_raw_example = pd.read_csv('/content/Salary_Data.csv')
        print("\n--- Contoh Penggunaan automate_Nama-siswa.py ---")
        print(f"Ukuran dataset mentah: {df_raw_example.shape}")

        df_preprocessed_example = preprocess_data(df_raw_example)

        print(f"Ukuran dataset setelah preprocessing: {df_preprocessed_example.shape}")
        print("5 baris pertama dari data yang diproses:")
        print(df_preprocessed_example.head())

        # Memisahkan X dan y dari df_preprocessed_example jika diperlukan untuk model training
        if 'Salary' in df_preprocessed_example.columns:
            X_example = df_preprocessed_example.drop('Salary', axis=1)
            y_example = df_preprocessed_example['Salary']
            print("\n5 baris pertama X (fitur) setelah dipisahkan:")
            print(X_example.head())
            print("\n5 baris pertama y (target) setelah dipisahkan:")
            print(y_example.head())
        else:
            print("\nKolom 'Salary' tidak ditemukan di data yang diproses (mungkin data inferensi).")

        df_preprocessed_example.to_csv('Salary_Data_Preprocess_Automated.csv', index=False)
        print("\nDataset hasil preprocessing dari otomatisasi telah disimpan ke 'Salary_Data_Preprocess_Automated.csv'")

    except FileNotFoundError:
        print("Pastikan file 'Salary_Data.csv' tersedia di '/content/' untuk menjalankan contoh.")
    except Exception as e:
        print(f"Terjadi kesalahan saat menjalankan contoh: {e}")
