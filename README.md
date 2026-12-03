# IF3070_G25_bottom_text
 
Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027 (Supervised Learning), Kelas 02, Kelompok 25 `bottom_text`.
 
Repository ini berisi implementasi from scratch (NumPy) untuk KNN, Naive Bayes, Decision Tree Learning (C4.5), dan Linear Regression, beserta eksperimen, hasil, dan laporan. scikit-learn dipakai hanya sebagai pembanding.
 
## Anggota dan pembagian tugas
 
| Nama | NIM | Bagian |
|---|---|---|
| Fawwaz Aydin Mustofa | 18222109 | Decision Tree Learning (C4.5) |
| Padmanabha Adyaksa Setyanto | 18222142 | Linear Regression |
| Ghaisan Nufail | 18224090 | Preprocessing klasifikasi, KNN, Naive Bayes |
| Zafran Abqary Faisal | 18225084 | Notebook preprocessing umum (dataset processing dan data cleaning) |
 
## Ringkasan hasil
 
| Task | Model | Metrik | Hasil |
|---|---|---|---|
| Klasifikasi (phishing) | KNN (k = 25, Manhattan, voting berbobot) | ROC AUC, 5-fold CV | 0,9865 |
| Klasifikasi (phishing) | Naive Bayes (30 bin frekuensi sama, Laplace) | ROC AUC, 5-fold CV | 0,9673 |
| Klasifikasi (phishing) | DTL C4.5 (`min_samples_leaf` = 40) | ROC AUC, validasi 20% | 0,965 |
| Regresi (rating pemain) | Linear Regression OLS | RMSE validasi / skor Kaggle | 1,703 / 1,67789 |
 
Skor Kaggle klasifikasi: isi sebelum dikumpulkan. Angka KNN dan Naive Bayes di atas berasal dari cross-validation lokal pada `Preprocessor` milik bagian KNN/NB, bukan dari notebook preprocessing umum.
 
## Struktur repository
 
```
.
├── README.md
├── requirements.txt
├── regression.ipynb               # eksperimen dan submisi Linear Regression
├── notebooks/
│   └── Bagian_Preprocessing_KNN_NB.ipynb
├── src/
│   ├── data_processing.py         # Preprocessor (fit/transform), load_split, laporan kualitas data
│   ├── discretizer.py             # Discretizer untuk Naive Bayes
│   ├── pca.py                     # PCA berbasis SVD
│   ├── knn.py                     # KNN from scratch
│   ├── naive_bayes.py             # Naive Bayes kategorikal from scratch
│   ├── metrics.py                 # ROC AUC, log-loss, confusion matrix, biaya
│   ├── utils.py                   # pembagian data, k-fold, utilitas umum
│   ├── DTL.py                     # DecisionTreeC45
│   ├── dtl.ipynb                  # eksperimen DTL
│   ├── regression.py              # preprocessing dan gradient descent regresi
│   ├── pipeline.py                # pipeline regresi
│   ├── data_prepocessing.ipynb    # notebook preprocessing umum kelompok
│   ├── execute_notebook.py, check_environment.py
│   └── test_regression.py, test_plot_labels.py
├── output/
│   ├── classification/            # tabel eksperimen dan submisi KNN, Naive Bayes
│   ├── part_preprocessing_knn_nb/ # grafik k-sweep, ROC, model Naive Bayes (.npz), submisi
│   ├── bonus/                     # graf Naive Bayes
│   ├── dtl_*.csv, dtl_*.png, dtl_*.pkl, submission_dtl.csv   # hasil DTL
│   └── scratch_*, sklearn_*, submission.csv, metrics.json    # hasil regresi
└── docs/
    └── IF3070_G25_bottom_text.pdf # laporan akhir kelompok
```
 
## Persiapan
 
Gunakan Python 3.11.
 
```sh
python3.11 -m venv .venv
. .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```
 
Dataset tidak disertakan di repository. Letakkan berkas kompetisi sesuai bagian yang dijalankan (lihat tabel).
 
| Bagian | Lokasi data |
|---|---|
| Preprocessing, KNN, Naive Bayes | `data/IF3070-C/` berisi `train.csv`, `test.csv`, `sample_submission.csv` |
| DTL | `train.csv` dan `test.csv` di root repository |
| Regresi | berkas ZIP kompetisi, path lewat variabel `IF3070_DATA` |
 
## Cara menjalankan
 
### Preprocessing, KNN, dan Naive Bayes
 
1. Letakkan data klasifikasi di `data/IF3070-C/`.
2. Jalankan `notebooks/Bagian_Preprocessing_KNN_NB.ipynb` dengan Run All dari awal.
3. Notebook menulis `submission_KNN.csv` dan `submission_NaiveBayes.csv` dan membandingkannya dengan berkas acuan di `output/classification/`. Hasilnya harus identik.
 
Konfigurasi akhir KNN: k = 25, jarak Manhattan, voting berbobot 1/jarak, `log1p`, bobot fitur dari korelasi dengan target. Naive Bayes: diskretisasi 30 bin berfrekuensi sama, smoothing Laplace.
 
### Decision Tree Learning
 
1. Letakkan `train.csv` dan `test.csv` di root repository.
2. Buka `src/dtl.ipynb`, lalu jalankan semua sel (Run All).
3. Hasil tersimpan di `output/`: `dtl_comparison.csv`, `dtl_tuning.csv`, `dtl_roc_curve.png`, `dtl_confusion_matrix.png`, `dtl_metrics_bar.png`, `dtl_c45.pkl`, `dtl_final.pkl`.
 
Parameter final: `DecisionTreeC45(prune=None, min_samples_leaf=40, random_state=42)`.
 
### Linear Regression
 
```sh
python src/test_regression.py
python src/test_plot_labels.py
export IF3070_DATA=/path/to/regression.zip
export IF3070_OUTPUT=output
python src/execute_notebook.py regression.ipynb
```
 
Perintah terakhir melatih ulang pipeline dan memperbarui keluaran notebook. Alternatifnya, jalankan pipeline langsung:
 
```sh
python src/pipeline.py --data "$IF3070_DATA" --out "$IF3070_OUTPUT"
```
 
## Hasil dan laporan
 
Hasil tersimpan di `output/`. Laporan akhir kelompok ada di `docs/IF3070_G25_bottom_text.pdf`.
 
## Catatan
 
- Seluruh model utama ditulis dengan NumPy. scikit-learn hanya untuk perbandingan, dan SciPy hanya untuk uji pembanding.
- Pipeline preprocessing KNN dan Naive Bayes (`src/data_processing.py`) berbeda dari notebook preprocessing umum (`src/data_prepocessing.ipynb`). Perbedaannya dijelaskan di laporan, pada subbagian "Perbandingan dengan Notebook Preprocessing Kelompok".
- Berkas pickle dan `.npz` hanya boleh dimuat dari sumber tepercaya dengan versi library yang kompatibel.
- Penggunaan notebook interaktif membutuhkan Jupyter atau IPython.
- Deklarasi penggunaan AI ada pada lampiran laporan.
 
## Versi library
 
Python 3.11, numpy 1.26, pandas 2.x, matplotlib 3.8 atau lebih baru, scikit-learn 1.3 atau lebih baru. Versi lengkap ada di `requirements.txt` dan `output/environment.json`.
 
