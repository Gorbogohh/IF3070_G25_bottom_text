# IF3070 — Laporan Regresi Independen

Cover: nama kelompok, nomor kelompok, nama/NIM anggota, kontribusi, dan template resmi BELUM DIBERIKAN. Bukan submission tim lengkap.

## Persoalan dan data
Prediksi rating pemain sepak bola: 12883 train, 5522 test, 45 numerik + 3 kategorikal. Hanya arsip kompetisi yang diberikan. Target sample bukan label. Audit tidak menemukan duplikat tepat; nilai hilang ditangani, tidak ada penghapusan baris. Dictionary domain dan hierarki pemain belum tersedia.

## Implementasi dan matematika
Preprocess.fit mempelajari median, mean, simpangan baku populasi, dan vocabulary pada train fold. transform memakai state itu untuk validasi/test; kategori hilang memakai token, kategori baru all-zero, level pertama referensi. id/target bukan fitur. Semua 48 predictor dipertahankan; PCA tidak wajib dan tidak diperlukan pada baseline ini. Tidak ada penggabungan train-test.
Scratch.fit memakai NumPy batch GD: grad_w=X.T r/n, grad_b=mean(r). Perhitungan Gram adalah gradien batch yang sama, bukan normal-equation fitting. Centering menyelesaikan bias tanpa penalti. Step=1/lambda_max(Gram+lambda I). OLS J=MSE/2; L2 J=MSE/2+lambda||w||²/2; L1 J=MSE/2+lambda||w||1. Ridge alpha=n*lambda, Lasso alpha=lambda. L1 basic subgradient disediakan; hasil perbandingan menggunakan proximal soft-threshold, dinyatakan terpisah dari subgradient dasar.
Scratch.save/load JSON menyimpan bobot, bias, konfigurasi dan history. Preprocess.save/load menyimpan schema dan statistik. Comparator sklearn memakai pickle (hanya muat artifact terpercaya). pipeline.run menggunakan matriks identik untuk enam model, menyimpan prediksi validasi dan memeriksa save/load bit-exact. src/test_regression.py adalah entrypoint 12 checks analitik/gradient/preprocessing/serialization.

## Validasi dan hasil
Split seed3070: 10306 train / 2577 validation, 68 encoded features. Satu holdout, bukan CV. Grid lambda .001,.01,.1 untuk tiap penalty, dipilih RMSE validasi; tidak menyentuh label test.
| Model | MAE | RMSE | R2 | detik fit | konvergen |
|---|---:|---:|---:|---:|---|
| scratch_ols | 1.340383650 | 1.702925332 | 0.940840484 | 8.0017 | True |
| sklearn_ols | 1.340383641 | 1.702925317 | 0.940840485 | 0.0454 | solver sklearn; warnings=[] |
| scratch_l2 | 1.340627084 | 1.703227923 | 0.940819459 | 1.7458 | True |
| sklearn_l2 | 1.340627076 | 1.703227913 | 0.940819459 | 0.0157 | solver sklearn; warnings=[] |
| scratch_l1 | 1.341051598 | 1.703466190 | 0.940802900 | 0.9087 | True |
| sklearn_l1 | 1.341051595 | 1.703466187 | 0.940802900 | 0.9466 | solver sklearn; warnings=[] |

Pilihan final: sklearn_ols, lambda=0.0; refit semua train. Selisih maksimum prediksi validasi scratch/library: {"ols": 3.544467115546013e-05, "l2": 7.567477439351933e-06, "l1": 2.053175222727077e-06}.
Semua model scratch terpilih mencapai stationarity <1e-8. OLS butuh 700431 iterasi, L2 149557, L1 proximal 55282. Run awal 100000 iterasi belum konvergen (OLS 2.49e-5,L2 2.05e-7); cap dinaikkan eksplisit, bukan menyembunyikan defect. Tidak ada warning library pada run final.

## Visualisasi
output/*_actual.svg menunjukkan seluruh 2577 titik validasi dengan garis identitas; *_residual.svg memakai actual-predicted dan garis nol; *_loss.svg adalah objective training terhadap iterasi batch (sampling setiap100 iterasi, tidak smoothing). learning_curve.svg memakai subset train25/50/100% dengan preprocessing difit ulang tiap subset dan validation tetap. Tidak ada CI atau klaim uji statistik. Tabel sumber: validation_predictions.csv dan *_history.json/learning_curve.json. Grafik utama juga disertakan di PDF.

## Kesimpulan dan keterbatasan
OLS menang tipis; regularisasi tidak membantu pada holdout ini. Selisih skor kecil, tidak membuktikan keunggulan universal. Holdout tunggal bisa optimistis karena dipakai seleksi; belum ada nested-CV/entity-aware split dan ground truth test tidak tersedia. Feature provenance/domain invalid sentinel belum terverifikasi. Tidak membulatkan atau clipping prediksi. Notebook dijalankan aktual top-to-bottom dengan executor stdlib fresh namespace, stdout dan SVG asli disimpan. Dua rerun terpisah dibandingkan; waktu fit memang berbeda dan tidak dipaksa identik.

## Kaggle dan metadata tersisa
Kompetisi regresi t2-if3070-r-2026-2027 diverifikasi read-only pada daftar file. API daftar submission HTTP403. Intended identity/team klien belum terbukti cocok dengan akun personal yang diperiksa. TIDAK ada join/accept rules/team creation/upload. Score Kaggle tidak tersedia. Buka https://www.kaggle.com/competitions/t2-if3070-r-2026-2027 menggunakan akun klien yang benar, cek tim/rules, unggah output/submission.csv, simpan ID/status/score. Ini langkah manual pending, bukan klaim submission.
Nama kelompok/NIM/pembagian kontribusi/template resmi dan publikasi repo tetap pending pengguna; tidak diinventarisasi palsu.

## Referensi
Spesifikasi Tubes PDF visible p1-4 dan DATA-AUDIT/DATA-STATS yang diberikan; https://scikit-learn.org/stable/modules/linear_model.html; NumPy documentation; Scientific Agent Skills (scikit-learn dan scientific-visualization), arXiv:2609.00065.

## Lampiran cuplikan source code
Cuplikan berikut berasal dari src/regression.py dan src/pipeline.py di paket ini; source lengkap ada pada folder src.

class Preprocess:
    def fit(self, rows):
        self.numeric = [k for k in rows[0] if k not in CATS + ['id', 'target']]
        x = np.array([[number(r[k]) for k in self.numeric] for r in rows])
        self.median = np.nanmedian(x, axis=0)
        if not np.isfinite(self.median).all():
            raise ValueError('All-missing numeric column')
        x = np.where(np.isnan(x), self.median, x)
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1
        self.levels = {k: sorted({self.category(r[k]) for r in rows}) for k in CATS}
        self.features = self.numeric + [k + '=' + v for k in CATS for v in self.levels[k][1:]]
        return self

    @staticmethod

class Scratch:
    """OLS/L2 batch GD; L1 supports basic subgradient GD and proximal GD.

    J = mean(residual**2)/2 + lambda*||w||²/2 (L2),
    or lambda*||w||_1 (L1). Intercept is never penalized.
    Gram products exactly equal full-batch data gradients, avoiding repeated
    passes over X. Centering analytically minimizes the unpenalized intercept.
    """
    def __init__(self, penalty='ols', lam=0., algorithm='proximal', max_iter=1000000, tol=1e-8):
        self.penalty, self.lam, self.algorithm = penalty, lam, algorithm
        self.max_iter, self.tol = max_iter, tol

    def fit(self, X, y):
        if self.penalty not in ['ols', 'l1', 'l2'] or self.lam < 0:
            raise ValueError('Invalid penalty')
        if not np.isfinite(X).all() or not np.isfinite(y).all():

Prediksi final dan verifikasi serialisasi (src/pipeline.py):
    label,kind=chosen['model'].split('_'); lam=chosen['lam']
    final=Scratch(kind,lam) if label=='scratch' else LinearRegression(n_jobs=1) if kind=='ols' else Ridge(alpha=len(train)*lam,solver='cholesky') if kind=='l2' else Lasso(alpha=lam,tol=1e-9,max_iter=100000)
    final.fit(A,y); pred=final.predict(T)
    assert np.isfinite(pred).all()
    finalprep.save(out/'preprocessing.json')
    if label=='scratch': final.save(out/'final_model.json'); reloaded=Scratch.load(out/'final_model.json')
    else:
        (out/'final_model.pkl').write_bytes(pickle.dumps(final)); reloaded=pickle.loads((out/'final_model.pkl').read_bytes())
    assert np.array_equal(pred,reloaded.predict(Preprocess.load(out/'preprocessing.json').transform(test)))
    with (out/'submission.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['id','target']); w.writerows((r['id'],format(float(p),'.17g')) for r,p in zip(sample,pred))
    check=list(csv.DictReader((out/'submission.csv').open()))
    assert len(check)==5522 and [r['id'] for r in check]==[r['id'] for r in sample]
    dump(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,threads=1))
    dump(out/'provenance.json',dict(data_sha256=digest(data),submission_sha256=digest(out/'submission.csv'),final_save_load_exact=True,rows=len(check),header=['id','target']))