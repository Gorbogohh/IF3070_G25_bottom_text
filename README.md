# IF3070_G25_bottom_text

## Decision Tree Learning (C4.5)
Implementasi from scratch ada di `src/DTL.py` (kelas `DecisionTreeC45`).
Eksperimen dan perbandingan dengan scikit-learn ada di `src/dtl.ipynb`.

### Cara menjalankan
1. Install library: `pip install numpy pandas scikit-learn matplotlib ipykernel`
2. Letakkan `train.csv` dan `test.csv` di root repository.
3. Buka `src/dtl.ipynb`, lalu jalankan semua sel (Run All).
4. Hasil tersimpan di folder `output/`:
   - `dtl_comparison.csv`: perbandingan dengan scikit-learn
   - `dtl_tuning.csv`: hasil tuning dengan 5-fold cross-validation
   - `dtl_roc_curve.png`, `dtl_confusion_matrix.png`, `dtl_metrics_bar.png`
   - `dtl_c45.pkl`, `dtl_final.pkl`: model tersimpan

### Parameter final
`DecisionTreeC45(prune=None, min_samples_leaf=40, random_state=42)`

### Versi library
Python 3.11.0, numpy 1.26.4, pandas 3.0.1, scikit-learn 1.3.2, matplotlib 3.10.6

# IF3070 Regression

## Setup

Run from the repository root with Python 3.11:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The dataset is not included. Obtain the supplied competition ZIP containing `train.csv`, `test.csv`, and `sample_submission.csv`.

## Run

```sh
python src/test_regression.py
python src/test_plot_labels.py
export IF3070_DATA=/path/to/regression.zip
export IF3070_OUTPUT=output
python src/execute_notebook.py regression.ipynb
```

The notebook command retrains the pipeline and updates notebook outputs. Alternatively, run the pipeline directly:

```sh
python src/pipeline.py --data "$IF3070_DATA" --out "$IF3070_OUTPUT"
```

Saved results are in `output/`; the report is `docs/report.pdf` (`docs/report.md` source). Load pickle artifacts only from a trusted source with compatible dependency versions. Interactive notebook use additionally requires Jupyter/IPython.
