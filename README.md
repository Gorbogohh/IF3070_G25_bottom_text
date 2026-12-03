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
