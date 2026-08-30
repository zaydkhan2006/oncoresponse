# OncoResponse

OncoResponse is a computational oncology project for predicting cancer-cell-line drug sensitivity from molecular cancer features and drug chemistry.

The project emphasizes leakage-safe validation, uncertainty-aware predictions, and reproducible scientific software. Development will proceed incrementally, beginning with careful data ingestion and auditing before any modeling work.

## Project structure

- `data/raw/`: untouched source data
- `data/interim/`: intermediate transformations
- `data/processed/`: cleaned, modeling-ready datasets
- `notebooks/`: exploration and scientific experimentation
- `src/oncoresponse/`: reusable production implementation after validation
- `tests/`: automated integrity and software tests
- `configs/`: reproducible experiment and model configuration
- `reports/figures/`: final scientific figures and outputs
