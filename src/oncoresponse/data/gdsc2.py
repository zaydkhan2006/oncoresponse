"""Load the complete, unsplit GDSC2 drug-response dataset from TDC."""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from tdc.multi_pred import DrugRes

DRUG_ID_COLUMN = "Drug_ID"
SMILES_COLUMN = "Drug"
CELL_LINE_ID_COLUMN = "Cell Line_ID"
EXPRESSION_COLUMN = "Cell Line"
RESPONSE_COLUMN = "Y"

CORE_COLUMNS = (
    DRUG_ID_COLUMN,
    SMILES_COLUMN,
    CELL_LINE_ID_COLUMN,
    EXPRESSION_COLUMN,
    RESPONSE_COLUMN,
)


def validate_gdsc2(frame: pd.DataFrame) -> None:
    """Check stable structural invariants without changing the source data."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("GDSC2 must be returned as a pandas DataFrame")
    if frame.empty:
        raise ValueError("GDSC2 is empty")

    missing_columns = [column for column in CORE_COLUMNS if column not in frame]
    if missing_columns:
        raise ValueError(f"GDSC2 is missing required columns: {missing_columns}")

    if not is_numeric_dtype(frame[RESPONSE_COLUMN]):
        raise TypeError("GDSC2 response column 'Y' must be numeric")

    for column in (CELL_LINE_ID_COLUMN, DRUG_ID_COLUMN):
        if frame[column].isna().all():
            raise ValueError(f"GDSC2 identifier column {column!r} is entirely null")


def load_gdsc2(cache_dir: str | Path = "data/raw/tdc") -> pd.DataFrame:
    """Return TDC's complete GDSC2 DataFrame without splitting or filtering it."""
    dataset = DrugRes(name="GDSC2", path=str(cache_dir))
    frame = dataset.get_data()
    validate_gdsc2(frame)
    return frame


def load_gdsc2_gene_symbols(cache_dir: str | Path = "data/raw/tdc") -> np.ndarray:
    """Return TDC's gene symbols in expression-vector feature order."""
    dataset = DrugRes(name="GDSC2", path=str(cache_dir))
    return dataset.get_gene_symbols()
