import numpy as np
import pandas as pd
import pytest

from oncoresponse.data import gdsc2


@pytest.fixture
def gdsc2_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Drug_ID": ["Drug A", "Drug B"],
            "Drug": ["CCO", "CCN"],
            "Cell Line_ID": ["Cell A", "Cell B"],
            "Cell Line": [np.array([1.0, 2.0]), np.array([3.0, 4.0])],
            "Y": [0.25, 1.5],
        }
    )


def test_load_gdsc2_returns_complete_dataframe(monkeypatch, tmp_path, gdsc2_frame):
    calls = {}

    class StubDrugRes:
        def __init__(self, *, name, path):
            calls.update(name=name, path=path)

        def get_data(self):
            calls["get_data"] = True
            return gdsc2_frame

    monkeypatch.setattr(gdsc2, "DrugRes", StubDrugRes)

    result = gdsc2.load_gdsc2(tmp_path)

    assert result is gdsc2_frame
    assert isinstance(result, pd.DataFrame)
    assert calls == {"name": "GDSC2", "path": str(tmp_path), "get_data": True}


def test_load_gdsc2_gene_symbols_preserves_tdc_order(monkeypatch, tmp_path):
    expected = np.array(["TP53", "KRAS"], dtype=object)

    class StubDrugRes:
        def __init__(self, *, name, path):
            assert name == "GDSC2"
            assert path == str(tmp_path)

        def get_gene_symbols(self):
            return expected

    monkeypatch.setattr(gdsc2, "DrugRes", StubDrugRes)

    result = gdsc2.load_gdsc2_gene_symbols(tmp_path)

    assert result is expected


def test_validate_gdsc2_accepts_core_invariants(gdsc2_frame):
    gdsc2.validate_gdsc2(gdsc2_frame)
    assert not gdsc2_frame.empty
    assert set(gdsc2.CORE_COLUMNS).issubset(gdsc2_frame.columns)
    assert pd.api.types.is_numeric_dtype(gdsc2_frame[gdsc2.RESPONSE_COLUMN])


def test_validate_gdsc2_rejects_missing_core_column(gdsc2_frame):
    with pytest.raises(ValueError, match="missing required columns"):
        gdsc2.validate_gdsc2(gdsc2_frame.drop(columns=[gdsc2.SMILES_COLUMN]))


def test_validate_gdsc2_rejects_nonnumeric_response(gdsc2_frame):
    frame = gdsc2_frame.assign(Y=["low", "high"])

    with pytest.raises(TypeError, match="must be numeric"):
        gdsc2.validate_gdsc2(frame)


@pytest.mark.parametrize("column", [gdsc2.CELL_LINE_ID_COLUMN, gdsc2.DRUG_ID_COLUMN])
def test_validate_gdsc2_rejects_entirely_null_identifier(gdsc2_frame, column):
    frame = gdsc2_frame.copy()
    frame[column] = None

    with pytest.raises(ValueError, match="entirely null"):
        gdsc2.validate_gdsc2(frame)
