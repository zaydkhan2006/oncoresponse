import numpy as np
import pandas as pd
import pytest

from oncoresponse.data.metadata import (
    build_interim_tables,
    match_gdsc2_source_responses,
)


@pytest.fixture
def source_inputs():
    expression_a = np.array([1.0, 2.0])
    expression_b = np.array([3.0, 4.0])
    gdsc2 = pd.DataFrame(
        {
            "Drug_ID": ["Drug A", "Uprosertib", "Uprosertib", "Drug A"],
            "Drug": ["CCO", "CCN", "CCN", "CCO"],
            "Cell Line_ID": ["Cell A", "Cell A", "Cell A", "Cell B"],
            "Cell Line": [expression_a, expression_a, expression_a, expression_b],
            "Y": [0.5, 1.0, 2.0, 0.75],
        }
    )

    fitted = pd.DataFrame(
        {
            "DATASET": ["GDSC2"] * 4,
            "NLME_RESULT_ID": [282] * 4,
            "NLME_CURVE_ID": [10, 11, 12, 13],
            "COSMIC_ID": [101, 101, 101, 102],
            "CELL_LINE_NAME": ["Cell A", "Cell A", "Cell A", "Cell B"],
            "SANGER_MODEL_ID": ["SIDM1", "SIDM1", "SIDM1", "SIDM2"],
            "TCGA_DESC": ["BRCA", "BRCA", "BRCA", "LUAD"],
            "DRUG_ID": [100, 1553, 2106, 100],
            "DRUG_NAME": ["Drug A", "Uprosertib", "Uprosertib", "Drug A"],
            "PUTATIVE_TARGET": ["TARGET", "AKT1", "AKT1", "TARGET"],
            "PATHWAY_NAME": ["Pathway", "PI3K", "PI3K", "Pathway"],
            "MIN_CONC": [0.1, 0.01, 0.01, 0.1],
            "MAX_CONC": [10.0] * 4,
            "LN_IC50": [0.5, 1.0, 2.0, 0.75],
            "AUC": [0.5] * 4,
            "RMSE": [0.1] * 4,
            "Z_SCORE": [0.0] * 4,
        }
    )
    cell_details = pd.DataFrame(
        {
            "Sample Name": ["Cell A", "Cell B"],
            "COSMIC identifier": [101, 102],
            "GDSC\nTissue descriptor 1": ["breast", "lung_NSCLC"],
            "GDSC\nTissue\ndescriptor 2": ["breast", "adenocarcinoma"],
        }
    )
    compounds = pd.DataFrame(
        {
            "DRUG_ID": [100, 1553, 2106],
            "SCREENING_SITE": ["SANGER"] * 3,
            "DRUG_NAME": ["Drug A", "Uprosertib", "Uprosertib"],
            "SYNONYMS": ["A", "GSK2141795", "GSK2141795"],
            "TARGET": ["TARGET", "AKT1", "AKT1"],
            "TARGET_PATHWAY": ["Pathway", "PI3K", "PI3K"],
        }
    )
    return gdsc2, fitted, cell_details, compounds


@pytest.fixture
def interim_tables(source_inputs):
    gdsc2, fitted, cell_details, compounds = source_inputs
    return build_interim_tables(
        gdsc2,
        np.array(["TP53", "KRAS"], dtype=object),
        fitted,
        cell_details,
        compounds,
    )


def test_gene_indexes_match_expression_dimension(interim_tables):
    genes = interim_tables["gene_symbols"]

    assert genes["feature_index"].is_unique
    assert genes["feature_index"].tolist() == [0, 1]
    assert genes["gene_symbol"].tolist() == ["TP53", "KRAS"]


def test_entity_tables_have_one_row_per_canonical_id(interim_tables):
    cells = interim_tables["cells"]
    drugs = interim_tables["drugs"]

    assert cells["cell_id"].is_unique
    assert drugs["drug_id"].is_unique
    assert set(cells["cell_id"]) == {"Cell A", "Cell B"}
    assert set(drugs["drug_id"]) == {"Drug A", "Uprosertib"}


def test_response_foreign_keys_and_observation_count_are_preserved(interim_tables):
    cells = interim_tables["cells"]
    drugs = interim_tables["drugs"]
    responses = interim_tables["responses"]

    assert len(responses) == 4
    assert set(responses["cell_id"]).issubset(cells["cell_id"])
    assert set(responses["drug_id"]).issubset(drugs["drug_id"])
    assert responses["source_curve_id"].is_unique


def test_uprosertib_source_measurements_remain_distinct(interim_tables):
    responses = interim_tables["responses"]
    uprosertib = responses[responses["drug_id"].eq("Uprosertib")]

    assert len(uprosertib) == 2
    assert set(uprosertib["source_drug_id"]) == {1553, 2106}
    assert set(uprosertib["Y"]) == {1.0, 2.0}


def test_source_response_outside_tolerance_is_rejected(source_inputs):
    gdsc2, fitted, _, _ = source_inputs
    fitted = fitted.copy()
    fitted.loc[fitted["NLME_CURVE_ID"].eq(10), "LN_IC50"] = 0.6

    with pytest.raises(ValueError, match="does not match source LN_IC50"):
        match_gdsc2_source_responses(gdsc2, fitted)
