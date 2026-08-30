"""Build provenance-aware GDSC2 entity and response tables."""

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from oncoresponse.data.gdsc2 import (
    CELL_LINE_ID_COLUMN,
    DRUG_ID_COLUMN,
    EXPRESSION_COLUMN,
    RESPONSE_COLUMN,
    SMILES_COLUMN,
    validate_gdsc2,
)

GDSC_RELEASE = "8.2"
GDSC_RELEASE_DATE = "25Feb20"
GDSC_BASE_URL = (
    "https://ftp.sanger.ac.uk/pub/project/cancerrxgene/releases/release-8.2"
)
GDSC_FITTED_FILE = "GDSC2_fitted_dose_response_25Feb20.csv"
GDSC_CELL_DETAILS_FILE = "Cell_Lines_Details.xlsx"
GDSC_COMPOUNDS_FILE = "screened_compunds_rel_8.2.csv"
GDSC_FITTED_DESCRIPTION_FILE = "GDSC_Fitted_Data_Description.pdf"
GDSC_SOURCE_FILES = (
    GDSC_FITTED_FILE,
    GDSC_CELL_DETAILS_FILE,
    GDSC_COMPOUNDS_FILE,
    GDSC_FITTED_DESCRIPTION_FILE,
)
RESPONSE_MATCH_ATOL = 1e-12


def download_gdsc2_release_8_2(
    source_dir: str | Path = "data/raw/gdsc/release-8.2",
) -> dict[str, Path]:
    """Download the fixed Sanger GDSC release files if they are absent."""
    source_dir = Path(source_dir)
    source_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for filename in GDSC_SOURCE_FILES:
        target = source_dir / filename
        if not target.exists():
            partial = target.with_suffix(target.suffix + ".part")
            urlretrieve(f"{GDSC_BASE_URL}/{filename}", partial)
            partial.replace(target)
        paths[filename] = target
    return paths


def load_gdsc2_fitted_responses(source_dir: str | Path) -> pd.DataFrame:
    """Load the release-8.2 fitted response records."""
    return pd.read_csv(Path(source_dir) / GDSC_FITTED_FILE)


def load_gdsc2_cell_details(source_dir: str | Path) -> pd.DataFrame:
    """Load the release-8.2 GDSC cell-line detail sheet."""
    return pd.read_excel(
        Path(source_dir) / GDSC_CELL_DETAILS_FILE,
        sheet_name="Cell line details",
    )


def load_gdsc2_compounds(source_dir: str | Path) -> pd.DataFrame:
    """Load the release-8.2 screened-compound annotation."""
    return pd.read_csv(Path(source_dir) / GDSC_COMPOUNDS_FILE)


def build_gene_symbols_table(
    gdsc2: pd.DataFrame,
    gene_symbols: np.ndarray,
) -> pd.DataFrame:
    """Map each unchanged expression position to TDC's supplied gene symbol."""
    validate_gdsc2(gdsc2)
    expression_lengths = gdsc2[EXPRESSION_COLUMN].map(len).unique()
    if len(expression_lengths) != 1:
        raise ValueError(f"Expression lengths are inconsistent: {expression_lengths}")

    expression_length = int(expression_lengths[0])
    symbols = pd.Series(np.asarray(gene_symbols), dtype="string")
    if len(symbols) != expression_length:
        raise ValueError(
            f"Received {len(symbols)} gene symbols for {expression_length} features"
        )

    return pd.DataFrame(
        {
            "feature_index": np.arange(expression_length, dtype=np.int64),
            "gene_symbol": symbols,
        }
    )


def match_gdsc2_source_responses(
    gdsc2: pd.DataFrame,
    fitted_responses: pd.DataFrame,
    tolerance: float = RESPONSE_MATCH_ATOL,
) -> pd.DataFrame:
    """Match each TDC row to one release-8.2 curve without changing its response."""
    validate_gdsc2(gdsc2)
    required_source_columns = {
        "DATASET",
        "NLME_RESULT_ID",
        "NLME_CURVE_ID",
        "COSMIC_ID",
        "CELL_LINE_NAME",
        "SANGER_MODEL_ID",
        "TCGA_DESC",
        "DRUG_ID",
        "DRUG_NAME",
        "PUTATIVE_TARGET",
        "PATHWAY_NAME",
        "MIN_CONC",
        "MAX_CONC",
        "LN_IC50",
        "AUC",
        "RMSE",
        "Z_SCORE",
    }
    missing = sorted(required_source_columns.difference(fitted_responses.columns))
    if missing:
        raise ValueError(f"Fitted response source is missing columns: {missing}")

    observations = gdsc2.reset_index(drop=True).reset_index(names="tdc_observation_id")
    source = fitted_responses.reset_index(drop=True).reset_index(
        names="source_row_id"
    )
    candidates = observations.merge(
        source,
        left_on=[CELL_LINE_ID_COLUMN, DRUG_ID_COLUMN],
        right_on=["CELL_LINE_NAME", "DRUG_NAME"],
        how="left",
        validate="many_to_many",
    )
    missing_pairs = candidates.groupby("tdc_observation_id")["source_row_id"].apply(
        lambda values: values.isna().all()
    )
    if missing_pairs.any():
        missing_ids = missing_pairs[missing_pairs].index
        examples = observations.loc[
            observations["tdc_observation_id"].isin(missing_ids),
            [CELL_LINE_ID_COLUMN, DRUG_ID_COLUMN],
        ].head()
        raise ValueError(f"TDC pairs missing from source data:\n{examples}")

    candidates["response_abs_difference"] = (
        candidates[RESPONSE_COLUMN] - candidates["LN_IC50"]
    ).abs()
    minimum_difference = candidates.groupby("tdc_observation_id")[
        "response_abs_difference"
    ].transform("min")
    nearest = candidates[
        candidates["response_abs_difference"].eq(minimum_difference)
    ].copy()
    tie_counts = nearest.groupby("tdc_observation_id").size()
    if (tie_counts > 1).any():
        raise ValueError(
            f"{int((tie_counts > 1).sum())} observations have ambiguous source matches"
        )

    matched = nearest.sort_values("tdc_observation_id").reset_index(drop=True)
    if len(matched) != len(gdsc2):
        raise ValueError("Source matching changed the number of TDC observations")
    if matched["NLME_CURVE_ID"].duplicated().any():
        raise ValueError("A source curve was assigned to more than one TDC observation")
    if matched["response_abs_difference"].max() > tolerance:
        raise ValueError(
            "TDC Y does not match source LN_IC50 within "
            f"{tolerance}: max difference is "
            f"{matched['response_abs_difference'].max()}"
        )
    return matched


def build_cells_table(
    gdsc2: pd.DataFrame,
    matched_responses: pd.DataFrame,
    cell_details: pd.DataFrame,
) -> pd.DataFrame:
    """Build one canonical cell row using exact names then stable COSMIC IDs."""
    validate_gdsc2(gdsc2)
    expressions = []
    for cell_id, rows in gdsc2.groupby(CELL_LINE_ID_COLUMN, sort=False):
        first_value = rows[EXPRESSION_COLUMN].iloc[0]
        first_array = np.asarray(first_value)
        for value in rows[EXPRESSION_COLUMN].iloc[1:]:
            if value is first_value:
                continue
            if not np.array_equal(first_array, np.asarray(value), equal_nan=True):
                raise ValueError(f"Expression is inconsistent for cell line {cell_id!r}")
        expressions.append({"cell_id": cell_id, "expression": first_array})
    expression_table = pd.DataFrame(expressions)

    identity_columns = [
        "CELL_LINE_NAME",
        "COSMIC_ID",
        "SANGER_MODEL_ID",
        "TCGA_DESC",
    ]
    identity = matched_responses[identity_columns].drop_duplicates()
    variants = identity.groupby("CELL_LINE_NAME", dropna=False).nunique(dropna=False)
    if variants.gt(1).any(axis=None):
        raise ValueError("A TDC cell name maps to conflicting source identifiers")
    identity = identity.drop_duplicates("CELL_LINE_NAME")

    detail_columns = {
        "Sample Name": "source_detail_name",
        "COSMIC identifier": "COSMIC_ID",
        "GDSC\nTissue descriptor 1": "lineage",
        "GDSC\nTissue\ndescriptor 2": "lineage_subtype",
    }
    missing_detail_columns = sorted(set(detail_columns).difference(cell_details.columns))
    if missing_detail_columns:
        raise ValueError(f"Cell detail source is missing columns: {missing_detail_columns}")
    details = cell_details[list(detail_columns)].rename(columns=detail_columns).copy()
    details = details[details["COSMIC_ID"].notna()]
    details["COSMIC_ID"] = details["COSMIC_ID"].astype("int64")
    if details["COSMIC_ID"].duplicated().any():
        raise ValueError("Cell detail source has duplicate COSMIC identifiers")

    identity["COSMIC_ID"] = identity["COSMIC_ID"].astype("int64")
    cells = expression_table.merge(
        identity,
        left_on="cell_id",
        right_on="CELL_LINE_NAME",
        how="left",
        validate="one_to_one",
    ).merge(
        details,
        on="COSMIC_ID",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if cells["CELL_LINE_NAME"].isna().any():
        raise ValueError("At least one TDC cell did not map by exact source name")
    if cells["_merge"].ne("both").any():
        raise ValueError("At least one source COSMIC ID did not map to cell details")

    cells = cells.rename(
        columns={
            "CELL_LINE_NAME": "cell_name",
            "COSMIC_ID": "cosmic_id",
            "SANGER_MODEL_ID": "sanger_model_id",
            "TCGA_DESC": "cancer_type",
        }
    )
    cells["identity_mapping_method"] = (
        "exact TDC Cell Line_ID = GDSC CELL_LINE_NAME"
    )
    cells["lineage_mapping_method"] = (
        "GDSC fitted COSMIC_ID = cell-details COSMIC identifier"
    )
    cells["metadata_source"] = (
        "Sanger GDSC release 8.2 fitted responses and Cell_Lines_Details.xlsx"
    )
    string_columns = [
        "cell_id",
        "cell_name",
        "source_detail_name",
        "sanger_model_id",
        "cancer_type",
        "lineage",
        "lineage_subtype",
        "identity_mapping_method",
        "lineage_mapping_method",
        "metadata_source",
    ]
    for column in string_columns:
        cells[column] = cells[column].astype("string")
    return cells[
        [
            "cell_id",
            "cell_name",
            "source_detail_name",
            "cosmic_id",
            "sanger_model_id",
            "cancer_type",
            "lineage",
            "lineage_subtype",
            "expression",
            "identity_mapping_method",
            "lineage_mapping_method",
            "metadata_source",
        ]
    ]


def build_drugs_table(
    gdsc2: pd.DataFrame,
    matched_responses: pd.DataFrame,
    fitted_responses: pd.DataFrame,
    compounds: pd.DataFrame,
) -> pd.DataFrame:
    """Build one canonical TDC drug row while retaining all relevant source IDs."""
    validate_gdsc2(gdsc2)
    records = []
    for drug_id, rows in gdsc2.groupby(DRUG_ID_COLUMN, sort=False):
        smiles_values = rows[SMILES_COLUMN].drop_duplicates()
        if len(smiles_values) != 1:
            raise ValueError(f"TDC drug {drug_id!r} has inconsistent SMILES")

        represented = matched_responses[matched_responses[DRUG_ID_COLUMN].eq(drug_id)]
        source_drug_ids = sorted(int(value) for value in represented["DRUG_ID"].unique())
        release_drug_ids = sorted(
            int(value)
            for value in fitted_responses.loc[
                fitted_responses["DRUG_NAME"].eq(drug_id), "DRUG_ID"
            ].unique()
        )
        targets = represented["PUTATIVE_TARGET"].drop_duplicates()
        pathways = represented["PATHWAY_NAME"].drop_duplicates()
        names = represented["DRUG_NAME"].drop_duplicates()
        if len(names) != 1 or len(targets) != 1 or len(pathways) != 1:
            raise ValueError(f"Conflicting represented source metadata for {drug_id!r}")

        compound_rows = compounds[
            compounds["DRUG_ID"].isin(source_drug_ids)
            & compounds["DRUG_NAME"].eq(drug_id)
        ]
        if set(compound_rows["DRUG_ID"].astype(int)) != set(source_drug_ids):
            raise ValueError(f"Compound annotations are incomplete for {drug_id!r}")

        records.append(
            {
                "drug_id": drug_id,
                "drug_name": names.iloc[0],
                "smiles": smiles_values.iloc[0],
                "putative_target": targets.iloc[0],
                "pathway_name": pathways.iloc[0],
                "source_drug_ids": source_drug_ids,
                "release_drug_ids": release_drug_ids,
                "source_screening_sites": sorted(
                    compound_rows["SCREENING_SITE"].dropna().unique().tolist()
                ),
                "source_synonyms": sorted(
                    compound_rows["SYNONYMS"].dropna().unique().tolist()
                ),
                "smiles_source": "TDC GDSC2 Drug column",
                "mapping_method": "exact TDC Drug_ID = GDSC DRUG_NAME",
                "metadata_source": (
                    "Sanger GDSC release 8.2 fitted responses and "
                    "screened_compunds_rel_8.2.csv"
                ),
            }
        )
    return pd.DataFrame(records)


def build_responses_table(matched_responses: pd.DataFrame) -> pd.DataFrame:
    """Preserve every TDC response and attach its unique source curve provenance."""
    responses = matched_responses.rename(
        columns={
            "tdc_observation_id": "response_id",
            CELL_LINE_ID_COLUMN: "cell_id",
            DRUG_ID_COLUMN: "drug_id",
            "NLME_RESULT_ID": "source_response_id",
            "NLME_CURVE_ID": "source_curve_id",
            "COSMIC_ID": "source_cosmic_id",
            "SANGER_MODEL_ID": "source_sanger_model_id",
            "DRUG_ID": "source_drug_id",
            "LN_IC50": "source_ln_ic50",
            "AUC": "source_auc",
            "RMSE": "source_rmse",
            "Z_SCORE": "source_z_score",
            "MIN_CONC": "source_min_conc_micromolar",
            "MAX_CONC": "source_max_conc_micromolar",
            "DATASET": "source_dataset",
        }
    ).copy()
    responses["source_release"] = f"GDSC release {GDSC_RELEASE} ({GDSC_RELEASE_DATE})"
    responses["mapping_method"] = (
        "exact cell/drug names; nearest LN_IC50 within 1e-12"
    )
    return responses[
        [
            "response_id",
            "cell_id",
            "drug_id",
            RESPONSE_COLUMN,
            "source_dataset",
            "source_release",
            "source_response_id",
            "source_curve_id",
            "source_cosmic_id",
            "source_sanger_model_id",
            "source_drug_id",
            "source_ln_ic50",
            "source_min_conc_micromolar",
            "source_max_conc_micromolar",
            "source_auc",
            "source_rmse",
            "source_z_score",
            "response_abs_difference",
            "mapping_method",
        ]
    ]


def build_interim_tables(
    gdsc2: pd.DataFrame,
    gene_symbols: np.ndarray,
    fitted_responses: pd.DataFrame,
    cell_details: pd.DataFrame,
    compounds: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Construct the four canonical entity/provenance tables."""
    matched = match_gdsc2_source_responses(gdsc2, fitted_responses)
    return {
        "gene_symbols": build_gene_symbols_table(gdsc2, gene_symbols),
        "cells": build_cells_table(gdsc2, matched, cell_details),
        "drugs": build_drugs_table(gdsc2, matched, fitted_responses, compounds),
        "responses": build_responses_table(matched),
    }


def write_interim_tables(
    tables: dict[str, pd.DataFrame],
    output_dir: str | Path = "data/interim",
) -> dict[str, Path]:
    """Write canonical tables as Parquet without modifying their scientific content."""
    expected = {"cells", "drugs", "responses", "gene_symbols"}
    if set(tables) != expected:
        raise ValueError(f"Expected tables {sorted(expected)}, received {sorted(tables)}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in ("cells", "drugs", "responses", "gene_symbols"):
        path = output_dir / f"{name}.parquet"
        tables[name].to_parquet(path, index=False, engine="pyarrow")
        paths[name] = path
    return paths
