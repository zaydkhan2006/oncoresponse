"""Leakage-safe response splits for distinct generalization questions."""

from __future__ import annotations

from collections.abc import Hashable, Iterable

import numpy as np
import pandas as pd

RESPONSE_ID_COLUMN = "response_id"
CELL_ID_COLUMN = "cell_id"
DRUG_ID_COLUMN = "drug_id"
LINEAGE_COLUMN = "lineage"
PARTITIONS = ("train", "validation", "test")


def _validate_responses(
    responses: pd.DataFrame,
    *,
    required_columns: Iterable[str],
    response_id_column: str,
) -> None:
    required = {response_id_column, *required_columns}
    missing_columns = sorted(required.difference(responses.columns))
    if missing_columns:
        raise ValueError(f"Response table is missing columns: {missing_columns}")
    if responses.empty:
        raise ValueError("Response table must contain at least one observation")
    if responses[response_id_column].isna().any():
        raise ValueError("Response IDs must not be missing")
    if responses[response_id_column].duplicated().any():
        raise ValueError("Response IDs must be unique")
    for column in required_columns:
        if responses[column].isna().any():
            raise ValueError(f"Split column {column!r} must not contain missing values")


def _partition_counts(
    n_entities: int,
    *,
    train_fraction: float,
    validation_fraction: float,
) -> tuple[int, int, int]:
    if n_entities < 3:
        raise ValueError("At least three split entities are required")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave a test partition")

    n_train = int(round(n_entities * train_fraction))
    n_validation = int(round(n_entities * validation_fraction))
    n_train = min(max(n_train, 1), n_entities - 2)
    n_validation = min(max(n_validation, 1), n_entities - n_train - 1)
    n_test = n_entities - n_train - n_validation
    return n_train, n_validation, n_test


def _entity_partition_map(
    entities: Iterable[Hashable],
    *,
    train_fraction: float,
    validation_fraction: float,
    random_state: int,
) -> dict[Hashable, str]:
    unique_entities = sorted(set(entities))
    n_train, n_validation, _ = _partition_counts(
        len(unique_entities),
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )
    rng = np.random.default_rng(random_state)
    shuffled = [unique_entities[index] for index in rng.permutation(len(unique_entities))]

    assignments = {}
    for entity in shuffled[:n_train]:
        assignments[entity] = "train"
    for entity in shuffled[n_train : n_train + n_validation]:
        assignments[entity] = "validation"
    for entity in shuffled[n_train + n_validation :]:
        assignments[entity] = "test"
    return assignments


def _build_manifest(
    responses: pd.DataFrame,
    partitions: Iterable[str],
    *,
    split_type: str,
    random_state: int,
    response_id_column: str,
) -> pd.DataFrame:
    partition_values = np.asarray(list(partitions), dtype=object)
    if len(partition_values) != len(responses):
        raise ValueError("Partition assignment count does not match response rows")
    if not set(partition_values).issubset(PARTITIONS):
        raise ValueError("Partition assignments contain an unknown label")
    if set(partition_values) != set(PARTITIONS):
        raise ValueError("Every split must contain train, validation, and test rows")

    return pd.DataFrame(
        {
            response_id_column: responses[response_id_column].to_numpy(copy=True),
            "partition": partition_values,
            "split_type": split_type,
            "seed": int(random_state),
        }
    )


def random_pair_split(
    responses: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    random_state: int = 0,
    response_id_column: str = RESPONSE_ID_COLUMN,
    cell_id_column: str = CELL_ID_COLUMN,
    drug_id_column: str = DRUG_ID_COLUMN,
) -> pd.DataFrame:
    """Split canonical cell–drug pair groups while allowing entity overlap."""
    _validate_responses(
        responses,
        required_columns=(cell_id_column, drug_id_column),
        response_id_column=response_id_column,
    )
    pair_keys = list(
        responses[[cell_id_column, drug_id_column]].itertuples(index=False, name=None)
    )
    assignments = _entity_partition_map(
        pair_keys,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )
    return _build_manifest(
        responses,
        (assignments[pair] for pair in pair_keys),
        split_type="random_pair",
        random_state=random_state,
        response_id_column=response_id_column,
    )


def held_out_cell_split(
    responses: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    random_state: int = 0,
    response_id_column: str = RESPONSE_ID_COLUMN,
    cell_id_column: str = CELL_ID_COLUMN,
) -> pd.DataFrame:
    """Assign every response for a cell to one entity-disjoint partition."""
    _validate_responses(
        responses,
        required_columns=(cell_id_column,),
        response_id_column=response_id_column,
    )
    assignments = _entity_partition_map(
        responses[cell_id_column],
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )
    return _build_manifest(
        responses,
        responses[cell_id_column].map(assignments),
        split_type="held_out_cell",
        random_state=random_state,
        response_id_column=response_id_column,
    )


def held_out_drug_split(
    responses: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    random_state: int = 0,
    response_id_column: str = RESPONSE_ID_COLUMN,
    drug_id_column: str = DRUG_ID_COLUMN,
) -> pd.DataFrame:
    """Assign every response for a drug to one entity-disjoint partition."""
    _validate_responses(
        responses,
        required_columns=(drug_id_column,),
        response_id_column=response_id_column,
    )
    assignments = _entity_partition_map(
        responses[drug_id_column],
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )
    return _build_manifest(
        responses,
        responses[drug_id_column].map(assignments),
        split_type="held_out_drug",
        random_state=random_state,
        response_id_column=response_id_column,
    )


def held_out_lineage_split(
    responses: pd.DataFrame,
    cells: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    random_state: int = 0,
    response_id_column: str = RESPONSE_ID_COLUMN,
    cell_id_column: str = CELL_ID_COLUMN,
    lineage_column: str = LINEAGE_COLUMN,
) -> pd.DataFrame:
    """Assign complete cancer lineages, their cells, and responses together."""
    _validate_responses(
        responses,
        required_columns=(cell_id_column,),
        response_id_column=response_id_column,
    )
    missing_cell_columns = sorted(
        {cell_id_column, lineage_column}.difference(cells.columns)
    )
    if missing_cell_columns:
        raise ValueError(f"Cell table is missing columns: {missing_cell_columns}")
    if cells[cell_id_column].isna().any() or cells[lineage_column].isna().any():
        raise ValueError("Cell IDs and lineage labels must not be missing")
    if cells[cell_id_column].duplicated().any():
        raise ValueError("Cell table must contain unique cell entities")

    lineage_by_cell = cells.set_index(cell_id_column)[lineage_column]
    response_lineages = responses[cell_id_column].map(lineage_by_cell)
    if response_lineages.isna().any():
        missing_cells = responses.loc[
            response_lineages.isna(), cell_id_column
        ].drop_duplicates()
        raise ValueError(
            "Responses contain cells absent from lineage metadata: "
            f"{missing_cells.head().tolist()}"
        )
    assignments = _entity_partition_map(
        response_lineages,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )
    return _build_manifest(
        responses,
        response_lineages.map(assignments),
        split_type="held_out_lineage",
        random_state=random_state,
        response_id_column=response_id_column,
    )
