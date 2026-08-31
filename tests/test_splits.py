import numpy as np
import pandas as pd
import pytest

from oncoresponse.splits.response import (
    held_out_cell_split,
    held_out_drug_split,
    held_out_lineage_split,
    random_pair_split,
)


@pytest.fixture
def cells() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell_id": [f"cell-{index}" for index in range(6)],
            "lineage": ["lung", "lung", "breast", "breast", "skin", "skin"],
        }
    )


@pytest.fixture
def responses(cells) -> pd.DataFrame:
    rows = []
    response_id = 100
    for cell_id in cells["cell_id"]:
        for drug_id in ["drug-a", "drug-b", "drug-c", "uprosertib"]:
            rows.append(
                {
                    "response_id": response_id,
                    "cell_id": cell_id,
                    "drug_id": drug_id,
                    "Y": float(response_id) / 10,
                }
            )
            response_id += 1
    rows.append(
        {
            "response_id": response_id,
            "cell_id": "cell-0",
            "drug_id": "uprosertib",
            "Y": -999.0,
        }
    )
    return pd.DataFrame(rows)


def _annotated(responses, manifest):
    return responses.merge(manifest, on="response_id", validate="one_to_one")


@pytest.mark.parametrize(
    "split_name",
    ["random_pair", "held_out_cell", "held_out_drug", "held_out_lineage"],
)
def test_splits_are_deterministic_exhaustive_and_do_not_use_y(
    split_name, responses, cells
):
    splitters = {
        "random_pair": lambda frame: random_pair_split(frame, random_state=13),
        "held_out_cell": lambda frame: held_out_cell_split(frame, random_state=13),
        "held_out_drug": lambda frame: held_out_drug_split(frame, random_state=13),
        "held_out_lineage": lambda frame: held_out_lineage_split(
            frame, cells, random_state=13
        ),
    }
    original = responses.copy(deep=True)
    changed_y = responses.assign(Y=np.arange(len(responses)) * -1000.0)

    first = splitters[split_name](responses)
    second = splitters[split_name](responses)
    without_y_influence = splitters[split_name](changed_y)
    without_y_column = splitters[split_name](responses.drop(columns="Y"))

    pd.testing.assert_frame_equal(responses, original)
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first, without_y_influence)
    pd.testing.assert_frame_equal(first, without_y_column)
    assert first["response_id"].is_unique
    assert set(first["response_id"]) == set(responses["response_id"])
    assert set(first["partition"]) == {"train", "validation", "test"}
    assert len(first) == len(responses)


def test_random_pair_groups_and_uprosertib_replicates_stay_together(responses):
    manifest = random_pair_split(responses, random_state=7)
    annotated = _annotated(responses, manifest)

    assert annotated.groupby(["cell_id", "drug_id"])["partition"].nunique().max() == 1
    replicated_pair = annotated[
        (annotated["cell_id"] == "cell-0")
        & (annotated["drug_id"] == "uprosertib")
    ]
    assert len(replicated_pair) == 2
    assert replicated_pair["partition"].nunique() == 1


def test_held_out_cell_has_zero_entity_overlap(responses):
    annotated = _annotated(
        responses, held_out_cell_split(responses, random_state=7)
    )
    cell_partitions = annotated.groupby("cell_id")["partition"].nunique()

    assert cell_partitions.max() == 1
    partition_cells = {
        partition: set(rows["cell_id"])
        for partition, rows in annotated.groupby("partition")
    }
    assert partition_cells["train"].isdisjoint(partition_cells["validation"])
    assert partition_cells["train"].isdisjoint(partition_cells["test"])
    assert partition_cells["validation"].isdisjoint(partition_cells["test"])


def test_held_out_drug_has_zero_entity_overlap(responses):
    annotated = _annotated(
        responses, held_out_drug_split(responses, random_state=7)
    )
    drug_partitions = annotated.groupby("drug_id")["partition"].nunique()

    assert drug_partitions.max() == 1
    partition_drugs = {
        partition: set(rows["drug_id"])
        for partition, rows in annotated.groupby("partition")
    }
    assert partition_drugs["train"].isdisjoint(partition_drugs["validation"])
    assert partition_drugs["train"].isdisjoint(partition_drugs["test"])
    assert partition_drugs["validation"].isdisjoint(partition_drugs["test"])


def test_held_out_lineage_separates_lineages_cells_and_all_responses(
    responses, cells
):
    annotated = _annotated(
        responses, held_out_lineage_split(responses, cells, random_state=7)
    ).merge(cells, on="cell_id", validate="many_to_one")

    assert annotated.groupby("lineage")["partition"].nunique().max() == 1
    assert annotated.groupby("cell_id")["partition"].nunique().max() == 1
    train = annotated[annotated["partition"] == "train"]
    test = annotated[annotated["partition"] == "test"]
    assert set(train["lineage"]).isdisjoint(test["lineage"])
    assert set(train["cell_id"]).isdisjoint(test["cell_id"])
    assert set(test["cell_id"]).issubset(
        set(cells.loc[cells["lineage"].isin(test["lineage"]), "cell_id"])
    )
