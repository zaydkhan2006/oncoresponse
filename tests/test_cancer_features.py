import numpy as np
import pandas as pd
import pytest

from oncoresponse.features.cancer import (
    CancerExpressionTransformer,
    CancerFeatureTransformer,
    build_expression_matrix,
    validate_gene_metadata,
)


@pytest.fixture
def cells() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell_id": ["cell-c", "cell-a", "cell-b", "cell-d"],
            "expression": [
                np.array([3.0, 1.0, 5.0, 2.0]),
                np.array([1.0, 2.0, 4.0, 3.0]),
                np.array([2.0, 4.0, 1.0, 5.0]),
                np.array([4.0, 3.0, 2.0, 1.0]),
            ],
            "lineage": ["lung", "breast", "lung", "skin"],
        }
    )


def test_expression_matrix_preserves_shape_and_cell_order(cells):
    matrix, cell_ids = build_expression_matrix(cells)

    assert matrix.shape == (4, 4)
    assert cell_ids.tolist() == ["cell-c", "cell-a", "cell-b", "cell-d"]
    np.testing.assert_array_equal(matrix[0], cells.loc[0, "expression"])


def test_expression_matrix_rejects_inconsistent_vector_lengths(cells):
    cells.at[3, "expression"] = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="expected 4"):
        build_expression_matrix(cells)


def test_expression_matrix_rejects_repeated_cell_entities(cells):
    repeated = pd.concat([cells, cells.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="unique cell entities"):
        build_expression_matrix(repeated)


def test_gene_metadata_dimension_and_order_match_expression(cells):
    matrix, _ = build_expression_matrix(cells)
    genes = pd.DataFrame(
        {
            "feature_index": [0, 1, 2, 3],
            "gene_symbol": ["TP53", "KRAS", pd.NA, "BRAF"],
        }
    )

    result = validate_gene_metadata(genes, expression_dimension=matrix.shape[1])

    assert result["feature_index"].tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="expression positions"):
        validate_gene_metadata(genes.iloc[:-1], expression_dimension=matrix.shape[1])


def test_expression_transform_does_not_change_learned_parameters(cells):
    matrix, _ = build_expression_matrix(cells)
    transformer = CancerExpressionTransformer(
        n_components=2, scale=True, random_state=7
    ).fit(matrix[:3])
    components = transformer.pca_.components_.copy()
    pca_mean = transformer.pca_.mean_.copy()
    scale_mean = transformer.pipeline_.named_steps["scale"].mean_.copy()

    transformed = transformer.transform(matrix[3:])

    assert transformed.shape == (1, 2)
    np.testing.assert_array_equal(transformer.pca_.components_, components)
    np.testing.assert_array_equal(transformer.pca_.mean_, pca_mean)
    np.testing.assert_array_equal(
        transformer.pipeline_.named_steps["scale"].mean_, scale_mean
    )


def test_combined_transform_handles_unseen_lineage_and_new_cell_id(cells):
    transformer = CancerFeatureTransformer(n_components=2, random_state=11)
    transformer.fit(cells.iloc[:3])
    test_cells = pd.DataFrame(
        {
            "cell_id": ["previously-unseen-cell"],
            "expression": [np.array([2.5, 2.5, 2.5, 2.5])],
            "lineage": ["held-out-lineage"],
        }
    )

    transformed = transformer.transform(test_cells)
    lineage_width = len(transformer.lineage_encoder_.categories_[0])

    assert transformed.shape == (1, 2 + lineage_width)
    np.testing.assert_array_equal(transformed[0, -lineage_width:], 0.0)


def test_combined_transform_is_deterministic_and_does_not_depend_on_y(cells):
    first = CancerFeatureTransformer(n_components=2, random_state=19)
    second = CancerFeatureTransformer(n_components=2, random_state=19)

    first_output = first.fit_transform(cells, y=np.arange(len(cells)))
    second_output = second.fit_transform(cells, y=np.arange(len(cells))[::-1])

    assert first_output.shape[0] == len(cells)
    np.testing.assert_allclose(first_output, second_output)
