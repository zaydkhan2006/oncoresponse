"""Leakage-safe cancer-cell expression and lineage features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted

CELL_ID_COLUMN = "cell_id"
EXPRESSION_COLUMN = "expression"
LINEAGE_COLUMN = "lineage"
FEATURE_INDEX_COLUMN = "feature_index"
GENE_SYMBOL_COLUMN = "gene_symbol"
MISSING_LINEAGE_LABEL = "__MISSING__"


def build_expression_matrix(
    cells: pd.DataFrame,
    *,
    cell_id_column: str = CELL_ID_COLUMN,
    expression_column: str = EXPRESSION_COLUMN,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack one expression vector per unique cell without changing row order."""
    missing_columns = sorted(
        {cell_id_column, expression_column}.difference(cells.columns)
    )
    if missing_columns:
        raise ValueError(f"Cell table is missing columns: {missing_columns}")
    if cells.empty:
        raise ValueError("Cell table must contain at least one cell")
    if cells[cell_id_column].isna().any():
        raise ValueError("Cell IDs must not be missing")
    if cells[cell_id_column].duplicated().any():
        raise ValueError(
            "Cell IDs must be unique; fit cancer preprocessing on unique cell "
            "entities, not repeated response rows"
        )

    vectors: list[np.ndarray] = []
    expected_dimension: int | None = None
    for cell_id, value in zip(
        cells[cell_id_column], cells[expression_column], strict=True
    ):
        vector = np.asarray(value, dtype=np.float64)
        if vector.ndim != 1:
            raise ValueError(f"Expression for cell {cell_id!r} is not one-dimensional")
        if expected_dimension is None:
            expected_dimension = len(vector)
            if expected_dimension == 0:
                raise ValueError("Expression vectors must not be empty")
        elif len(vector) != expected_dimension:
            raise ValueError(
                f"Expression length for cell {cell_id!r} is {len(vector)}; "
                f"expected {expected_dimension}"
            )
        vectors.append(vector)

    matrix = np.stack(vectors)
    if not np.isfinite(matrix).all():
        raise ValueError("Expression matrix contains missing or non-finite values")
    cell_ids = cells[cell_id_column].to_numpy(copy=True)
    return matrix, cell_ids


def validate_gene_metadata(
    gene_metadata: pd.DataFrame,
    *,
    expression_dimension: int | None = None,
) -> pd.DataFrame:
    """Validate and return gene metadata in unchanged expression-position order."""
    required = {FEATURE_INDEX_COLUMN, GENE_SYMBOL_COLUMN}
    missing_columns = sorted(required.difference(gene_metadata.columns))
    if missing_columns:
        raise ValueError(f"Gene metadata is missing columns: {missing_columns}")
    if expression_dimension is not None and len(gene_metadata) != expression_dimension:
        raise ValueError(
            f"Gene metadata has {len(gene_metadata)} rows for "
            f"{expression_dimension} expression positions"
        )

    positions = gene_metadata[FEATURE_INDEX_COLUMN].to_numpy()
    expected_positions = np.arange(len(gene_metadata))
    if not np.array_equal(positions, expected_positions):
        raise ValueError(
            "Gene metadata must contain each feature_index once in expression order"
        )
    return gene_metadata.reset_index(drop=True).copy()


class CancerExpressionTransformer(TransformerMixin, BaseEstimator):
    """Fit optional filtering/scaling and PCA using training cells only."""

    def __init__(
        self,
        n_components: int = 100,
        *,
        variance_threshold: float | None = None,
        scale: bool = False,
        random_state: int | None = 0,
    ) -> None:
        self.n_components = n_components
        self.variance_threshold = variance_threshold
        self.scale = scale
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: object = None) -> CancerExpressionTransformer:
        """Fit every learned step on the supplied training-cell matrix."""
        X_checked = check_array(X, dtype=np.float64, ensure_2d=True)
        steps = []
        if self.variance_threshold is not None:
            steps.append(
                ("variance", VarianceThreshold(threshold=self.variance_threshold))
            )
        if self.scale:
            steps.append(("scale", StandardScaler()))
        steps.append(
            (
                "pca",
                PCA(n_components=self.n_components, random_state=self.random_state),
            )
        )
        self.pipeline_ = Pipeline(steps)
        self.pipeline_.fit(X_checked)
        self.n_features_in_ = X_checked.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the already-fitted training transformation without refitting."""
        check_is_fitted(self, "pipeline_")
        X_checked = check_array(X, dtype=np.float64, ensure_2d=True)
        if X_checked.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expression has {X_checked.shape[1]} features; "
                f"expected {self.n_features_in_}"
            )
        return self.pipeline_.transform(X_checked)

    @property
    def pca_(self) -> PCA:
        """Expose the fitted PCA for inspection after fitting."""
        check_is_fitted(self, "pipeline_")
        return self.pipeline_.named_steps["pca"]


class CancerFeatureTransformer(TransformerMixin, BaseEstimator):
    """Combine training-fitted expression PCA and lineage one-hot features."""

    def __init__(
        self,
        n_components: int = 100,
        *,
        variance_threshold: float | None = None,
        scale_expression: bool = False,
        random_state: int | None = 0,
        cell_id_column: str = CELL_ID_COLUMN,
        expression_column: str = EXPRESSION_COLUMN,
        lineage_column: str = LINEAGE_COLUMN,
    ) -> None:
        self.n_components = n_components
        self.variance_threshold = variance_threshold
        self.scale_expression = scale_expression
        self.random_state = random_state
        self.cell_id_column = cell_id_column
        self.expression_column = expression_column
        self.lineage_column = lineage_column

    def _lineage_array(self, cells: pd.DataFrame) -> np.ndarray:
        if self.lineage_column not in cells.columns:
            raise ValueError(f"Cell table is missing column: {self.lineage_column}")
        labels = (
            cells[self.lineage_column]
            .astype("string")
            .fillna(MISSING_LINEAGE_LABEL)
            .astype(str)
        )
        return labels.to_numpy().reshape(-1, 1)

    def fit(
        self, cells: pd.DataFrame, y: object = None
    ) -> CancerFeatureTransformer:
        """Fit both feature branches on unique training-cell entities."""
        expression, _ = build_expression_matrix(
            cells,
            cell_id_column=self.cell_id_column,
            expression_column=self.expression_column,
        )
        lineage = self._lineage_array(cells)
        self.expression_transformer_ = CancerExpressionTransformer(
            n_components=self.n_components,
            variance_threshold=self.variance_threshold,
            scale=self.scale_expression,
            random_state=self.random_state,
        ).fit(expression)
        self.lineage_encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float64,
        ).fit(lineage)
        return self

    def transform(self, cells: pd.DataFrame) -> np.ndarray:
        """Transform any cells using parameters learned during fit only."""
        check_is_fitted(self, ["expression_transformer_", "lineage_encoder_"])
        expression, _ = build_expression_matrix(
            cells,
            cell_id_column=self.cell_id_column,
            expression_column=self.expression_column,
        )
        lineage = self._lineage_array(cells)
        expression_features = self.expression_transformer_.transform(expression)
        lineage_features = self.lineage_encoder_.transform(lineage)
        return np.hstack([expression_features, lineage_features])

    def get_feature_names_out(self) -> np.ndarray:
        """Return inspectable names for the fitted combined feature columns."""
        check_is_fitted(self, ["expression_transformer_", "lineage_encoder_"])
        expression_names = np.asarray(
            [f"expression_pc_{index + 1}" for index in range(self.n_components)],
            dtype=object,
        )
        lineage_names = self.lineage_encoder_.get_feature_names_out(
            [self.lineage_column]
        )
        return np.concatenate([expression_names, lineage_names])
