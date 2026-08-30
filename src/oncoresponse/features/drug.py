"""Deterministic molecular features for unique drug entities."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.rdchem import Mol
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

DRUG_ID_COLUMN = "drug_id"
SMILES_COLUMN = "smiles"
DEFAULT_MORGAN_RADIUS = 2
DEFAULT_MORGAN_N_BITS = 2048
DEFAULT_USE_CHIRALITY = False

DESCRIPTOR_NAMES = (
    "molecular_weight",
    "logp",
    "tpsa",
    "h_bond_donors",
    "h_bond_acceptors",
    "rotatable_bonds",
    "ring_count",
    "heavy_atom_count",
)

_DESCRIPTOR_CALCULATORS: tuple[Callable[[Mol], float], ...] = (
    Descriptors.MolWt,
    Crippen.MolLogP,
    rdMolDescriptors.CalcTPSA,
    rdMolDescriptors.CalcNumHBD,
    rdMolDescriptors.CalcNumHBA,
    rdMolDescriptors.CalcNumRotatableBonds,
    rdMolDescriptors.CalcNumRings,
    lambda molecule: molecule.GetNumHeavyAtoms(),
)


def smiles_to_mol(smiles: str) -> Mol:
    """Parse one source SMILES explicitly, raising on missing or invalid input."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a non-empty string")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    return molecule


def canonicalize_smiles(smiles: str) -> str:
    """Return a derived RDKit canonical isomeric SMILES without changing source."""
    return Chem.MolToSmiles(
        smiles_to_mol(smiles),
        canonical=True,
        isomericSmiles=True,
    )


def _morgan_generator(
    *,
    radius: int,
    n_bits: int,
    use_chirality: bool,
):
    if radius < 0:
        raise ValueError("Morgan radius must be non-negative")
    if n_bits <= 0:
        raise ValueError("Morgan fingerprint length must be positive")
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=n_bits,
        includeChirality=use_chirality,
        countSimulation=False,
    )


def _fingerprint_from_mol(molecule: Mol, generator, n_bits: int) -> np.ndarray:
    """Convert an RDKit Morgan bit vector to a fixed-order NumPy row."""
    bit_vector = generator.GetFingerprint(molecule)
    fingerprint = np.zeros(n_bits, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bit_vector, fingerprint)
    return fingerprint


def morgan_fingerprint(
    smiles: str,
    *,
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_MORGAN_N_BITS,
    use_chirality: bool = DEFAULT_USE_CHIRALITY,
) -> np.ndarray:
    """Encode local molecular neighborhoods as a deterministic binary vector."""
    generator = _morgan_generator(
        radius=radius,
        n_bits=n_bits,
        use_chirality=use_chirality,
    )
    return _fingerprint_from_mol(smiles_to_mol(smiles), generator, n_bits)


def molecular_descriptors(smiles: str) -> np.ndarray:
    """Calculate the small, ordered set of interpretable RDKit descriptors."""
    molecule = smiles_to_mol(smiles)
    values = np.asarray(
        [calculator(molecule) for calculator in _DESCRIPTOR_CALCULATORS],
        dtype=np.float64,
    )
    if not np.isfinite(values).all():
        raise ValueError(f"RDKit produced non-finite descriptors for {smiles!r}")
    return values


def _parse_drug_entities(
    drugs: pd.DataFrame,
    *,
    drug_id_column: str,
    smiles_column: str,
) -> tuple[list[Mol], np.ndarray]:
    missing_columns = sorted({drug_id_column, smiles_column}.difference(drugs.columns))
    if missing_columns:
        raise ValueError(f"Drug table is missing columns: {missing_columns}")
    if drugs.empty:
        raise ValueError("Drug table must contain at least one drug")
    if drugs[drug_id_column].isna().any():
        raise ValueError("Drug IDs must not be missing")
    if drugs[drug_id_column].duplicated().any():
        raise ValueError(
            "Drug IDs must be unique; featurize unique drug entities, not repeated "
            "response rows"
        )

    molecules = []
    for drug_id, smiles in zip(
        drugs[drug_id_column], drugs[smiles_column], strict=True
    ):
        try:
            molecules.append(smiles_to_mol(smiles))
        except ValueError as error:
            raise ValueError(f"Invalid SMILES for drug {drug_id!r}: {error}") from error
    return molecules, drugs[drug_id_column].to_numpy(copy=True)


def build_morgan_fingerprints(
    drugs: pd.DataFrame,
    *,
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_MORGAN_N_BITS,
    use_chirality: bool = DEFAULT_USE_CHIRALITY,
    drug_id_column: str = DRUG_ID_COLUMN,
    smiles_column: str = SMILES_COLUMN,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one Morgan bit vector per unique drug in unchanged row order."""
    molecules, drug_ids = _parse_drug_entities(
        drugs,
        drug_id_column=drug_id_column,
        smiles_column=smiles_column,
    )
    generator = _morgan_generator(
        radius=radius,
        n_bits=n_bits,
        use_chirality=use_chirality,
    )
    fingerprints = np.vstack(
        [_fingerprint_from_mol(molecule, generator, n_bits) for molecule in molecules]
    )
    return fingerprints, drug_ids


def _descriptors_from_mols(molecules: list[Mol]) -> np.ndarray:
    descriptors = np.asarray(
        [
            [calculator(molecule) for calculator in _DESCRIPTOR_CALCULATORS]
            for molecule in molecules
        ],
        dtype=np.float64,
    )
    if not np.isfinite(descriptors).all():
        raise ValueError("RDKit produced missing or non-finite molecular descriptors")
    return descriptors


def build_molecular_descriptors(
    drugs: pd.DataFrame,
    *,
    drug_id_column: str = DRUG_ID_COLUMN,
    smiles_column: str = SMILES_COLUMN,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ordered, finite descriptors for unique drugs in unchanged row order."""
    molecules, drug_ids = _parse_drug_entities(
        drugs,
        drug_id_column=drug_id_column,
        smiles_column=smiles_column,
    )
    return _descriptors_from_mols(molecules), drug_ids


def tanimoto_similarity(
    smiles_a: str,
    smiles_b: str,
    *,
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_MORGAN_N_BITS,
    use_chirality: bool = DEFAULT_USE_CHIRALITY,
) -> float:
    """Compare two molecules with RDKit Tanimoto similarity on Morgan bits."""
    generator = _morgan_generator(
        radius=radius,
        n_bits=n_bits,
        use_chirality=use_chirality,
    )
    fingerprint_a = generator.GetFingerprint(smiles_to_mol(smiles_a))
    fingerprint_b = generator.GetFingerprint(smiles_to_mol(smiles_b))
    return float(DataStructs.TanimotoSimilarity(fingerprint_a, fingerprint_b))


def pairwise_tanimoto_similarity(fingerprints: np.ndarray) -> np.ndarray:
    """Return all-by-all binary Tanimoto similarities for fingerprint rows."""
    fingerprints = np.asarray(fingerprints)
    if fingerprints.ndim != 2 or len(fingerprints) == 0:
        raise ValueError("Fingerprints must be a non-empty two-dimensional matrix")
    if not np.isin(fingerprints, [0, 1]).all():
        raise ValueError("Tanimoto input must contain binary fingerprint values")

    binary = fingerprints.astype(np.int32, copy=False)
    intersections = binary @ binary.T
    active_bits = binary.sum(axis=1)
    unions = active_bits[:, None] + active_bits[None, :] - intersections
    similarities = np.divide(
        intersections,
        unions,
        out=np.ones_like(intersections, dtype=np.float64),
        where=unions != 0,
    )
    return similarities


class DrugFeatureTransformer(TransformerMixin, BaseEstimator):
    """Combine deterministic Morgan bits with optionally scaled descriptors."""

    def __init__(
        self,
        *,
        radius: int = DEFAULT_MORGAN_RADIUS,
        n_bits: int = DEFAULT_MORGAN_N_BITS,
        use_chirality: bool = DEFAULT_USE_CHIRALITY,
        scale_descriptors: bool = False,
        drug_id_column: str = DRUG_ID_COLUMN,
        smiles_column: str = SMILES_COLUMN,
    ) -> None:
        self.radius = radius
        self.n_bits = n_bits
        self.use_chirality = use_chirality
        self.scale_descriptors = scale_descriptors
        self.drug_id_column = drug_id_column
        self.smiles_column = smiles_column

    def _components(
        self, drugs: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        molecules, drug_ids = _parse_drug_entities(
            drugs,
            drug_id_column=self.drug_id_column,
            smiles_column=self.smiles_column,
        )
        generator = _morgan_generator(
            radius=self.radius,
            n_bits=self.n_bits,
            use_chirality=self.use_chirality,
        )
        fingerprints = np.vstack(
            [
                _fingerprint_from_mol(molecule, generator, self.n_bits)
                for molecule in molecules
            ]
        )
        return fingerprints, _descriptors_from_mols(molecules), drug_ids

    def fit(self, drugs: pd.DataFrame, y: object = None) -> DrugFeatureTransformer:
        """Fit only optional continuous-descriptor scaling on training drugs."""
        _, descriptors, _ = self._components(drugs)
        self.descriptor_scaler_ = (
            StandardScaler().fit(descriptors) if self.scale_descriptors else None
        )
        self.is_fitted_ = True
        return self

    def transform(self, drugs: pd.DataFrame) -> np.ndarray:
        """Featurize any valid drug using fitted descriptor preprocessing only."""
        check_is_fitted(self, "is_fitted_")
        fingerprints, descriptors, _ = self._components(drugs)
        if self.descriptor_scaler_ is not None:
            descriptors = self.descriptor_scaler_.transform(descriptors)
        return np.hstack([fingerprints, descriptors])

    def get_feature_names_out(self) -> np.ndarray:
        """Return names for fixed Morgan-bit positions and descriptor columns."""
        check_is_fitted(self, "is_fitted_")
        fingerprint_names = [f"morgan_bit_{index}" for index in range(self.n_bits)]
        return np.asarray([*fingerprint_names, *DESCRIPTOR_NAMES], dtype=object)
