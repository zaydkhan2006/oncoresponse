import numpy as np
import pandas as pd
import pytest

from oncoresponse.features.drug import (
    DESCRIPTOR_NAMES,
    DrugFeatureTransformer,
    build_molecular_descriptors,
    build_morgan_fingerprints,
    canonicalize_smiles,
    morgan_fingerprint,
    molecular_descriptors,
    pairwise_tanimoto_similarity,
    smiles_to_mol,
    tanimoto_similarity,
)


@pytest.fixture
def drugs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "drug_id": ["ethanol", "ethylamine", "benzene"],
            "smiles": ["CCO", "CCN", "c1ccccc1"],
        }
    )


def test_valid_and_invalid_smiles_handling_is_explicit():
    assert smiles_to_mol("CCO").GetNumAtoms() == 3
    assert canonicalize_smiles("OCC") == "CCO"

    with pytest.raises(ValueError, match="could not parse"):
        smiles_to_mol("not-a-smiles")
    with pytest.raises(ValueError, match="non-empty string"):
        smiles_to_mol("")


def test_morgan_fingerprint_is_fixed_length_binary_and_deterministic():
    first = morgan_fingerprint("CCO", n_bits=128)
    second = morgan_fingerprint("CCO", n_bits=128)

    assert first.shape == (128,)
    assert set(np.unique(first)).issubset({0, 1})
    np.testing.assert_array_equal(first, second)


def test_drug_builders_preserve_canonical_entity_order(drugs):
    fingerprints, fingerprint_ids = build_morgan_fingerprints(drugs, n_bits=64)
    descriptors, descriptor_ids = build_molecular_descriptors(drugs)

    assert fingerprints.shape == (3, 64)
    assert descriptors.shape == (3, len(DESCRIPTOR_NAMES))
    assert fingerprint_ids.tolist() == drugs["drug_id"].tolist()
    assert descriptor_ids.tolist() == drugs["drug_id"].tolist()


def test_descriptor_names_values_and_order_are_stable():
    assert DESCRIPTOR_NAMES == (
        "molecular_weight",
        "logp",
        "tpsa",
        "h_bond_donors",
        "h_bond_acceptors",
        "rotatable_bonds",
        "ring_count",
        "heavy_atom_count",
    )
    values = molecular_descriptors("CCO")
    assert values.shape == (len(DESCRIPTOR_NAMES),)
    assert np.issubdtype(values.dtype, np.number)
    assert np.isfinite(values).all()


def test_repeated_drug_entities_are_rejected(drugs):
    repeated = pd.concat([drugs, drugs.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="unique drug entities"):
        build_morgan_fingerprints(repeated)


def test_unseen_drug_transforms_and_scaler_is_not_refit(drugs):
    transformer = DrugFeatureTransformer(n_bits=64, scale_descriptors=True)
    transformer.fit(drugs.iloc[:2])
    learned_mean = transformer.descriptor_scaler_.mean_.copy()
    unseen = pd.DataFrame({"drug_id": ["unseen"], "smiles": ["CC(=O)O"]})

    transformed = transformer.transform(unseen)

    assert transformed.shape == (1, 64 + len(DESCRIPTOR_NAMES))
    np.testing.assert_array_equal(transformer.descriptor_scaler_.mean_, learned_mean)


def test_ids_and_response_y_are_not_chemical_features():
    same_structure = pd.DataFrame(
        {
            "drug_id": ["first-id", "second-id"],
            "smiles": ["CCO", "CCO"],
            "Y": [-1000.0, 1000.0],
        }
    )
    transformer = DrugFeatureTransformer(n_bits=64).fit(
        pd.DataFrame({"drug_id": ["training"], "smiles": ["CCN"]}),
        y=np.array([999.0]),
    )

    features = transformer.transform(same_structure)

    np.testing.assert_array_equal(features[0], features[1])


def test_tanimoto_similarity_invariants(drugs):
    similarity_ab = tanimoto_similarity("CCO", "CCN", n_bits=128)
    similarity_ba = tanimoto_similarity("CCN", "CCO", n_bits=128)

    assert tanimoto_similarity("CCO", "CCO", n_bits=128) == 1.0
    assert similarity_ab == similarity_ba
    assert 0.0 <= similarity_ab <= 1.0

    fingerprints, _ = build_morgan_fingerprints(drugs, n_bits=128)
    matrix = pairwise_tanimoto_similarity(fingerprints)
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_array_equal(np.diag(matrix), 1.0)
    assert ((matrix >= 0.0) & (matrix <= 1.0)).all()
