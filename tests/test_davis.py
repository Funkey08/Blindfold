import hashlib

import pytest

from blindfold.datasets import davis

HEADER = "ID1\tX1\tID2\tX2\tY"
GEFITINIB = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
ROWS = [
    '11314340\t"Cc1[nH]nc2ccc(-c3cncc(OCC(N)Cc4ccccc4)c3)cc12"\t"AAK1"\t"MKKFFDSRREQ"\t43.0',
    '11314340\t"Cc1[nH]nc2ccc(-c3cncc(OCC(N)Cc4ccccc4)c3)cc12"\t"ABL1p"\t"MLEICLKLVGCK"\t10000.0',
    f'123631\t"{GEFITINIB}"\t"AAK1"\t"MKKFFDSRREQ"\t100.0',
    f'123631\t"{GEFITINIB}"\t"ABL1p"\t"MLEICLKLVGCK"\t120.5',
]


@pytest.fixture
def raw_tab(tmp_path):
    path = tmp_path / "davis.tab"
    path.write_text("\n".join([HEADER, *ROWS]) + "\n")
    return path


def test_each_row_is_a_drug_and_kinase_pair(raw_tab):
    df = davis.load(raw_tab)
    assert df["pair"].tolist() == ["11314340|AAK1", "11314340|ABL1p", "123631|AAK1", "123631|ABL1p"]
    assert df["drug"].tolist() == ["11314340", "11314340", "123631", "123631"]
    assert df["kinase"].tolist() == ["AAK1", "ABL1p", "AAK1", "ABL1p"]


def test_binding_means_a_dissociation_constant_of_at_most_100_nm(raw_tab):
    assert davis.load(raw_tab)["binds"].tolist() == [1, 0, 1, 0]


def test_the_raw_affinity_and_strings_never_reach_the_features(raw_tab):
    df = davis.load(raw_tab)
    features = davis.SPEC.features(df)
    for column in ("kd_nm", "smiles", "sequence", "binds", "drug", "kinase", "pair"):
        assert column not in features


def test_features_describe_the_molecule_and_the_protein(raw_tab):
    df = davis.load(raw_tab).set_index("pair")
    assert df.loc["123631|AAK1", "drug_Cl"] == 1
    assert df.loc["11314340|AAK1", "drug_Cl"] == 0
    assert df.loc["123631|AAK1", "drug_length"] == len(GEFITINIB)
    assert df.loc["11314340|AAK1", "kinase_K"] == pytest.approx(2 / 11)
    assert df.loc["11314340|AAK1", "kinase_length"] == 11


def test_rows_of_one_drug_share_its_descriptors(raw_tab):
    df = davis.load(raw_tab)
    drug_columns = [c for c in df.columns if c.startswith("drug_")]
    first, second = df.loc[df["drug"] == "11314340", drug_columns].to_numpy()
    assert (first == second).all()


def test_fetch_verifies_the_checksum(tmp_path, raw_tab):
    payload = raw_tab.read_bytes()
    path = davis.fetch(
        tmp_path / "raw", url=raw_tab.as_uri(), sha256=hashlib.sha256(payload).hexdigest()
    )
    assert path.read_bytes() == payload
    with pytest.raises(ValueError, match="checksum"):
        davis.fetch(tmp_path / "other", url=raw_tab.as_uri(), sha256="0" * 64)
    assert not (tmp_path / "other" / davis.FILE_NAME).exists()
