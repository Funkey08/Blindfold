"""DAVIS kinase inhibitor binding data, as packaged by the Therapeutics Data Commons.

Davis et al., "Comprehensive analysis of kinase inhibitor selectivity", Nature
Biotechnology 29, 1046-1051 (2011). The TDC copy (68 drugs, 379 kinases, every pair
measured) is hosted on Harvard Dataverse, doi:10.7910/DVN/21LKWG, under CC0 1.0.

Each row is one (drug, kinase) pair with a dissociation constant Kd in nM. A pair
"binds" when Kd <= 100 nM, that is pKd >= 7. Features are simple descriptors computed
from the strings without RDKit: atom, bond and ring counts for the drug's SMILES and
amino-acid composition for the kinase's sequence. They are crude on purpose; the
point is to show what a split does to a score, not to set a binding benchmark.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from blindfold.datasets.download import download
from blindfold.spec import DatasetSpec, prepare

URL = "https://dataverse.harvard.edu/api/access/datafile/5219748"
SHA256 = "6d4c6809dcb7c5da2b91a32d594d6935b75484940bde4d18055eb5e1059262f4"
FILE_NAME = "davis.tab"
THRESHOLD_NM = 100.0

SPEC = DatasetSpec(
    name="davis",
    id_column="pair",
    entity_columns=("drug", "kinase"),
    label_column="binds",
    drop_columns=("kd_nm", "smiles", "sequence"),
)

SMILES_TOKENS = {
    "C": r"C(?!l)",
    "c": r"c",
    "N": r"N(?!a)",
    "n": r"n",
    "O": r"O",
    "o": r"o",
    "S": r"S(?!i)",
    "s": r"s",
    "P": r"P",
    "F": r"F",
    "Cl": r"Cl",
    "Br": r"Br",
    "I": r"I",
    "double": r"=",
    "triple": r"#",
    "branch": r"\(",
    "bracket": r"\[",
    "chiral": r"@",
    "charge_pos": r"\+",
    "charge_neg": r"-(?=\d*\])",
}
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def smiles_descriptors(smiles: str) -> dict[str, float]:
    """Atom, bond, branch and ring counts read straight from a SMILES string."""
    out: dict[str, float] = {
        f"drug_{name}": float(len(re.findall(pattern, smiles)))
        for name, pattern in SMILES_TOKENS.items()
    }
    bare = re.sub(r"\[[^\]]*\]", "*", smiles)
    out["drug_rings"] = len(re.findall(r"%\d\d|\d", bare)) / 2
    out["drug_length"] = float(len(smiles))
    return out


def sequence_descriptors(sequence: str) -> dict[str, float]:
    """Amino-acid composition and length of a protein sequence."""
    length = len(sequence)
    out = {f"kinase_{aa}": sequence.count(aa) / length for aa in AMINO_ACIDS}
    out["kinase_length"] = float(length)
    return out


def fetch(raw_dir: Path | str, url: str = URL, sha256: str = SHA256) -> Path:
    """Download the TDC DAVIS table once and verify its checksum."""
    target = Path(raw_dir) / FILE_NAME
    if target.exists():
        return target
    return download(url, sha256, target)


def load(path: Path | str) -> pd.DataFrame:
    """Read the table, derive the binding label and descriptors, and apply the spec."""
    df = pd.read_csv(path, sep="\t", dtype={"ID1": str, "ID2": str}).rename(
        columns={"ID1": "drug", "X1": "smiles", "ID2": "kinase", "X2": "sequence", "Y": "kd_nm"}
    )
    df.insert(0, "pair", df["drug"] + "|" + df["kinase"])
    df["binds"] = (df["kd_nm"] <= THRESHOLD_NM).astype(int)
    drugs = {s: smiles_descriptors(s) for s in df["smiles"].unique()}
    kinases = {s: sequence_descriptors(s) for s in df["sequence"].unique()}
    features = pd.concat(
        [
            pd.DataFrame([drugs[s] for s in df["smiles"]], index=df.index),
            pd.DataFrame([kinases[s] for s in df["sequence"]], index=df.index),
        ],
        axis=1,
    )
    return prepare(pd.concat([df, features], axis=1), SPEC)
