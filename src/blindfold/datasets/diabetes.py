"""UCI Diabetes 130-US Hospitals for Years 1999-2008 (CC BY 4.0).

Strack et al., "Impact of HbA1c Measurement on Hospital Readmission Rates:
Analysis of 70,000 Clinical Database Patient Records", BioMed Research
International, 2014. https://archive.ics.uci.edu/dataset/296

Each row is one hospital encounter (`encounter_id`); `patient_nbr` identifies
the patient, and many patients have several encounters. Demographic columns,
weight and payer code are dropped before the data reaches the graph.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from blindfold.spec import DatasetSpec, prepare

URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
SHA256 = "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a"
CSV_NAME = "diabetic_data.csv"

SPEC = DatasetSpec(
    name="diabetes",
    id_column="encounter_id",
    entity_columns=("patient_nbr",),
    label_column="readmitted_30d",
    drop_columns=("race", "gender", "age", "weight", "payer_code"),
)


def fetch(raw_dir: Path | str, url: str = URL, sha256: str = SHA256) -> Path:
    """Download the dataset ZIP, verify its checksum and extract the encounter CSV."""
    raw_dir = Path(raw_dir)
    csv_path = raw_dir / CSV_NAME
    if csv_path.exists():
        return csv_path
    raw_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "dataset.zip"
        with urllib.request.urlopen(url) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != sha256:
            raise ValueError(f"checksum mismatch for {url}: got {digest}, expected {sha256}")
        with zipfile.ZipFile(archive) as zipped:
            with zipped.open(CSV_NAME) as source, csv_path.open("wb") as target:
                shutil.copyfileobj(source, target)
    return csv_path


def load(csv_path: Path | str) -> pd.DataFrame:
    """Read the encounter CSV, derive the 30-day readmission label and apply the spec."""
    df = pd.read_csv(csv_path, na_values="?", low_memory=False)
    df["readmitted_30d"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])
    return prepare(df, SPEC)
