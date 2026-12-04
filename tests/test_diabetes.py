import hashlib
import io
import zipfile

import pytest

from blindfold.datasets import diabetes

HEADER = (
    "encounter_id,patient_nbr,race,gender,age,weight,admission_type_id,discharge_disposition_id,"
    "admission_source_id,time_in_hospital,payer_code,medical_specialty,num_lab_procedures,"
    "num_procedures,num_medications,number_outpatient,number_emergency,number_inpatient,diag_1,"
    "diag_2,diag_3,number_diagnoses,max_glu_serum,A1Cresult,metformin,repaglinide,nateglinide,"
    "chlorpropamide,glimepiride,acetohexamide,glipizide,glyburide,tolbutamide,pioglitazone,"
    "rosiglitazone,acarbose,miglitol,troglitazone,tolazamide,examide,citoglipton,insulin,"
    "glyburide-metformin,glipizide-metformin,glimepiride-pioglitazone,metformin-rosiglitazone,"
    "metformin-pioglitazone,change,diabetesMed,readmitted"
)
DRUGS = ",".join(["No"] * 23)
ROWS = [
    f"1,100,Caucasian,Female,[50-60),?,1,1,7,3,MC,?,41,0,12,0,0,0,250.83,401,428,9,None,None,{DRUGS},No,Yes,<30",
    f"2,100,Caucasian,Female,[50-60),?,1,1,7,5,MC,Cardiology,30,1,15,0,1,1,428,250,?,8,None,>7,{DRUGS},Ch,Yes,NO",
    f"3,200,?,Male,[70-80),?,2,3,1,2,?,?,12,0,7,1,0,0,786,250.01,414,5,None,None,{DRUGS},No,No,>30",
]


@pytest.fixture
def raw_csv(tmp_path):
    path = tmp_path / "diabetic_data.csv"
    path.write_text("\r\n".join([HEADER, *ROWS]) + "\r\n")
    return path


def test_load_derives_a_binary_30_day_readmission_label(raw_csv):
    df = diabetes.load(raw_csv)
    assert df["readmitted_30d"].tolist() == [1, 0, 0]
    assert "readmitted" not in df.columns


def test_load_drops_demographics_weight_and_payer_code(raw_csv):
    df = diabetes.load(raw_csv)
    for column in ("race", "gender", "age", "weight", "payer_code"):
        assert column not in df.columns


def test_load_reads_question_marks_as_missing(raw_csv):
    df = diabetes.load(raw_csv)
    assert df["medical_specialty"].isna().tolist() == [True, False, True]


def test_load_keys_rows_by_encounter_and_entities_by_patient(raw_csv):
    df = diabetes.load(raw_csv)
    assert df["encounter_id"].tolist() == ["1", "2", "3"]
    assert df["patient_nbr"].tolist() == ["100", "100", "200"]


def _zip_bytes(csv_text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("diabetic_data.csv", csv_text)
    return buffer.getvalue()


def test_fetch_downloads_verifies_and_extracts(tmp_path):
    payload = _zip_bytes("\r\n".join([HEADER, *ROWS]))
    source = tmp_path / "source.zip"
    source.write_bytes(payload)
    csv_path = diabetes.fetch(
        tmp_path / "raw",
        url=source.as_uri(),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    assert csv_path.name == "diabetic_data.csv"
    assert len(diabetes.load(csv_path)) == 3


def test_fetch_refuses_a_download_with_the_wrong_checksum(tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(_zip_bytes(HEADER))
    with pytest.raises(ValueError, match="checksum"):
        diabetes.fetch(tmp_path / "raw", url=source.as_uri(), sha256="0" * 64)
