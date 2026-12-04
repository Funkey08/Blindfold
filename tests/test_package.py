from pathlib import Path

import tomllib

import blindfold


def test_package_version_matches_pyproject():
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert blindfold.__version__ == pyproject["project"]["version"]
