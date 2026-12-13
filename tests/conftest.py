from pathlib import Path

import pytest

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample_connections.txt"


@pytest.fixture(scope="session")
def sample_path():
    return SAMPLE


@pytest.fixture(scope="session")
def sample_df(sample_path):
    from nids.data import load_nsl
    return load_nsl(sample_path)
