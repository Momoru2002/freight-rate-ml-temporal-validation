import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest

from src import data_loader


@pytest.fixture(scope="session")
def train():
    return data_loader.load_train()


@pytest.fixture(scope="session")
def validation():
    return data_loader.load_validation()


@pytest.fixture(scope="session")
def small_model(train):
    from src.train import fit_final
    return fit_final(train.sample(4000, random_state=0).sort_values("date"))
