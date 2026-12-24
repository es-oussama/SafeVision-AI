import pytest

from src.detector import PPEDetector


@pytest.fixture(scope="session")
def detector():
    model = PPEDetector()
    model.warmup()
    return model
