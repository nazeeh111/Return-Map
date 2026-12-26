import cv2
import pytest

from returnmap.demo import DEMO_CONFIG, journey
from returnmap.mapper import Mapper


@pytest.fixture(autouse=True)
def repeatable():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)


@pytest.fixture
def mapped(tmp_path):
    path = tmp_path / "map.rmap"
    with Mapper(path, DEMO_CONFIG) as mapper:
        for frame in journey():
            report = mapper.process(frame)
            assert report["resident_pages"] <= DEMO_CONFIG.pages
            assert report["appearance_bytes"] <= DEMO_CONFIG.plan["resident_appearance"]
        assert mapper.evictions >= 2
    return path


def pytest_addoption(parser):
    parser.addoption("--spz-lib", help="path to an explicitly trusted optional SPZ test bridge")
