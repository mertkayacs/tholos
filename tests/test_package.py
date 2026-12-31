from importlib.metadata import version

import tholos


def test_version():
    assert tholos.__version__ == version("tholos") == "0.6.0"  # x-release-please-version
