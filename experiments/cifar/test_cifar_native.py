"""Unit tests for each C++ stage, independent of datasets and published weights."""

import subprocess
import sys
from pathlib import Path

import pytest

SOURCES = sorted(Path(__file__).with_name("native").glob("test_*.cpp"))


@pytest.mark.skipif(sys.platform != "darwin", reason="The local backend uses Apple Accelerate")
@pytest.mark.parametrize("source", SOURCES, ids=lambda path: path.stem)
def test_native_stage(source, tmp_path):
    binary = tmp_path / source.stem
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-O3",
            "-DACCELERATE_NEW_LAPACK",
            "-framework",
            "Accelerate",
            source,
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
