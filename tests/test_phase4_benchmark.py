import csv
import json
from pathlib import Path

import pytest

from experiments import benchmark


def test_phase4_creates_reproducible_datasets():
    datasets = benchmark.create_datasets()
    names = [dataset["name"] for dataset in datasets]
    assert "existing_grayscale_100" in names
    assert "uniform_small_64" in names
    assert "complex_medium_256" in names
    assert "simple_rgb_512" in names
    assert "jpeg_large_1024" in names
    assert "complex_rgb_1024" in names
    for dataset in datasets:
        assert dataset["path"].is_file()
        assert dataset["width"] > 0
        assert dataset["height"] > 0


@pytest.mark.parametrize("k,n", [(2,3),(3,5),(4,7),(5,10)])
def test_phase4_threshold_validation(tmp_path,k,n):
    source = tmp_path / "source.png"
    from PIL import Image
    Image.new("RGB",(32,32),(20,40,90)).save(source,"PNG")
    result = benchmark.test_valid_threshold_combinations(source,tmp_path/"shares",k,n)
    assert result["valid_reconstruction_successes"] == result["valid_combinations_tested"]
    assert result["sha256_match_count"] == result["valid_combinations_tested"]
    assert result["reconstruction_success_rate"] == 1.0
    assert result["insufficient_shares_rejected"] is True


def test_phase4_lossless_one_trial(tmp_path):
    from PIL import Image
    source = tmp_path / "lossless.png"
    Image.new("L",(32,32),127).save(source,"PNG")
    work = tmp_path/"work"
    result = benchmark.run_lossless(source,work,k=3,n=5)
    assert result["reconstruction_success"] is True
    assert result["exact_file_bytes_verified"] is True
    assert result["sha256_verified"] is True
    assert result["share_storage_bytes"] > 0
    assert result["protected_payload_bytes"] > 0
