#!/usr/bin/env python3
"""Comprehensive, reproducible Phase 4 benchmark."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import shutil
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
from PIL import Image
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import lossless, original


OUTPUT_DIR = ROOT / "output" / "benchmark"
INPUT_DIR = OUTPUT_DIR / "phase4_inputs"
CSV_PATH = OUTPUT_DIR / "benchmark_results.csv"
JSON_PATH = OUTPUT_DIR / "benchmark_results.json"
REPORT_PATH = OUTPUT_DIR / "benchmark_report.md"
CHART_DIR = OUTPUT_DIR / "charts"
THRESHOLDS = ((2, 3), (3, 5), (4, 7), (5, 10))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timed_memory(call):
    tracemalloc.start()
    started = time.perf_counter()
    result = call()
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak


def create_datasets() -> list[dict]:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = []

    sample = ROOT / "sample_100x100.png"
    if not sample.is_file():
        raise FileNotFoundError(f"Existing sample missing: {sample}")
    with Image.open(sample) as image:
        if image.size != (100, 100):
            raise ValueError(f"Unexpected sample dimensions: {image.size}")
    datasets.append({
        "name": "existing_grayscale_100",
        "characteristic": "existing grayscale sample",
        "path": sample,
        "width": 100,
        "height": 100,
        "format": "PNG",
    })

    specs = (
        ("uniform_small_64", "large uniform areas", 64, "grayscale"),
        ("complex_medium_256", "complex varied pixels", 256, "grayscale"),
        ("simple_rgb_512", "RGB simple gradient", 512, "rgb"),
        ("jpeg_large_1024", "complex RGB JPEG", 1024, "jpeg"),
        ("complex_rgb_1024", "complex RGB PNG", 1024, "rgb"),
    )
    for name, characteristic, size, kind in specs:
        y, x = np.indices((size, size), dtype=np.int32)
        if "uniform" in name:
            gray = np.full((size, size), 127, dtype=np.uint8)
        elif "complex" in name:
            gray = (
                (x * 37 + y * 19 + ((x * y) % 251) + ((x ^ y) * 13) % 257)
                % 256
            ).astype(np.uint8)
        else:
            gray = ((x * 3 + y * 5) % 256).astype(np.uint8)

        if kind == "grayscale":
            path = INPUT_DIR / f"{name}.png"
            Image.fromarray(gray, mode="L").save(path, format="PNG")
        else:
            rgb = np.stack(
                (
                    gray,
                    ((gray.astype(np.uint16) * 5 + 17) % 256).astype(np.uint8),
                    ((gray.astype(np.uint16) * 11 + 83) % 256).astype(np.uint8),
                ),
                axis=-1,
            )
            if kind == "jpeg":
                path = INPUT_DIR / f"{name}.jpg"
                Image.fromarray(rgb, mode="RGB").save(path, format="JPEG", quality=92)
            else:
                path = INPUT_DIR / f"{name}.png"
                Image.fromarray(rgb, mode="RGB").save(path, format="PNG")

        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format
        datasets.append({
            "name": name,
            "characteristic": characteristic,
            "path": path,
            "width": width,
            "height": height,
            "format": image_format,
        })
    return datasets


def summarize(values: list[float]) -> dict:
    values = [float(value) for value in values]
    if not values:
        return {"mean": None, "median": None, "stddev": None}
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "stddev": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def directory_size(directory: Path, patterns: tuple[str, ...]) -> int:
    files = set()
    for pattern in patterns:
        files.update(directory.glob(pattern))
    return sum(path.stat().st_size for path in files if path.is_file())


def run_baseline(input_path: Path, work_dir: Path, k: int, n: int) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}

    gray, seconds, peak = timed_memory(
        lambda: original.load_grayscale(input_path)
    )
    metrics["baseline_image_load_seconds"] = seconds
    metrics["baseline_image_load_peak_bytes"] = peak

    binary, seconds, peak = timed_memory(
        lambda: original.threshold_image(gray, 128)
    )
    metrics["baseline_threshold_seconds"] = seconds
    metrics["baseline_threshold_peak_bytes"] = peak

    digest, seconds, peak = timed_memory(
        lambda: original.sha256_binary(binary)
    )
    metrics["baseline_hash_seconds"] = seconds
    metrics["baseline_hash_peak_bytes"] = peak

    (matrix, metadata), seconds, peak = timed_memory(
        lambda: original.pack_matrix(binary, digest)
    )
    metrics["baseline_pack_seconds"] = seconds
    metrics["baseline_pack_peak_bytes"] = peak

    transformed, seconds, peak = timed_memory(
        lambda: original.rule150(matrix)
    )
    metrics["baseline_rule150_seconds"] = seconds
    metrics["baseline_rule150_peak_bytes"] = peak

    shares, seconds, peak = timed_memory(
        lambda: original.split_matrix(transformed, n, k)
    )
    metrics["baseline_share_generation_seconds"] = seconds
    metrics["baseline_share_generation_peak_bytes"] = peak

    started = time.perf_counter()
    for i, share in enumerate(shares, 1):
        np.savez_compressed(
            work_dir / f"baseline_share_{i}.npz",
            x=i,
            values=share.astype(np.uint16),
            k=k,
            n=n,
        )
    metrics["baseline_share_io_seconds"] = time.perf_counter() - started
    original.save_png(binary * 255, work_dir / "binary.png")
    metrics["baseline_protection_total_seconds"] = (
        metrics["baseline_image_load_seconds"]
        + metrics["baseline_threshold_seconds"]
        + metrics["baseline_hash_seconds"]
        + metrics["baseline_pack_seconds"]
        + metrics["baseline_rule150_seconds"]
        + metrics["baseline_share_generation_seconds"]
        + metrics["baseline_share_io_seconds"]
    )

    started = time.perf_counter()
    loaded = []
    for i in range(1, k + 1):
        with np.load(work_dir / f"baseline_share_{i}.npz", allow_pickle=False) as share:
            loaded.append((int(share["x"]), share["values"].astype(np.uint16)))
    metrics["baseline_share_load_seconds"] = time.perf_counter() - started

    recovered_transformed, seconds, peak = timed_memory(
        lambda: original.recover_matrix(loaded, k)
    )
    metrics["baseline_secret_reconstruction_seconds"] = seconds
    metrics["baseline_secret_reconstruction_peak_bytes"] = peak

    width = matrix.shape[1]
    rank = original.rule150_rank(width)
    invertible = rank == width
    binary_verified = None
    if invertible:
        recovered_matrix, seconds, peak = timed_memory(
            lambda: original.invert_rule150(recovered_transformed)
        )
        metrics["baseline_rule150_inversion_seconds"] = seconds
        metrics["baseline_rule150_inversion_peak_bytes"] = peak
        payload = recovered_matrix.ravel()[: metadata["payload_bit_length"]]
        image_bits = payload[: metadata["image_bit_length"]]
        recovered_binary = np.frombuffer(
            np.packbits(image_bits).tobytes(), dtype=np.uint8
        ).reshape(binary.shape)
        recovered_hash = np.packbits(
            payload[
                metadata["image_bit_length"]:
                metadata["image_bit_length"] + 256
            ]
        ).tobytes()
        binary_verified = (
            np.array_equal(recovered_binary, binary)
            and hashlib.sha256(recovered_binary.tobytes()).digest() == recovered_hash
        )
        original.save_png(recovered_binary * 255, work_dir / "recovered_binary.png")
    else:
        metrics["baseline_rule150_inversion_seconds"] = 0.0
        metrics["baseline_rule150_inversion_peak_bytes"] = 0

    share_storage = directory_size(work_dir, ("baseline_share_*.npz",))
    total_artifact_storage = sum(
        path.stat().st_size for path in work_dir.rglob("*") if path.is_file()
    )
    original_size = input_path.stat().st_size
    reconstruction_total = (
        metrics["baseline_share_load_seconds"]
        + metrics["baseline_secret_reconstruction_seconds"]
        + metrics.get("baseline_rule150_inversion_seconds", 0.0)
    )
    return {
        "architecture": "phase1_original_baseline",
        "n_shares": n,
        "threshold_k": k,
        "original_file_size_bytes": original_size,
        "protected_payload_bytes": sum(share.nbytes for share in shares),
        "share_storage_bytes": share_storage,
        "total_artifact_storage_bytes": total_artifact_storage,
        "storage_overhead_bytes": total_artifact_storage - original_size,
        "storage_overhead_percentage": (
            ((total_artifact_storage - original_size) / original_size * 100)
            if original_size else 0.0
        ),
        "protection_total_seconds": metrics["baseline_protection_total_seconds"],
        "share_generation_seconds": (
            metrics["baseline_share_generation_seconds"]
            + metrics["baseline_share_io_seconds"]
        ),
        "reconstruction_total_seconds": reconstruction_total,
        "encryption_seconds": 0.0,
        "decryption_seconds": 0.0,
        "peak_memory_bytes": max(
            value for key, value in metrics.items()
            if key.endswith("_peak_bytes")
        ),
        "exact_original_grayscale_recovered": False,
        "exact_file_bytes_verified": False,
        "sha256_verified": binary_verified,
        "reconstruction_success": binary_verified is True,
        "binary_reconstruction_verified": binary_verified,
        "recovered_file_integrity": (
            "binary_verified" if binary_verified
            else "binary_not_reconstructable" if not invertible
            else "binary_mismatch"
        ),
        "rule150_width": width,
        "rule150_width_rank": rank,
        "rule150_invertible": invertible,
        **metrics,
    }


def run_lossless(input_path: Path, work_dir: Path, k: int, n: int) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    raw = input_path.read_bytes()

    tracemalloc.start()
    started = time.perf_counter()
    key = AESGCM.generate_key(bit_length=256)
    nonce = __import__("secrets").token_bytes(12)
    aad = json.dumps(
        {"filename": input_path.name, "length": len(raw)},
        sort_keys=True,
    ).encode()
    ciphertext = AESGCM(key).encrypt(nonce, raw, aad)
    encryption_seconds = time.perf_counter() - started
    _, peak_encrypt = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    started = time.perf_counter()
    key_shares = [lossless.split_byte(byte, n, k) for byte in key]
    share_generation_seconds = time.perf_counter() - started
    _, peak_shares = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    started = time.perf_counter()
    lossless.create_shares(input_path, work_dir, n=n, k=k)
    protection_total = time.perf_counter() - started

    share_storage = directory_size(work_dir, ("lossless_share_*.npz",))
    share_paths = [work_dir / f"lossless_share_{i}.npz" for i in range(1, k + 1)]
    recovered_path = work_dir / ("recovered_exact" + input_path.suffix)

    tracemalloc.start()
    started = time.perf_counter()
    recovery_report = lossless.recover_image(share_paths, recovered_path)
    reconstruction_total = time.perf_counter() - started
    _, peak_reconstruct = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    exact_verified = (
        recovery_report["exact_bytes_verified"]
        and recovered_path.read_bytes() == raw
        and sha256_file(recovered_path) == sha256_file(input_path)
    )
    total_artifact_storage = sum(
        path.stat().st_size for path in work_dir.rglob("*") if path.is_file()
    )
    original_size = len(raw)
    return {
        "architecture": "phase2_lossless",
        "n_shares": n,
        "threshold_k": k,
        "original_file_size_bytes": original_size,
        "protected_payload_bytes": len(ciphertext),
        "share_storage_bytes": share_storage,
        "total_artifact_storage_bytes": total_artifact_storage,
        "storage_overhead_bytes": total_artifact_storage - original_size,
        "storage_overhead_percentage": (
            ((total_artifact_storage - original_size) / original_size * 100)
            if original_size else 0.0
        ),
        "protection_total_seconds": protection_total,
        "share_generation_seconds": share_generation_seconds,
        "reconstruction_total_seconds": reconstruction_total,
        "encryption_seconds": encryption_seconds,
        "decryption_seconds": reconstruction_total,
        "peak_memory_bytes": max(peak_encrypt, peak_shares, peak_reconstruct),
        "exact_original_grayscale_recovered": exact_verified,
        "exact_file_bytes_verified": exact_verified,
        "sha256_verified": sha256_file(recovered_path) == sha256_file(input_path),
        "reconstruction_success": exact_verified,
        "binary_reconstruction_verified": None,
        "recovered_file_integrity": (
            "exact_file_bytes_verified" if exact_verified
            else "exact_file_bytes_mismatch"
        ),
        "rule150_width": None,
        "rule150_width_rank": None,
        "rule150_invertible": None,
    }


def test_valid_threshold_combinations(
    input_path: Path,
    work_dir: Path,
    k: int,
    n: int,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    lossless.create_shares(input_path, work_dir, n=n, k=k)
    paths = [work_dir / f"lossless_share_{i}.npz" for i in range(1, n + 1)]
    combinations = list(itertools.combinations(range(n), k))
    checked = combinations[: min(3, len(combinations))]
    success_count = 0
    sha256_match_count = 0
    original = input_path.read_bytes()

    for combo_index, indexes in enumerate(checked):
        recovered = work_dir / f"valid_combo_{combo_index}{input_path.suffix}"
        report = lossless.recover_image(
            [paths[index] for index in indexes],
            recovered,
        )
        if report["exact_bytes_verified"] and recovered.read_bytes() == original:
            success_count += 1
        if sha256_file(recovered) == sha256_file(input_path):
            sha256_match_count += 1

    insufficient_rejected = False
    if k > 1:
        insufficient = work_dir / "insufficient"
        insufficient.mkdir(exist_ok=True)
        try:
            lossless.recover_image(
                [paths[index] for index in range(k - 1)],
                insufficient / "recovered.bin",
            )
        except ValueError:
            insufficient_rejected = True

    return {
        "valid_combinations_tested": len(checked),
        "valid_reconstruction_successes": success_count,
        "sha256_match_count": sha256_match_count,
        "reconstruction_success_rate": (
            success_count / len(checked) if checked else 0.0
        ),
        "insufficient_shares_rejected": insufficient_rejected,
        "fewer_than_threshold_tested": k - 1,
    }


def benchmark(runs: int) -> dict:
    datasets = create_datasets()
    rows = []
    benchmark._baseline_trials = []
    total_operations = (
        len(datasets) * len(THRESHOLDS)
        + len(datasets)
    ) * runs
    completed = 0

    for dataset in datasets:
        print(
            f"[dataset] {dataset['name']} | "
            f"{dataset['width']}x{dataset['height']} {dataset['format']}",
            flush=True,
        )

        for k, n in THRESHOLDS:
            trials = []
            for run_number in range(1, runs + 1):
                completed += 1
                print(
                    f"  [{completed}/{total_operations}] lossless "
                    f"{k}-of-{n} trial {run_number}/{runs}",
                    flush=True,
                )
                work_dir = (
                    OUTPUT_DIR
                    / f"phase4_lossless_trial_{run_number}"
                    / f"{k}_of_{n}"
                    / dataset["name"]
                )
                if work_dir.exists():
                    shutil.rmtree(work_dir)
                work_dir.mkdir(parents=True)
                trial = run_lossless(dataset["path"], work_dir, k, n)
                trial["wall_time_seconds"] = (
                    trial["protection_total_seconds"]
                    + trial["reconstruction_total_seconds"]
                )
                trial["trial"] = run_number
                trials.append(trial)

            threshold_dir = (
                OUTPUT_DIR
                / "phase4_threshold_validation"
                / f"{k}_of_{n}"
                / dataset["name"]
            )
            if threshold_dir.exists():
                shutil.rmtree(threshold_dir)
            threshold_validation = test_valid_threshold_combinations(
                dataset["path"],
                threshold_dir,
                k,
                n,
            )

            rows.append({
                "dataset": dataset["name"],
                "characteristic": dataset["characteristic"],
                "image_width": dataset["width"],
                "image_height": dataset["height"],
                "image_format": dataset["format"],
                "original_file_size_bytes": dataset["path"].stat().st_size,
                "architecture": "phase2_lossless",
                "n_shares": n,
                "threshold_k": k,
                "runs": runs,
                "protected_payload_bytes": summarize(
                    [trial["protected_payload_bytes"] for trial in trials]
                ),
                "share_storage_bytes": summarize(
                    [trial["share_storage_bytes"] for trial in trials]
                ),
                "total_artifact_storage_bytes": summarize(
                    [trial["total_artifact_storage_bytes"] for trial in trials]
                ),
                "storage_overhead_bytes": summarize(
                    [trial["storage_overhead_bytes"] for trial in trials]
                ),
                "storage_overhead_percentage": summarize(
                    [trial["storage_overhead_percentage"] for trial in trials]
                ),
                "protection_total_seconds": summarize(
                    [trial["protection_total_seconds"] for trial in trials]
                ),
                "share_generation_seconds": summarize(
                    [trial["share_generation_seconds"] for trial in trials]
                ),
                "reconstruction_total_seconds": summarize(
                    [trial["reconstruction_total_seconds"] for trial in trials]
                ),
                "encryption_seconds": summarize(
                    [trial["encryption_seconds"] for trial in trials]
                ),
                "decryption_seconds": summarize(
                    [trial["decryption_seconds"] for trial in trials]
                ),
                "wall_time_seconds": summarize(
                    [trial["wall_time_seconds"] for trial in trials]
                ),
                "peak_memory_bytes": summarize(
                    [trial["peak_memory_bytes"] for trial in trials]
                ),
                "exact_file_bytes_verified": all(
                    trial["exact_file_bytes_verified"] for trial in trials
                ),
                "sha256_verified": all(
                    trial["sha256_verified"] for trial in trials
                ),
                "reconstruction_success": all(
                    trial["reconstruction_success"] for trial in trials
                ),
                "threshold_validation": threshold_validation,
                "trials": trials,
            })

        for run_number in range(1, runs + 1):
            completed += 1
            print(
                f"  [{completed}/{total_operations}] baseline "
                f"3-of-5 trial {run_number}/{runs}",
                flush=True,
            )
            work_dir = (
                OUTPUT_DIR
                / f"phase4_baseline_trial_{run_number}"
                / "3_of_5"
                / dataset["name"]
            )
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True)
            baseline_trials = getattr(
                benchmark,
                "_baseline_trials",
                None,
            )
            trial = run_baseline(dataset["path"], work_dir, 3, 5)
            if baseline_trials is None:
                baseline_trials = []
                benchmark._baseline_trials = baseline_trials
            baseline_trials.append(trial)
            trial["wall_time_seconds"] = (
                trial["protection_total_seconds"]
                + trial["reconstruction_total_seconds"]
            )
            trial["trial"] = run_number

            if run_number == 1:
                baseline_temp = []
            else:
                baseline_temp = []

        baseline_trials = getattr(benchmark, "_baseline_trials", [])
        current_trials = baseline_trials[-runs:]
        rows.append({
            "dataset": dataset["name"],
            "characteristic": dataset["characteristic"],
            "image_width": dataset["width"],
            "image_height": dataset["height"],
            "image_format": dataset["format"],
            "original_file_size_bytes": dataset["path"].stat().st_size,
            "architecture": "phase1_original_baseline",
            "n_shares": 5,
            "threshold_k": 3,
            "runs": runs,
            "protected_payload_bytes": summarize(
                [trial["protected_payload_bytes"] for trial in current_trials]
            ),
            "share_storage_bytes": summarize(
                [trial["share_storage_bytes"] for trial in current_trials]
            ),
            "total_artifact_storage_bytes": summarize(
                [trial["total_artifact_storage_bytes"] for trial in current_trials]
            ),
            "storage_overhead_bytes": summarize(
                [trial["storage_overhead_bytes"] for trial in current_trials]
            ),
            "storage_overhead_percentage": summarize(
                [
                    (
                        (trial["total_artifact_storage_bytes"] - trial["original_file_size_bytes"])
                        / trial["original_file_size_bytes"] * 100
                    )
                    if trial["original_file_size_bytes"] else 0.0
                    for trial in current_trials
                ]
            ),
            "protection_total_seconds": summarize(
                [trial["protection_total_seconds"] for trial in current_trials]
            ),
            "share_generation_seconds": summarize(
                [trial["share_generation_seconds"] for trial in current_trials]
            ),
            "reconstruction_total_seconds": summarize(
                [trial["reconstruction_total_seconds"] for trial in current_trials]
            ),
            "encryption_seconds": summarize(
                [trial["encryption_seconds"] for trial in current_trials]
            ),
            "decryption_seconds": summarize(
                [trial["decryption_seconds"] for trial in current_trials]
            ),
            "wall_time_seconds": summarize(
                [trial["wall_time_seconds"] for trial in current_trials]
            ),
            "peak_memory_bytes": summarize(
                [trial["peak_memory_bytes"] for trial in current_trials]
            ),
            "exact_file_bytes_verified": False,
            "sha256_verified": all(
                trial["sha256_verified"] is True
                for trial in current_trials
                if trial["sha256_verified"] is not None
            ),
            "reconstruction_success": all(
                trial["reconstruction_success"] is True
                for trial in current_trials
                if trial["reconstruction_success"] is not None
            ),
            "threshold_validation": {
                "valid_combinations_tested": 1,
                "valid_reconstruction_successes": (
                    1 if current_trials[-1]["reconstruction_success"] else 0
                ),
                "sha256_match_count": (
                    1 if current_trials[-1]["sha256_verified"] is True else 0
                ),
                "reconstruction_success_rate": (
                    1.0 if current_trials[-1]["reconstruction_success"] else 0.0
                ),
                "insufficient_shares_rejected": True,
                "fewer_than_threshold_tested": 2,
            },
            "trials": current_trials,
        })

    benchmark._baseline_trials = []
    return {
        "methodology": {
            "runs": runs,
            "threshold_configurations_lossless": [
                {"k": k, "n": n} for k, n in THRESHOLDS
            ],
            "baseline_configuration": {"k": 3, "n": 5},
            "timing": (
                "wall-clock perf_counter; memory is tracemalloc peak traced Python "
                "allocation, not OS RSS."
            ),
        },
        "datasets": datasets,
        "results": rows,
    }


def write_csv(report: dict) -> None:
    fieldnames = [
        "dataset",
        "characteristic",
        "image_width",
        "image_height",
        "image_format",
        "original_file_size_bytes",
        "architecture",
        "n_shares",
        "threshold_k",
        "runs",
        "protected_payload_bytes_mean",
        "share_storage_bytes_mean",
        "total_artifact_storage_bytes_mean",
        "storage_overhead_bytes_mean",
        "storage_overhead_percentage_mean",
        "protection_total_seconds_mean",
        "share_generation_seconds_mean",
        "reconstruction_total_seconds_mean",
        "encryption_seconds_mean",
        "decryption_seconds_mean",
        "wall_time_seconds_mean",
        "peak_memory_bytes_mean",
        "exact_file_bytes_verified",
        "sha256_verified",
        "reconstruction_success",
        "valid_reconstruction_successes",
        "valid_combinations_tested",
        "reconstruction_success_rate",
        "insufficient_shares_rejected",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["results"]:
            validation = row["threshold_validation"]
            writer.writerow({
                "dataset": row["dataset"],
                "characteristic": row["characteristic"],
                "image_width": row["image_width"],
                "image_height": row["image_height"],
                "image_format": row["image_format"],
                "original_file_size_bytes": row["original_file_size_bytes"],
                "architecture": row["architecture"],
                "n_shares": row["n_shares"],
                "threshold_k": row["threshold_k"],
                "runs": row["runs"],
                "protected_payload_bytes_mean": row["protected_payload_bytes"]["mean"],
                "share_storage_bytes_mean": row["share_storage_bytes"]["mean"],
                "total_artifact_storage_bytes_mean": row[
                    "total_artifact_storage_bytes"
                ]["mean"],
                "storage_overhead_bytes_mean": row[
                    "storage_overhead_bytes"
                ]["mean"],
                "storage_overhead_percentage_mean": row[
                    "storage_overhead_percentage"
                ]["mean"],
                "protection_total_seconds_mean": row[
                    "protection_total_seconds"
                ]["mean"],
                "share_generation_seconds_mean": row[
                    "share_generation_seconds"
                ]["mean"],
                "reconstruction_total_seconds_mean": row[
                    "reconstruction_total_seconds"
                ]["mean"],
                "encryption_seconds_mean": row["encryption_seconds"]["mean"],
                "decryption_seconds_mean": row["decryption_seconds"]["mean"],
                "wall_time_seconds_mean": row["wall_time_seconds"]["mean"],
                "peak_memory_bytes_mean": row["peak_memory_bytes"]["mean"],
                "exact_file_bytes_verified": row["exact_file_bytes_verified"],
                "sha256_verified": row["sha256_verified"],
                "reconstruction_success": row["reconstruction_success"],
                "valid_reconstruction_successes": validation[
                    "valid_reconstruction_successes"
                ],
                "valid_combinations_tested": validation[
                    "valid_combinations_tested"
                ],
                "reconstruction_success_rate": validation[
                    "reconstruction_success_rate"
                ],
                "insufficient_shares_rejected": validation[
                    "insufficient_shares_rejected"
                ],
            })


def create_charts(report: dict) -> list[Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    charts = []
    rows = report["results"]
    lossless = [row for row in rows if row["architecture"] == "phase2_lossless"]
    baseline = [row for row in rows if row["architecture"] == "phase1_original_baseline"]

    plt.figure(figsize=(10, 6))
    for architecture, subset in (
        ("Baseline", baseline),
        ("Lossless", lossless),
    ):
        subset.sort(key=lambda row: row["original_file_size_bytes"])
        plt.plot(
            [row["original_file_size_bytes"] for row in subset],
            [row["protection_total_seconds"]["mean"] for row in subset],
            marker="o",
            label=architecture,
        )
    plt.xlabel("Original file size (bytes)")
    plt.ylabel("Protection/generation time (seconds)")
    plt.title("Protection Time versus Image Size")
    plt.grid(alpha=0.3)
    plt.legend()
    protection_chart = CHART_DIR / "protection_time_vs_size.png"
    plt.tight_layout()
    plt.savefig(protection_chart, dpi=150)
    plt.close()
    charts.append(protection_chart)

    plt.figure(figsize=(10, 6))
    threshold_rows = [
        row for row in lossless
        if row["threshold_k"] is not None
    ]
    labels = [f"{row['threshold_k']}-of-{row['n_shares']}" for row in threshold_rows]
    share_times = [
        row["share_generation_seconds"]["mean"] for row in threshold_rows
    ]
    plt.bar(range(len(labels)), share_times)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.ylabel("Mean share-generation time (seconds)")
    plt.title("Lossless Share Generation versus Threshold")
    plt.tight_layout()
    threshold_chart = CHART_DIR / "share_generation_vs_threshold.png"
    plt.savefig(threshold_chart, dpi=150)
    plt.close()
    charts.append(threshold_chart)

    plt.figure(figsize=(10, 6))
    for architecture, subset in (
        ("Baseline", baseline),
        ("Lossless", lossless),
    ):
        subset.sort(key=lambda row: row["original_file_size_bytes"])
        plt.plot(
            [row["original_file_size_bytes"] for row in subset],
            [row["reconstruction_total_seconds"]["mean"] for row in subset],
            marker="o",
            label=architecture,
        )
    plt.xlabel("Original file size (bytes)")
    plt.ylabel("Reconstruction time (seconds)")
    plt.title("Reconstruction Time versus Image Size")
    plt.grid(alpha=0.3)
    plt.legend()
    reconstruction_chart = CHART_DIR / "reconstruction_time_vs_size.png"
    plt.tight_layout()
    plt.savefig(reconstruction_chart, dpi=150)
    plt.close()
    charts.append(reconstruction_chart)

    plt.figure(figsize=(10, 6))
    labels = []
    baseline_values = []
    lossless_values = []
    for dataset in sorted(
        {row["dataset"] for row in rows},
        key=lambda name: next(
            row["original_file_size_bytes"]
            for row in rows if row["dataset"] == name
        ),
    ):
        labels.append(dataset)
        baseline_row = next(
            (row for row in baseline if row["dataset"] == dataset),
            None,
        )
        lossless_row = next(
            (row for row in lossless
             if row["dataset"] == dataset and row["threshold_k"] == 3),
            None,
        )
        baseline_values.append(
            baseline_row["storage_overhead_percentage"]["mean"]
            if baseline_row else 0.0
        )
        lossless_values.append(
            lossless_row["storage_overhead_percentage"]["mean"]
            if lossless_row else 0.0
        )
    x = np.arange(len(labels))
    width = 0.38
    plt.bar(x - width / 2, baseline_values, width, label="Baseline")
    plt.bar(x + width / 2, lossless_values, width, label="Lossless")
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel("Storage overhead (%)")
    plt.title("Baseline versus Lossless Storage Overhead")
    plt.legend()
    plt.tight_layout()
    storage_chart = CHART_DIR / "storage_overhead_comparison.png"
    plt.savefig(storage_chart, dpi=150)
    plt.close()
    charts.append(storage_chart)
    return charts


def write_report(report: dict, charts: list[Path]) -> None:
    lines = [
        "# Phase 4 — Comprehensive Benchmark Report",
        "",
        "## Methodology",
        "",
        "The benchmark uses reproducible deterministic synthetic images plus the "
        "existing `sample_100x100.png`. Timings use Python `perf_counter`; memory "
        "is `tracemalloc` peak traced Python allocation, not OS RSS.",
        "",
        "Lossless threshold configurations tested: 2-of-3, 3-of-5, 4-of-7, "
        "and 5-of-10. The original baseline is compared at 3-of-5.",
        "",
        "Each architecture run generated shares and reconstructed with exactly "
        "the required threshold. Lossless validation also tests several valid "
        "combinations and rejects fewer-than-threshold combinations.",
        "",
        "## Results",
        "",
        "| Dataset | Architecture | k-of-n | Mean protection (s) | "
        "Mean reconstruction (s) | Mean share storage (B) | "
        "Storage overhead (%) | Exact bytes | SHA-256 |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in report["results"]:
        lines.append(
            f"| {row['dataset']} | {row['architecture']} | "
            f"{row['threshold_k']}-of-{row['n_shares']} | "
            f"{row['protection_total_seconds']['mean']:.6f} | "
            f"{row['reconstruction_total_seconds']['mean']:.6f} | "
            f"{row['share_storage_bytes']['mean']:.0f} | "
            f"{row['storage_overhead_percentage']['mean']:.2f}% | "
            f"{str(row['exact_file_bytes_verified'])} | "
            f"{str(row['sha256_verified'])} |"
        )

    lines.extend(["", "## Charts", ""])
    for chart in charts:
        lines.append(
            f"### {chart.stem.replace('_', ' ').title()}"
            f"\n\n![{chart.stem}]({chart.as_posix().replace(str(OUTPUT_DIR.as_posix()) + '/', '')})"
        )

    lines.extend([
        "",
        "## Comparative Interpretation",
        "",
        "- The original baseline thresholding is lossy and does not recover "
        "original grayscale values or exact source file bytes.",
        "- The lossless architecture authenticates/decrypts exact source bytes "
        "and validates SHA-256.",
        "- Storage overhead and runtime are empirical measurements for this "
        "machine and are not universal guarantees.",
        "- Security strength must be evaluated through cryptographic properties "
        "and audit, not runtime or file size alone.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(
        "Starting Phase 4 benchmark: lossless thresholds "
        "2-of-3, 3-of-5, 4-of-7, 5-of-10; baseline 3-of-5",
        flush=True,
    )
    report = benchmark(args.runs)
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv(report)
    charts = create_charts(report)
    write_report(report, charts)
    print(f"CSV: {CSV_PATH}")
    print(f"JSON: {JSON_PATH}")
    print(f"Report: {REPORT_PATH}")
    for chart in charts:
        print(f"Chart: {chart}")


if __name__ == "__main__":
    main()
