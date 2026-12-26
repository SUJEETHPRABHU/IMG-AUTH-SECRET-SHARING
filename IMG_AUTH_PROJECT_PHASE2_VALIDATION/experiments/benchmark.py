"""Simple Phase 2 benchmark: time generation/recovery and total share storage."""
import json
import time
from pathlib import Path
from baselines.lossless import create_shares, recover_image

def main():
    project = Path(__file__).resolve().parents[1]
    source = project / "sample_100x100.png"
    out = project / "output" / "benchmark"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    report = create_shares(source, out, n=5, k=3)
    generation_seconds = time.perf_counter() - t0

    shares = [out / f"lossless_share_{i}.npz" for i in (1, 3, 5)]
    recovered = out / "benchmark_recovered.png"
    t1 = time.perf_counter()
    recover_report = recover_image(shares, recovered)
    recovery_seconds = time.perf_counter() - t1

    input_bytes = source.stat().st_size
    share_bytes = sum((out / f"lossless_share_{i}.npz").stat().st_size for i in range(1, 6))
    result = {
        "input_file": str(source),
        "input_size_bytes": input_bytes,
        "all_5_shares_total_bytes": share_bytes,
        "storage_overhead_ratio": round(share_bytes / input_bytes, 3) if input_bytes else None,
        "share_generation_seconds": round(generation_seconds, 6),
        "3_share_recovery_seconds": round(recovery_seconds, 6),
        "exact_recovery_verified": recovered.read_bytes() == source.read_bytes(),
        "recovery": recover_report,
    }
    (out / "benchmark_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
