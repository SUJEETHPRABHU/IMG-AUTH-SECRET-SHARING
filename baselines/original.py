#!/usr/bin/env python3
"""Reproduction of the original Rule-150 + SHA-256 + Shamir image pipeline.

Explicit choices resolve details omitted by the source PDF. This is a research baseline,
not a secure image-sharing product.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import secrets

import numpy as np
from PIL import Image


PRIME = 257  # Holds all byte values 0..255; share values may be 256.


def load_grayscale(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return np.asarray(Image.open(p).convert("L"), dtype=np.uint8)


def threshold_image(image: np.ndarray, threshold: int = 128) -> np.ndarray:
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a 2-D uint8 grayscale image")
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be in 0..255")
    return (image >= threshold).astype(np.uint8)


def sha256_binary(binary: np.ndarray) -> bytes:
    if binary.ndim != 2 or not np.isin(binary, [0, 1]).all():
        raise ValueError("Expected a 2-D binary image")
    return hashlib.sha256(binary.tobytes(order="C")).digest()


def pack_matrix(binary: np.ndarray, digest: bytes) -> tuple[np.ndarray, dict]:
    """Flatten binary image, append 256 hash bits, and zero-pad to square."""
    bits = np.unpackbits(np.frombuffer(binary.tobytes(order="C"), dtype=np.uint8))
    hash_bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))
    payload = np.concatenate([bits, hash_bits]).astype(np.uint8)
    side = math.ceil(math.sqrt(payload.size))
    padded = np.zeros(side * side, dtype=np.uint8)
    padded[:payload.size] = payload
    metadata = {
        "image_shape": list(binary.shape),
        "image_bit_length": int(bits.size),
        "hash_bit_length": int(hash_bits.size),
        "payload_bit_length": int(payload.size),
        "matrix_side": int(side),
    }
    return padded.reshape(side, side), metadata


def rule150(matrix: np.ndarray) -> np.ndarray:
    """Apply Rule 150 row-wise using null/zero boundaries."""
    if matrix.ndim != 2 or not np.isin(matrix, [0, 1]).all():
        raise ValueError("Expected a 2-D binary matrix")
    left = np.zeros_like(matrix)
    right = np.zeros_like(matrix)
    left[:, 1:] = matrix[:, :-1]
    right[:, :-1] = matrix[:, 1:]
    return left ^ matrix ^ right


def rule150_rank(width: int) -> int:
    """GF(2) rank of the row-wise Rule-150 map with zero boundaries."""
    if width < 1:
        raise ValueError("width must be positive")
    rows = []
    for i in range(width):
        row = 0
        for j in (i - 1, i, i + 1):
            if 0 <= j < width:
                row |= 1 << j
        rows.append(row)
    rank = 0
    for col in range(width):
        pivot = next((r for r in range(rank, width) if (rows[r] >> col) & 1), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(width):
            if r != rank and ((rows[r] >> col) & 1):
                rows[r] ^= rows[rank]
        rank += 1
    return rank


def shamir_split_byte(secret: int, n: int, k: int, prime: int = PRIME) -> list[tuple[int, int]]:
    if not (0 <= secret < prime):
        raise ValueError("secret must be a field element")
    if not (2 <= k <= n < prime):
        raise ValueError("Require 2 <= k <= n < prime")
    coeffs = [secret] + [secrets.randbelow(prime) for _ in range(k - 1)]
    shares = []
    for x in range(1, n + 1):
        y = 0
        power = 1
        for coeff in coeffs:
            y = (y + coeff * power) % prime
            power = (power * x) % prime
        shares.append((x, y))
    return shares


def shamir_recover_byte(shares: list[tuple[int, int]], prime: int = PRIME) -> int:
    if len(shares) < 2:
        raise ValueError("At least two shares required")
    xs = [x for x, _ in shares]
    if len(set(xs)) != len(xs) or any(not 1 <= x < prime for x in xs):
        raise ValueError("Duplicate or invalid share x-coordinate")
    if any(not 0 <= y < prime for _, y in shares):
        raise ValueError("Share y-value outside field")
    secret = 0
    for i, (xi, yi) in enumerate(shares):
        numerator = denominator = 1
        for j, (xj, _) in enumerate(shares):
            if i == j:
                continue
            numerator = (numerator * (-xj)) % prime
            denominator = (denominator * (xi - xj)) % prime
        lagrange = numerator * pow(denominator, -1, prime) % prime
        secret = (secret + yi * lagrange) % prime
    return secret


def split_matrix(matrix: np.ndarray, n: int, k: int) -> list[np.ndarray]:
    values = matrix.astype(np.uint8).ravel()
    share_arrays = [np.empty(values.size, dtype=np.uint16) for _ in range(n)]
    coefficients = np.empty((values.size, k), dtype=np.uint16)
    coefficients[:, 0] = values
    for degree in range(1, k):
        coefficients[:, degree] = [
            secrets.randbelow(PRIME) for _ in range(values.size)
        ]
    for share_idx, x in enumerate(range(1, n + 1), start=0):
        y = coefficients[:, k - 1].copy()
        for degree in range(k - 2, -1, -1):
            y = (y * x + coefficients[:, degree]) % PRIME
        share_arrays[share_idx][:] = y
    return [arr.reshape(matrix.shape) for arr in share_arrays]


def recover_matrix(shares: list[tuple[int, np.ndarray]], k: int) -> np.ndarray:
    if len(shares) < k:
        raise ValueError(f"Need at least {k} shares")
    shape = shares[0][1].shape
    if any(a.shape != shape for _, a in shares):
        raise ValueError("Share matrices have different shapes")
    chosen = shares[:k]
    if len({x for x, _ in chosen}) != k:
        raise ValueError("Duplicate share indices")
    flat = [a.astype(np.uint16).ravel() for _, a in chosen]
    weights = []
    for i, (xi, _) in enumerate(chosen):
        numerator = denominator = 1
        for j, (xj, _) in enumerate(chosen):
            if i == j:
                continue
            numerator = (numerator * (-xj)) % PRIME
            denominator = (denominator * (xi - xj)) % PRIME
        weights.append(numerator * pow(denominator, -1, PRIME) % PRIME)
    out = np.zeros(flat[0].size, dtype=np.uint32)
    for weight, values in zip(weights, flat):
        out += weight * values
    out %= PRIME
    if np.any(out > 255):
        raise ValueError("Recovered values are not bytes")
    return out.astype(np.uint8).reshape(shape)


def save_png(array: np.ndarray, path: str | Path) -> None:
    Image.fromarray(array.astype(np.uint8)).save(path)


def run(input_path: str | Path, threshold: int, n: int, k: int, output_dir: str | Path) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gray = load_grayscale(input_path)
    binary = threshold_image(gray, threshold)
    digest = sha256_binary(binary)
    matrix, metadata = pack_matrix(binary, digest)
    transformed = rule150(matrix)
    shares = split_matrix(transformed, n, k)

    save_png(binary * 255, out / "binary.png")
    save_png(transformed * 255, out / "rule150_transformed.png")
    for i, share in enumerate(shares, 1):
        np.savez_compressed(out / f"share_{i}.npz", x=i, values=share.astype(np.uint16),
                            shape=np.array(share.shape), k=k, n=n)
    loaded = [(i, shares[i - 1]) for i in range(1, k + 1)]
    recovered_transformed = recover_matrix(loaded, k)
    save_png(recovered_transformed * 255, out / "reconstructed_transformed.png")

    # Rule 150 is not guaranteed invertible. The baseline only attempts recovery when
    # the linear map is full-rank; otherwise it records the limitation.
    invertible = rule150_rank(matrix.shape[1]) == matrix.shape[1]
    recovered_binary = None
    hash_verified = False
    if invertible:
        # For row-wise Rule 150, invert each row by solving the GF(2) linear system.
        recovered_matrix = invert_rule150(recovered_transformed)
        payload = recovered_matrix.ravel()[:metadata["payload_bit_length"]]
        image_bits = payload[:metadata["image_bit_length"]]
        image_bytes = np.packbits(image_bits).tobytes()
        recovered_binary = np.frombuffer(image_bytes, dtype=np.uint8).reshape(binary.shape)
        recovered_hash = np.packbits(payload[metadata["image_bit_length"]:
                                          metadata["image_bit_length"] + 256]).tobytes()
        hash_verified = hashlib.sha256(recovered_binary.tobytes()).digest() == recovered_hash
        save_png(recovered_binary * 255, out / "recovered_binary.png")
        save_png(recovered_binary * 255, out / "recovered_thresholded.png")

    report = {
        "input": str(input_path),
        "threshold": threshold,
        "share_threshold_k": k,
        "total_shares_n": n,
        "image_shape": list(gray.shape),
        "rule150_matrix_shape": list(matrix.shape),
        "rule150_width_rank": rule150_rank(matrix.shape[1]),
        "rule150_invertible": invertible,
        "hash_verified": hash_verified if invertible else None,
        "exact_original_grayscale_recovered": False,
        "note": "Thresholding loses grayscale intensity. Recovered output is binary, not original grayscale.",
        "metadata": metadata,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def invert_rule150(matrix: np.ndarray) -> np.ndarray:
    """Invert row-wise Rule 150 with zero boundaries if its width map is nonsingular."""
    width = matrix.shape[1]
    if rule150_rank(width) != width:
        raise ValueError(f"Rule 150 width {width} is singular under zero boundaries")
    # Construct A where output = A * input over GF(2), then invert A once.
    A = np.zeros((width, width), dtype=np.uint8)
    for i in range(width):
        for j in (i - 1, i, i + 1):
            if 0 <= j < width:
                A[i, j] = 1

    augmented = np.concatenate([A, np.eye(width, dtype=np.uint8)], axis=1)
    pivot_row = 0
    for col in range(width):
        pivots = np.where(augmented[pivot_row:, col] == 1)[0]
        if pivots.size == 0:
            raise ValueError("Rule 150 matrix is singular")
        pivot = pivot_row + pivots[0]
        augmented[[pivot_row, pivot]] = augmented[[pivot, pivot_row]]
        for r in range(width):
            if r != pivot_row and augmented[r, col]:
                augmented[r] ^= augmented[pivot_row]
        pivot_row += 1

    inverse = augmented[:, width:]
    recovered = np.zeros_like(matrix)
    for row_idx, target in enumerate(matrix):
        recovered[row_idx] = (
            inverse.astype(np.uint16) @ target.astype(np.uint16)
        ) & 1
    return recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--shares", type=int, default=5, help="total n shares")
    parser.add_argument("--threshold-shares", type=int, default=3, help="required k shares")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    report = run(args.input, args.threshold, args.shares, args.threshold_shares, args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
