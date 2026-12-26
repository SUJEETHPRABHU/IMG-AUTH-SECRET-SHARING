# Phase 1 — Original Image Secret Sharing Baseline

This is a reproducible baseline implementation based on Chapter 4 of the supplied
"A sample exercise.pdf". It is intentionally a baseline, not the upgraded secure design.

## Explicit assumptions because the source document is underspecified

- Thresholding: pixel >= threshold becomes 1, otherwise 0.
- Hash: SHA-256 over the flattened binary pixel bytes (0 or 1).
- Matrix: image bits followed by 256 hash bits, padded with zeroes to a square.
- Rule 150: applied row-wise with zero/null boundaries: new[j] = left XOR self XOR right.
- Secret sharing: each 8-bit value is shared independently with Shamir over prime 257,
  so all byte values 0..255 fit. Share x-coordinates are 1..n.
- The saved transformed matrix is included only to reproduce the original proposal's
  intermediate-output behavior. It is not safe to expose in a secure system.

## Setup (Windows / VS Code PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```

## Run baseline

```powershell
python baselines/original.py input.png --threshold 128 --shares 5 --threshold-shares 3 --output-dir output
```

It writes:
- `binary.png`
- `rule150_transformed.png`
- `share_1.npz` ... `share_n.npz`
- `reconstructed_transformed.png`
- `recovered_binary.png`
- `recovered_thresholded.png`
- `report.json`

## Important interpretation

This baseline reconstructs the thresholded binary image, not the original grayscale
intensities. `recovered_thresholded.png` is therefore expected to differ from the original
grayscale image for most inputs. Rule 150's invertibility depends on width and boundary
conditions; this implementation tests inversion using GF(2) matrix rank and reports
whether the selected width is invertible. Shamir itself reconstructs the transformed
matrix bytes independently of Rule 150.

This code is for research reproduction and flaw demonstration only. Do not use it to protect
real sensitive images.
