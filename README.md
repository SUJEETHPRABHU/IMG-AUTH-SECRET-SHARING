# IMG AUTH PROJECT — Unified Repository

One project directory contains the original Phase 1 baseline and the lossless improved architecture. `main.py` is the central command-line entry point.

## Architectures

- **Original baseline** (`baselines/original.py`): grayscale → threshold → SHA-256 of binary representation → square bit matrix → Rule 150 → Shamir over prime 257. It reproduces the original research proposal and intentionally does not recover original grayscale values.
- **Lossless architecture** (`baselines/lossless.py`): reads the exact source file bytes, encrypts them with AES-256-GCM, and Shamir-splits the 32-byte AES key using prime 257. Each share package carries the encrypted payload and its metadata. Any `k` valid shares reconstruct the key, authenticate/decrypt the ciphertext, and restore exact original bytes.

AES-GCM provides confidentiality and tamper detection; Shamir provides threshold key recovery. This is a prototype research implementation, not a production audited system. Share files each contain a copy of the ciphertext, so storage is replicated; future work could separate payload storage from key shares and add signed share provenance or verifiable secret sharing.

## Windows / VS Code PowerShell setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

## Run original baseline

```powershell
python main.py original sample_100x100.png --threshold 128 --shares 5 --threshold-shares 3 --output-dir output
```

## Create lossless shares

```powershell
python main.py lossless sample_100x100.png --shares 5 --threshold-shares 3 --output-dir output
```

## Recover using 3 of 5 shares

```powershell
python main.py recover output/lossless_share_1.npz output/lossless_share_3.npz output/lossless_share_5.npz --output output/recovered_image.png
```

Compare file hashes in PowerShell:

```powershell
Get-FileHash sample_100x100.png -Algorithm SHA256
Get-FileHash output/recovered_image.png -Algorithm SHA256
```

The hashes should match exactly.

## Phase 1 vs Phase 2 benchmark

From the VS Code repository terminal in PowerShell, activate the existing environment and run:

```powershell
.\.venv\Scripts\Activate.ps1
python experiments\benchmark.py
```

The benchmark tests the existing 100x100 PNG plus deterministic grayscale PNG, RGB PNG, and JPEG inputs at 256x256, 512x512, and 1024x1024 using 5 shares with threshold 3 and threshold 128. The baseline result is binary because grayscale thresholding intentionally discards intensity. The lossless result restores exact file bytes. Results are written to `output\benchmark\benchmark.csv` and `output\benchmark\benchmark.json`.

## Professional local dashboard

The project includes a local cybersecurity dashboard built with Flask. It provides:

- Image upload, preview, metadata, and SHA-256 calculation
- Configurable 3-of-5 default threshold secret sharing
- Individual share downloads and ZIP export
- Multi-share reconstruction and exact byte integrity verification
- Clear insufficient-share, mixed-share, and corrupted-data errors
- Benchmark metrics and an in-browser session operation log

No database or permanent uploaded-image store is used. Uploaded images and share files are handled in temporary directories or browser memory and are removed after the request/session. AES keys are never logged or returned.

### Run the dashboard on Windows

From VS Code in the project root:

```powershell
cd D:\CLG\IMG_AUTH_PROJECT_UNIFIED
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000/` in a browser.

Stop the server with `Ctrl+C`.

### Launch as a desktop application

From the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python desktop.py
```

The desktop launcher starts a private server on a random loopback port and opens a native IMG AUTH window when WebView2 is available. If WebView2 is unavailable, it opens the dashboard in the default browser instead. Closing the window or pressing `Ctrl+C` stops the local server.

### End-to-end demonstration

1. Open **Protect**.
2. Upload a PNG or JPEG and confirm its dimensions, format, size, and SHA-256.
3. Keep the default policy at **3 / 5** or configure it.
4. Generate shares and download the ZIP or individual `.npz` files.
5. Open **Reconstruct**.
6. Upload exactly 3 different valid shares.
7. Confirm that the integrity badge reports **VERIFIED** and download the exact recovered file.
8. Compare the original and recovered SHA-256 values.

For an expected failure, upload only two shares or mix shares generated for different images.

### Screenshot workflow

Capture a 1440×900 browser screenshot for each of these states:

- Protect view with an uploaded image and 3-of-5 configuration
- Generated share download panel
- Reconstruction view with verified success
- Benchmark dashboard with populated metrics
- Session log after successful operations

Store optional demonstration screenshots in `docs/screenshots/` and reference them in pull requests or a project presentation.

### Tests

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```
