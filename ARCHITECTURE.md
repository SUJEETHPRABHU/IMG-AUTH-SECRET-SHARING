# Architecture

## Protect pipeline

1. The browser uploads an image to the local Flask process.
2. PIL validates the image and extracts metadata; SHA-256 is computed from exact file bytes.
3. `baselines/lossless.py` reads the exact source bytes.
4. A fresh 256-bit AES key and random 12-byte nonce are created.
5. AES-256-GCM encrypts the bytes with AAD containing the filename and byte length.
6. Each of the 32 AES key bytes is independently Shamir-shared over GF(257).
7. Each `.npz` share contains its x-coordinate, key-share values, threshold `k`, total `n`, nonce, ciphertext, AAD, filename, and plaintext SHA-256.
8. The API returns downloads as in-memory ZIP/base64 data. The server does not permanently store the image or shares.

## Reconstruction pipeline

1. The browser uploads `k` or more `.npz` packages.
2. Metadata is validated across packages: `k`, `n`, nonce, ciphertext, AAD, filename, and SHA-256 must agree.
3. Lagrange interpolation over GF(257) reconstructs each AES key byte.
4. AES-GCM decrypts and authenticates the ciphertext.
5. The plaintext SHA-256 must match the embedded plaintext hash.
6. The exact original bytes are returned to the browser for download and preview.

## Security boundaries

- AES-GCM authentication rejects corrupted ciphertext, nonce, or AAD.
- Shamir prevents reconstruction below the configured threshold.
- The implementation rejects duplicate coordinates and out-of-range share values.
- AES keys, plaintext AES keys, and image contents are not written to application logs.
- This is a prototype and is not an audited production secret-management system.

## UI

The UI is server-rendered Flask HTML with vanilla JavaScript and CSS. It calls existing Python modules instead of duplicating cryptographic logic. Session history is browser-memory-only.

## Benchmark

`experiments/benchmark.py` creates deterministic grayscale, RGB, and JPEG inputs where applicable. It times:

- Generation: source read/conversion or exact-byte encryption, share generation, serialization, and writes.
- Reconstruction: share loading, secret recovery, decryption or baseline reconstruction, and recovered output writes.

The baseline intentionally cannot recover original grayscale or exact file bytes because thresholding is lossy. The lossless architecture is verified using byte-for-byte comparison and SHA-256.
