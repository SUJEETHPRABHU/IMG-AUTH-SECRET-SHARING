from itertools import combinations
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from baselines.lossless import create_shares, recover_image


def make_sample(path: Path, size=(100, 100), mode="L", fmt="PNG"):
    if mode == "L":
        arr = np.arange(size[0] * size[1], dtype=np.uint8).reshape(size[1], size[0])
        img = Image.fromarray(arr, mode="L")
    elif mode == "RGB":
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[:, :, 0] = np.arange(size[0], dtype=np.uint8)[None, :]
        arr[:, :, 1] = np.arange(size[1], dtype=np.uint8)[:, None]
        arr[:, :, 2] = 127
        img = Image.fromarray(arr, mode="RGB")
    else:
        raise ValueError("Unsupported test mode")
    img.save(path, format=fmt)


def test_every_3_of_5_share_combination_recovers_exact_bytes(tmp_path):
    src = tmp_path / "sample.png"
    make_sample(src)
    share_dir = tmp_path / "shares"
    create_shares(src, share_dir, n=5, k=3)

    all_paths = [share_dir / f"lossless_share_{i}.npz" for i in range(1, 6)]
    combos = list(combinations(all_paths, 3))
    assert len(combos) == 10
    for index, combo in enumerate(combos):
        recovered = tmp_path / f"recovered_{index}.png"
        recover_image([str(p) for p in combo], recovered)
        assert recovered.read_bytes() == src.read_bytes()


def test_two_shares_are_insufficient(tmp_path):
    src = tmp_path / "sample.png"
    make_sample(src)
    share_dir = tmp_path / "shares"
    create_shares(src, share_dir, n=5, k=3)
    paths = [share_dir / "lossless_share_1.npz", share_dir / "lossless_share_2.npz"]
    with pytest.raises(ValueError, match="Need at least 3 shares"):
        recover_image(paths, tmp_path / "should_not_recover.png")


def test_modified_share_fails_recovery(tmp_path):
    src = tmp_path / "sample.png"
    make_sample(src)
    share_dir = tmp_path / "shares"
    create_shares(src, share_dir, n=5, k=3)
    original_share = share_dir / "lossless_share_1.npz"
    tampered_share = tmp_path / "tampered_share.npz"

    with np.load(original_share, allow_pickle=False) as z:
        data = {name: z[name].copy() for name in z.files}
    data["values"][0] = (int(data["values"][0]) + 1) % 257
    np.savez_compressed(tampered_share, **data)

    paths = [tampered_share, share_dir / "lossless_share_2.npz", share_dir / "lossless_share_3.npz"]
    with pytest.raises(Exception):
        recover_image(paths, tmp_path / "tampered_recovery.png")


@pytest.mark.parametrize("size,mode,fmt,extension", [
    ((32, 32), "L", "PNG", ".png"),
    ((100, 100), "L", "PNG", ".png"),
    ((256, 128), "RGB", "PNG", ".png"),
    ((64, 48), "RGB", "JPEG", ".jpg"),
])
def test_multiple_dimensions_and_image_formats_exact_bytes(tmp_path, size, mode, fmt, extension):
    src = tmp_path / f"sample{extension}"
    make_sample(src, size=size, mode=mode, fmt=fmt)
    share_dir = tmp_path / "shares"
    create_shares(src, share_dir, n=5, k=3)
    recovered = tmp_path / f"recovered{extension}"
    paths = [share_dir / f"lossless_share_{i}.npz" for i in (1, 3, 5)]
    recover_image(paths, recovered)
    assert recovered.read_bytes() == src.read_bytes()
