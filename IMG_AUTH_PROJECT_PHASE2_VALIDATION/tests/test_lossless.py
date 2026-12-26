from pathlib import Path
import pytest
from baselines.lossless import split_byte,recover_byte,create_shares,recover_image


def test_shamir_byte_recovery():
    for v in [0,1,127,255,256]:
        shares=split_byte(v,5,3)
        assert recover_byte([shares[0],shares[2],shares[4]])==v


def test_lossless_roundtrip_exact_file_bytes(tmp_path):
    src=tmp_path/"sample.png"
    src.write_bytes(b"fake-but-exact image bytes\x00\xff")
    out=tmp_path/"shares"
    create_shares(src,out,n=5,k=3)
    recovered=tmp_path/"recovered.png"
    paths=[out/f"lossless_share_{i}.npz" for i in [1,3,5]]
    report=recover_image(paths,recovered)
    assert recovered.read_bytes()==src.read_bytes()
    assert report["exact_bytes_verified"] is True


def test_reject_insufficient_shares(tmp_path):
    src=tmp_path/"sample.png"; src.write_bytes(b"abc")
    out=tmp_path/"shares"; create_shares(src,out,n=5,k=3)
    with pytest.raises(ValueError,match="Need at least 3 shares"):
        recover_image([out/"lossless_share_1.npz",out/"lossless_share_2.npz"],tmp_path/"out.png")
