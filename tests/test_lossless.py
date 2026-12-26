from pathlib import Path
import itertools
import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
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


def test_all_valid_three_of_five_combinations_recover(tmp_path):
    src=tmp_path/"exact.bin"; src.write_bytes(bytes(range(256))*2+b"\x00\xff")
    out=tmp_path/"shares"; create_shares(src,out,n=5,k=3)
    paths=[out/f"lossless_share_{i}.npz" for i in range(1,6)]
    for indexes in itertools.combinations(range(5),3):
        target=tmp_path/f"recovered_{indexes[0]}_{indexes[1]}_{indexes[2]}.bin"
        report=recover_image([paths[i] for i in indexes],target)
        assert report["exact_bytes_verified"] is True
        assert target.read_bytes()==src.read_bytes()


def test_corrupted_ciphertext_is_rejected(tmp_path):
    src=tmp_path/"image.png"; src.write_bytes(b"fake png bytes")
    out=tmp_path/"shares"; create_shares(src,out,n=5,k=3)
    for i in (1,3,5):
        path=out/f"lossless_share_{i}.npz"
        with np.load(path,allow_pickle=False) as z:
            data={name:z[name].copy() for name in z.files}
        data["ciphertext"][0]^=1
        np.savez(path,**data)
    with pytest.raises(InvalidTag):
        recover_image([out/"lossless_share_1.npz",out/"lossless_share_3.npz",out/"lossless_share_5.npz"],tmp_path/"bad.png")


def test_modified_authentication_tag_is_rejected(tmp_path):
    src=tmp_path/"image.png"; src.write_bytes(b"authentication tag test")
    out=tmp_path/"shares"; create_shares(src,out,n=5,k=3)
    for i in (1,3,5):
        path=out/f"lossless_share_{i}.npz"
        with np.load(path,allow_pickle=False) as z:
            data={name:z[name].copy() for name in z.files}
        data["ciphertext"][-1]^=1
        np.savez(path,**data)
    with pytest.raises(InvalidTag):
        recover_image([out/"lossless_share_1.npz",out/"lossless_share_3.npz",out/"lossless_share_5.npz"],tmp_path/"bad.png")


def test_corrupted_nonce_is_rejected(tmp_path):
    src=tmp_path/"image.png"; src.write_bytes(b"nonce test")
    out=tmp_path/"shares"; create_shares(src,out,n=5,k=3)
    for i in (1,3,5):
        path=out/f"lossless_share_{i}.npz"
        with np.load(path,allow_pickle=False) as z:
            data={name:z[name].copy() for name in z.files}
        data["nonce"][0]^=1
        np.savez(path,**data)
    with pytest.raises((InvalidTag,ValueError)):
        recover_image([out/"lossless_share_1.npz",out/"lossless_share_3.npz",out/"lossless_share_5.npz"],tmp_path/"bad.png")


def test_corrupted_key_share_is_rejected(tmp_path):
    src=tmp_path/"image.png"; src.write_bytes(b"share corruption test")
    out=tmp_path/"shares"; create_shares(src,out,n=5,k=3)
    path=out/"lossless_share_1.npz"
    with np.load(path,allow_pickle=False) as z:
        data={name:z[name].copy() for name in z.files}
    data["values"][0]=(int(data["values"][0])+1)%257
    np.savez(path,**data)
    with pytest.raises(InvalidTag):
        recover_image([out/"lossless_share_1.npz",out/"lossless_share_3.npz",out/"lossless_share_5.npz"],tmp_path/"bad.png")


def test_mismatched_n_metadata_is_rejected(tmp_path):
    src=tmp_path/"image.png"; src.write_bytes(b"metadata test")
    out=tmp_path/"shares"; create_shares(src,out,n=5,k=3)
    path=out/"lossless_share_1.npz"
    with np.load(path,allow_pickle=False) as z:
        data={name:z[name].copy() for name in z.files}
    data["n"]=np.array(4,dtype=np.int64)
    np.savez(path,**data)
    with pytest.raises(ValueError,match="do not belong"):
        recover_image([out/"lossless_share_1.npz",out/"lossless_share_3.npz",out/"lossless_share_5.npz"],tmp_path/"bad.png")
