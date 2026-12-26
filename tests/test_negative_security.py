import hashlib
import itertools
import io
from pathlib import Path

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from baselines.lossless import create_shares, recover_image


def test_valid_combinations_recover_exact_bytes(tmp_path):
    original=tmp_path/"source.png"
    original.write_bytes(b"\x89PNG\r\n\x1a\n"+bytes(range(256))*4+b"END")
    shares_dir=tmp_path/"shares"
    create_shares(original,shares_dir,n=5,k=3)
    paths=[shares_dir/f"lossless_share_{i}.npz" for i in range(1,6)]
    for combination in itertools.combinations(range(5),3):
        recovered=tmp_path/f"recovered_{combination[0]}_{combination[1]}_{combination[2]}.png"
        result=recover_image([paths[i] for i in combination],recovered)
        assert result["exact_bytes_verified"] is True
        assert hashlib.sha256(recovered.read_bytes()).hexdigest()==hashlib.sha256(original.read_bytes()).hexdigest()
        assert recovered.read_bytes()==original.read_bytes()


def test_two_shares_do_not_recover(tmp_path):
    original=tmp_path/"source.bin"; original.write_bytes(b"two is insufficient")
    shares_dir=tmp_path/"shares"; create_shares(original,shares_dir,n=5,k=3)
    with pytest.raises(ValueError,match="Need at least 3"):
        recover_image(
            [shares_dir/"lossless_share_1.npz",shares_dir/"lossless_share_2.npz"],
            tmp_path/"recovered.bin",
        )
    assert not (tmp_path/"recovered.bin").exists()


def test_corrupted_share_value_fails_gcm(tmp_path):
    original=tmp_path/"source.bin"; original.write_bytes(b"authenticated data")
    shares_dir=tmp_path/"shares"; create_shares(original,shares_dir,n=5,k=3)
    corrupt=shares_dir/"lossless_share_1.npz"
    with np.load(corrupt,allow_pickle=False) as z:
        data={name:z[name].copy() for name in z.files}
    data["values"][0]=(int(data["values"][0])+1)%257
    np.savez(corrupt,**data)
    with pytest.raises(InvalidTag):
        recover_image(
            [corrupt,shares_dir/"lossless_share_3.npz",shares_dir/"lossless_share_5.npz"],
            tmp_path/"recovered.bin",
        )


def test_corrupted_ciphertext_fails_gcm(tmp_path):
    original=tmp_path/"source.bin"; original.write_bytes(b"ciphertext data")
    shares_dir=tmp_path/"shares"; create_shares(original,shares_dir,n=5,k=3)
    for index in (1,3,5):
        path=shares_dir/f"lossless_share_{index}.npz"
        with np.load(path,allow_pickle=False) as z:
            data={name:z[name].copy() for name in z.files}
        data["ciphertext"][0]^=1
        np.savez(path,**data)
    with pytest.raises(InvalidTag):
        recover_image(
            [shares_dir/"lossless_share_1.npz",shares_dir/"lossless_share_3.npz",shares_dir/"lossless_share_5.npz"],
            tmp_path/"recovered.bin",
        )


def test_mixed_sessions_are_rejected(tmp_path):
    first=tmp_path/"first.bin"; first.write_bytes(b"first")
    second=tmp_path/"second.bin"; second.write_bytes(b"second")
    first_shares=tmp_path/"first_shares"; second_shares=tmp_path/"second_shares"
    create_shares(first,first_shares,n=5,k=3)
    create_shares(second,second_shares,n=5,k=3)
    with pytest.raises(ValueError,match="do not belong"):
        recover_image(
            [first_shares/"lossless_share_1.npz",first_shares/"lossless_share_3.npz",second_shares/"lossless_share_5.npz"],
            tmp_path/"recovered.bin",
        )


def test_mismatched_threshold_and_duplicate_coordinates_are_rejected(tmp_path):
    original=tmp_path/"source.bin"; original.write_bytes(b"metadata")
    shares_dir=tmp_path/"shares"; create_shares(original,shares_dir,n=5,k=3)
    mismatched=shares_dir/"lossless_share_1.npz"
    with np.load(mismatched,allow_pickle=False) as z:
        data={name:z[name].copy() for name in z.files}
    data["k"]=np.array(4,dtype=np.int64)
    np.savez(mismatched,**data)
    with pytest.raises(ValueError):
        recover_image(
            [mismatched,shares_dir/"lossless_share_2.npz",shares_dir/"lossless_share_3.npz"],
            tmp_path/"recovered.bin",
        )

    fresh=tmp_path/"fresh"; create_shares(original,fresh,n=5,k=3)
    duplicate=fresh/"lossless_share_1.npz"
    with pytest.raises(ValueError,match="Duplicate"):
        recover_image([duplicate,duplicate,duplicate],tmp_path/"duplicate.bin")


def test_embedded_hash_mismatch_is_rejected(tmp_path):
    original=tmp_path/"source.bin"; original.write_bytes(b"trusted source bytes")
    shares_dir=tmp_path/"shares"; create_shares(original,shares_dir,n=5,k=3)
    for index in (1,3,5):
        path=shares_dir/f"lossless_share_{index}.npz"
        with np.load(path,allow_pickle=False) as z:
            data={name:z[name].copy() for name in z.files}
        data["sha256"]="0"*64
        np.savez(path,**data)
    with pytest.raises(ValueError,match="Recovered file hash mismatch"):
        recover_image(
            [shares_dir/"lossless_share_1.npz",shares_dir/"lossless_share_3.npz",shares_dir/"lossless_share_5.npz"],
            tmp_path/"recovered.bin",
        )
    assert not (tmp_path/"recovered.bin").exists()


def test_tampered_aad_is_rejected(tmp_path):
    original=tmp_path/"source.bin"; original.write_bytes(b"aad protected bytes")
    shares_dir=tmp_path/"shares"; create_shares(original,shares_dir,n=5,k=3)
    for index in (1,3,5):
        path=shares_dir/f"lossless_share_{index}.npz"
        with np.load(path,allow_pickle=False) as z:
            data={name:z[name].copy() for name in z.files}
        data["aad"][0]^=1
        np.savez(path,**data)
    with pytest.raises(InvalidTag):
        recover_image(
            [shares_dir/"lossless_share_1.npz",shares_dir/"lossless_share_3.npz",shares_dir/"lossless_share_5.npz"],
            tmp_path/"recovered.bin",
        )


def test_more_than_threshold_shares_recover_exactly(tmp_path):
    original=tmp_path/"source.bin"; original.write_bytes(b"four and five share recovery")
    shares_dir=tmp_path/"shares"; create_shares(original,shares_dir,n=5,k=3)
    paths=[shares_dir/f"lossless_share_{i}.npz" for i in range(1,6)]
    for indexes in ((0,1,2,3),(0,1,2,3,4)):
        recovered=tmp_path/f"recovered_{len(indexes)}.bin"
        report=recover_image([paths[i] for i in indexes],recovered)
        assert report["exact_bytes_verified"] is True
        assert recovered.read_bytes()==original.read_bytes()


@pytest.mark.parametrize("k,n",[(0,5),(1,5),(6,5),(3,257)])
def test_invalid_threshold_configurations_are_rejected(tmp_path,k,n):
    original=tmp_path/"source.bin"; original.write_bytes(b"invalid configuration")
    with pytest.raises(ValueError):
        create_shares(original,tmp_path/"shares",n=n,k=k)


def test_truncated_npz_is_rejected(tmp_path):
    original=tmp_path/"source.bin"; original.write_bytes(b"truncated package")
    shares_dir=tmp_path/"shares"; create_shares(original,shares_dir,n=5,k=3)
    broken=shares_dir/"lossless_share_1.npz"
    with np.load(broken,allow_pickle=False) as z:
        data={name:z[name].copy() for name in z.files}
    del data["nonce"]
    np.savez(broken,**data)
    with pytest.raises(ValueError):
        recover_image([broken,shares_dir/"lossless_share_3.npz",shares_dir/"lossless_share_5.npz"],tmp_path/"bad.bin")
