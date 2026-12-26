"""Lossless image sharing architecture: AES-GCM encrypts exact file bytes; Shamir splits key bytes."""
from __future__ import annotations
import hashlib, json, secrets
from pathlib import Path
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
from PIL import Image

PRIME = 257
KEY_BYTES = 32


def split_byte(secret: int, n: int, k: int) -> list[tuple[int, int]]:
    if not 0 <= secret < PRIME: raise ValueError("secret must be in 0..256")
    if not 2 <= k <= n < PRIME: raise ValueError("Require 2 <= k <= n < 257")
    coeffs = [secret] + [secrets.randbelow(PRIME) for _ in range(k-1)]
    result=[]
    for x in range(1,n+1):
        y=0; power=1
        for c in coeffs:
            y=(y+c*power)%PRIME; power=(power*x)%PRIME
        result.append((x,y))
    return result


def recover_byte(shares: list[tuple[int,int]]) -> int:
    if len(shares)<2: raise ValueError("At least two shares are required")
    xs=[x for x,_ in shares]
    if len(set(xs)) != len(xs) or any(not 1<=x<PRIME for x in xs): raise ValueError("Duplicate/invalid share coordinates")
    if any(not 0<=y<PRIME for _,y in shares): raise ValueError("Share values outside field")
    total=0
    for i,(xi,yi) in enumerate(shares):
        num=den=1
        for j,(xj,_) in enumerate(shares):
            if i==j: continue
            num=num*(-xj)%PRIME; den=den*(xi-xj)%PRIME
        total=(total+yi*num*pow(den,-1,PRIME))%PRIME
    return total


def create_shares(input_path: str|Path, output_dir: str|Path, n: int=5, k: int=3) -> dict:
    if not 2<=k<=n<257: raise ValueError("Require 2 <= threshold <= shares < 257")
    src=Path(input_path)
    if not src.is_file(): raise FileNotFoundError(src)
    raw=src.read_bytes() # preserves exact image file representation
    key=AESGCM.generate_key(bit_length=256); nonce=secrets.token_bytes(12)
    aad=json.dumps({"filename":src.name,"length":len(raw)},sort_keys=True).encode()
    ciphertext=AESGCM(key).encrypt(nonce,raw,aad)
    session_id=secrets.token_hex(16)
    keyshares=[split_byte(b,n,k) for b in key]
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    for i in range(n):
        vals=np.array([keyshares[j][i][1] for j in range(KEY_BYTES)],dtype=np.uint16)
        np.savez_compressed(out/f"lossless_share_{i+1}.npz",x=i+1,values=vals,k=k,n=n,
            nonce=np.frombuffer(nonce,dtype=np.uint8),ciphertext=np.frombuffer(ciphertext,dtype=np.uint8),
            aad=np.frombuffer(aad,dtype=np.uint8),filename=src.name,sha256=hashlib.sha256(raw).hexdigest(),
            session_id=session_id)
    report={"architecture":"AES-256-GCM + byte-wise Shamir over prime 257","input":src.name,"input_bytes":len(raw),
            "sha256":hashlib.sha256(raw).hexdigest(),"n_shares":n,"threshold_k":k,
            "exact_file_bytes_recoverable":True,"output_dir":str(out)}
    (out/"lossless_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


def recover_image(share_paths: list[str|Path], output_path: str|Path) -> dict:
    if len(share_paths)<2: raise ValueError("Provide at least two shares; actual threshold is stored in share files")
    loaded=[]
    required_fields={"x","values","k","n","nonce","ciphertext","aad","filename","sha256"}
    for p in share_paths:
        try:
            with np.load(p,allow_pickle=False) as z:
                missing=required_fields-set(z.files)
                if missing:
                    raise ValueError("Malformed share package: missing required fields")
                values=z["values"]
                if values.ndim!=1 or values.shape!=(KEY_BYTES,):
                    raise ValueError("Malformed share package: invalid key-share values")
                nonce=z["nonce"].tobytes()
                ciphertext=z["ciphertext"].tobytes()
                if len(nonce)!=12:
                    raise ValueError("Malformed share package: invalid nonce length")
                if len(ciphertext)<16:
                    raise ValueError("Malformed share package: ciphertext is truncated")
                sha=str(z["sha256"])
                if len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha.lower()):
                    raise ValueError("Malformed share package: invalid SHA-256 metadata")
                row={"x":int(z["x"]),"values":values.astype(int),"k":int(z["k"]),
                    "n":int(z["n"]),
                    "nonce":nonce,"ciphertext":ciphertext,"aad":z["aad"].tobytes(),
                    "filename":str(z["filename"]),"sha256":sha}
                row["session_id"]=str(z["session_id"]) if "session_id" in z.files else None
                loaded.append(row)
        except (OSError,EOFError,ValueError):
            raise ValueError("Malformed share package: unable to read package") from None
    first=loaded[0]; k=first["k"]; n=first["n"]
    if not 2<=k<=n<257: raise ValueError("Invalid threshold/share metadata")
    if len(loaded)>n: raise ValueError("Share count exceeds stored share metadata")
    if len(loaded)<k: raise ValueError(f"Need at least {k} shares")
    coordinates=[s["x"] for s in loaded]
    if len(set(coordinates))!=len(coordinates): raise ValueError("Duplicate share coordinates")
    for s in loaded:
        for field in ("k","n","nonce","ciphertext","aad","filename","sha256","session_id"):
            if s[field]!=first[field]: raise ValueError("Shares do not belong to the same image/session")
        if s["values"].shape!=(KEY_BYTES,): raise ValueError("Invalid share key length")
        if len(s["nonce"])!=12: raise ValueError("Invalid AES-GCM nonce length")
        if any(not 0<=x<PRIME for x in s["values"]): raise ValueError("Share values outside field")
    chosen=loaded[:k]
    key_bytes=[
        recover_byte([(s["x"],int(s["values"][j])) for s in chosen])
        for j in range(KEY_BYTES)
    ]
    if any(byte > 255 for byte in key_bytes):
        raise InvalidTag("Corrupted key shares failed AES-GCM key reconstruction")
    key=bytes(key_bytes)
    raw=AESGCM(key).decrypt(first["nonce"],first["ciphertext"],first["aad"])
    if hashlib.sha256(raw).hexdigest()!=first["sha256"]: raise ValueError("Recovered file hash mismatch")
    target=Path(output_path); target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(raw)
    return {"recovered_file":str(target),"sha256":hashlib.sha256(raw).hexdigest(),"exact_bytes_verified":True}
