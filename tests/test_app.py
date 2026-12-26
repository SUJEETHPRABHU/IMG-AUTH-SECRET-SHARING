import base64
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import app


@pytest.fixture
def client():
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


def png_bytes(size=(32, 32)):
    buffer=io.BytesIO()
    Image.new("RGB",size,(20,40,90)).save(buffer,"PNG")
    return buffer.getvalue()


def test_index_loads(client):
    response=client.get("/")
    assert response.status_code==200
    assert b"IMG AUTH" in response.data


def test_inspect_image(client):
    response=client.post("/api/inspect",data={"image":(io.BytesIO(png_bytes()),"test.png")})
    assert response.status_code==200
    data=response.get_json()
    assert data["success"] is True
    assert data["width"]==32
    assert data["height"]==32
    assert len(data["sha256"])==64


def test_generate_and_reconstruct_three_of_five(client,tmp_path):
    generated=client.post(
        "/api/generate",
        data={
            "shares":"5",
            "threshold":"3",
            "image":(io.BytesIO(png_bytes()),"test.png"),
        },
        content_type="multipart/form-data",
    )
    assert generated.status_code==200
    payload=generated.get_json()
    assert payload["success"] is True
    assert len(payload["shares"])==5

    share_files=[]
    for index in (0,2,4):
        share=payload["shares"][index]
        share_files.append((io.BytesIO(base64.b64decode(share["base64"])),share["name"]))
    reconstructed=client.post(
        "/api/reconstruct",
        data={"shares":[(body,name) for body,name in share_files]},
        content_type="multipart/form-data",
    )
    assert reconstructed.status_code==200
    result=reconstructed.get_json()
    assert result["success"] is True
    assert result["exact_bytes_verified"] is True
    assert base64.b64decode(result["data"])==png_bytes()


def test_different_valid_share_combinations_reconstruct_exactly(client):
    original=png_bytes((48,48))
    generated=client.post(
        "/api/generate",
        data={
            "shares":"5",
            "threshold":"3",
            "image":(io.BytesIO(original),"combination.png"),
        },
        content_type="multipart/form-data",
    )
    payload=generated.get_json()
    assert payload["success"] is True

    for indexes in ((0,1,2),(1,3,4),(0,2,4)):
        share_files=[
            (io.BytesIO(base64.b64decode(payload["shares"][i]["base64"])),payload["shares"][i]["name"])
            for i in indexes
        ]
        response=client.post(
            "/api/reconstruct",
            data={"shares":share_files},
            content_type="multipart/form-data",
        )
        assert response.status_code==200
        result=response.get_json()
        assert result["exact_bytes_verified"] is True
        assert base64.b64decode(result["data"])==original


def test_insufficient_shares_are_rejected(client):
    generated=client.post(
        "/api/generate",
        data={"shares":"5","threshold":"3","image":(io.BytesIO(png_bytes()),"test.png")},
        content_type="multipart/form-data",
    )
    payload=generated.get_json()
    share_files=[
        (io.BytesIO(base64.b64decode(payload["shares"][i]["base64"])),payload["shares"][i]["name"])
        for i in (0,1)
    ]
    response=client.post(
        "/api/reconstruct",
        data={"shares":share_files},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "Insufficient shares" in response.get_json()["error"]


def test_invalid_image_is_rejected(client):
    response=client.post(
        "/api/inspect",
        data={"image":(io.BytesIO(b"not an image"),"bad.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "Invalid" in response.get_json()["error"]


def test_empty_share_upload_is_rejected(client):
    response=client.post("/api/reconstruct",data={},content_type="multipart/form-data")
    assert response.status_code==400
    assert "Upload at least" in response.get_json()["error"]


def test_unsupported_share_extension_is_rejected(client):
    response=client.post(
        "/api/reconstruct",
        data={"shares":[(io.BytesIO(b"not npz"),"share.txt")]},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "NPZ" in response.get_json()["error"]


def test_malformed_npz_is_rejected_safely(client):
    response=client.post(
        "/api/reconstruct",
        data={"shares":[
            (io.BytesIO(b"bad"),"share_1.npz"),
            (io.BytesIO(b"bad"),"share_2.npz"),
            (io.BytesIO(b"bad"),"share_3.npz"),
        ]},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "malformed" in response.get_json()["error"].lower() or "share" in response.get_json()["error"].lower()


def test_duplicate_share_coordinates_are_rejected(client):
    generated=client.post(
        "/api/generate",
        data={"shares":"5","threshold":"3","image":(io.BytesIO(png_bytes()),"test.png")},
        content_type="multipart/form-data",
    )
    payload=generated.get_json()
    share=payload["shares"][0]
    duplicate=[(io.BytesIO(base64.b64decode(share["base64"])),share["name"]) for _ in range(3)]
    response=client.post(
        "/api/reconstruct",
        data={"shares":duplicate},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "Duplicate" in response.get_json()["error"]


def test_mixed_image_shares_are_rejected(client):
    first=client.post(
        "/api/generate",
        data={"shares":"5","threshold":"3","image":(io.BytesIO(png_bytes((32,32))),"a.png")},
        content_type="multipart/form-data",
    ).get_json()
    second=client.post(
        "/api/generate",
        data={"shares":"5","threshold":"3","image":(io.BytesIO(png_bytes((33,33))),"b.png")},
        content_type="multipart/form-data",
    ).get_json()
    mixed=[
        (io.BytesIO(base64.b64decode(first["shares"][0]["base64"])),"share_1.npz"),
        (io.BytesIO(base64.b64decode(first["shares"][2]["base64"])),"share_3.npz"),
        (io.BytesIO(base64.b64decode(second["shares"][4]["base64"])),"share_5.npz"),
    ]
    response=client.post(
        "/api/reconstruct",
        data={"shares":mixed},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "different" in response.get_json()["error"].lower() or "Authentication" in response.get_json()["error"]


def test_invalid_reconstruction_threshold_is_rejected(client):
    response=client.post(
        "/api/reconstruct",
        data={"threshold":"1","shares":[(io.BytesIO(b"x"),"a.npz")]},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "threshold" in response.get_json()["error"].lower()


def test_oversized_upload_is_rejected(client):
    app.config["MAX_CONTENT_LENGTH"]=128
    response=client.post(
        "/api/inspect",
        data={"image":(io.BytesIO(png_bytes()),"large.png")},
        content_type="multipart/form-data",
    )
    app.config["MAX_CONTENT_LENGTH"]=50*1024*1024
    assert response.status_code==413


def test_empty_image_upload_is_rejected(client):
    response=client.post(
        "/api/inspect",
        data={"image":(io.BytesIO(b""),"empty.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "Invalid" in response.get_json()["error"]


def test_generate_rejects_wrong_threshold_configuration(client):
    response=client.post(
        "/api/generate",
        data={"shares":"2","threshold":"3","image":(io.BytesIO(png_bytes()),"test.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "Invalid threshold" in response.get_json()["error"]


def test_generate_rejects_non_numeric_configuration(client):
    response=client.post(
        "/api/generate",
        data={"shares":"five","threshold":"three","image":(io.BytesIO(png_bytes()),"test.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "integers" in response.get_json()["error"]


@pytest.mark.parametrize(
    ("shares","threshold"),
    (("5","0"),("5","1"),("5","6"),("257","3"),("abc","3")),
)
def test_generate_rejects_invalid_threshold_parameters(client,shares,threshold):
    response=client.post(
        "/api/generate",
        data={"shares":shares,"threshold":threshold,"image":(io.BytesIO(png_bytes()),"test.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code==400


def test_generate_rejects_unsupported_gif(client):
    buffer=io.BytesIO()
    Image.new("RGB",(16,16),(10,20,30)).save(buffer,"GIF")
    response=client.post(
        "/api/generate",
        data={"shares":"5","threshold":"3","image":(io.BytesIO(buffer.getvalue()),"test.gif")},
        content_type="multipart/form-data",
    )
    assert response.status_code==400
    assert "Unsupported" in response.get_json()["error"] or "unsupported" in response.get_json()["error"].lower()
