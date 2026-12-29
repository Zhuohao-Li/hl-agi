"""Exercise real HTTP parsing without opening a socket or using a microphone."""

import base64
import json
from io import BytesIO
from threading import Lock
from unittest.mock import Mock

import numpy as np
import pytest

from experiments.asr.serve import MAX_BODY, Handler, VoiceServer

HOST = "127.0.0.1:8765"
ORIGIN = "http://" + HOST
PCM = base64.b64encode((np.sin(np.arange(1600) * 0.19) * 24000).astype("<i2")).decode()


@pytest.fixture
def request_to(tmp_path):
    server = VoiceServer.__new__(VoiceServer)
    server.server_port, server.path, server.lock = 8765, tmp_path / "test.bin", Lock()

    def send(path, body=None, **headers):
        method = "GET" if body is None else "POST"
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        defaults = {"Host": HOST}
        if body is not None:
            defaults.update(
                {"Origin": ORIGIN, "Content-Type": "application/json", "Content-Length": len(body)}
            )
        lines = [f"{method} {path} HTTP/1.1"]
        for name, value in (defaults | headers).items():
            if value is not None:
                lines.append(f"{name}: {value}")
        wire = "\r\n".join([*lines, "", ""]).encode() + (body or b"")
        response = bytearray()
        socket = Mock()
        socket.makefile.return_value = BytesIO(wire)
        socket.sendall.side_effect = response.extend
        Handler(socket, ("127.0.0.1", 5000), server)
        head, content = response.split(b"\r\n\r\n", 1)
        assert b"Cache-Control: no-store" in head
        assert b"Access-Control-Allow-Origin" not in head
        return int(head.split()[1]), content if b"text/html" in head else json.loads(content)

    return send


def test_local_dictionary(request_to, tmp_path):
    assert b"Voice dictionary" in request_to("/")[1]
    assert request_to("/status")[1]["words"] == 0
    clip = {"pcm": PCM, "tag": "en-us"}
    assert request_to("/recognize", clip)[1]["results"] == []
    status, info = request_to("/teach", {**clip, "label": "lights on"})
    assert status == 200 and info["words"] == info["templates"] == 1
    assert info["bytes"] == (tmp_path / "test.bin").stat().st_size
    assert request_to("/recognize", {"pcm": PCM, "tag": "en"})[1]["results"] == [
        {"text": "lights on", "distance": 0.0}
    ]
    assert request_to("/recognize", {"pcm": PCM, "tag": "粤语"})[1]["results"] == []
    request_to("/teach", {"pcm": PCM, "label": "开灯", "tag": "粤语"})
    assert request_to("/status")[1]["labels"] == ["开灯"]
    assert request_to("/test.bin")[0] == 404


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"Host": "other.invalid:8765", "Origin": "http://other.invalid:8765"}, 403),
        ({"Origin": "http://127.0.0.1:8766"}, 403),
        ({"Origin": None}, 403),
        ({"Content-Type": "text/plain"}, 415),
        ({"Content-Length": None}, 400),
        ({"Content-Length": -1}, 400),
        ({"Content-Length": MAX_BODY + 1}, 413),
        ({"Transfer-Encoding": "chunked"}, 400),
    ],
)
def test_reject_invalid_headers_before_writing(request_to, tmp_path, headers, expected):
    status, info = request_to("/teach", {"pcm": PCM, "label": "开灯"}, **headers)
    assert status == expected and info["error"]
    assert not (tmp_path / "test.bin").exists()


@pytest.mark.parametrize(
    "body",
    [
        b"{",
        b"[]",
        {"pcm": 0},
        {"pcm": "?"},
        {"pcm": "YQ=="},
        {"pcm": base64.b64encode(bytes(96_002)).decode()},
        {"pcm": PCM, "tag": []},
        {"pcm": PCM, "label": " "},
        {"pcm": PCM, "label": "a" * 81},
    ],
)
def test_invalid_clips_and_labels(request_to, body):
    assert request_to("/teach", body)[0] == 400
    assert request_to("/status")[1]["templates"] == 0
