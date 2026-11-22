from __future__ import annotations

import struct
import zlib

import pytest

from nano_harness import generate
from nano_harness.types.messages import ImagePart, Message, TextPart

pytestmark = pytest.mark.live


def _red_png(size: int = 16) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + b"\xff\x00\x00" * size
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * size))
        + chunk(b"IEND", b"")
    )


async def test_image_input(model):
    msg = Message(
        role="user",
        parts=[
            ImagePart(data=_red_png(), mime_type="image/png"),
            TextPart("What color is this image? One word."),
        ],
    )
    resp = await generate(model, [msg])
    assert "red" in resp.text.lower()
