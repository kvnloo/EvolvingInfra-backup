# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Images of one replayed copy of a workload, loaded once and sent as data URIs.

Copies of one recorded episode stand for different robots, which see different frames.
With ``image_copy_variants`` copy k > 0 sends every image with the least significant bit
of one pixel flipped, so its files, their SHA-256 and every cache identity derived from
them differ from the other copies' while the picture is unchanged. Copy 0 sends the
recorded files.
"""

from __future__ import annotations

import base64
import hashlib
import io
import mimetypes
import threading
from pathlib import Path

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def lsb_variant(data: bytes, copy: int) -> bytes:
    """``data`` (a PNG) with the least significant bit of one pixel's first channel flipped.

    The image's SHA-256 and ``copy`` choose the pixel; copies 1, 2, ... of one image flip
    different pixels, so their files all differ. Copy 0 is ``data`` itself.
    """
    if type(copy) is not int or copy < 0:
        raise ValueError("copy must be a nonnegative integer")
    if copy == 0:
        return data
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("per-copy image variants need lossless PNG images")
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        image.load()
        pixels = image.copy()
    if pixels.mode not in ("RGB", "RGBA", "L", "LA"):
        raise ValueError(f"per-copy image variants need 8-bit direct-color PNGs, not mode {pixels.mode}")
    width, height = pixels.size
    start = int.from_bytes(hashlib.sha256(data).digest()[:8], "little")
    index = (start + copy - 1) % (width * height)
    x, y = index % width, index // width
    value = pixels.getpixel((x, y))
    pixels.putpixel((x, y), (value[0] ^ 1, *value[1:]) if isinstance(value, tuple) else value ^ 1)
    out = io.BytesIO()
    pixels.save(out, format="PNG", compress_level=1)
    return out.getvalue()


def image_size(data: bytes) -> tuple[int, int]:
    """Width and height: from the IHDR chunk of a PNG, else from the image header."""
    if data.startswith(PNG_SIGNATURE) and data[12:16] == b"IHDR":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        return image.size


class CopyImages:
    """One workload copy's images: data URI and identity (width, height, SHA-256) per source.

    Each image is read, varied and hashed once per copy; a later request of the copy that
    carries it again reuses the result.
    """

    def __init__(self, root: str | Path, copy: int = 0) -> None:
        if type(copy) is not int or copy < 0:
            raise ValueError("copy must be a nonnegative integer")
        self.root = Path(root)
        self.copy = copy
        self._loaded: dict[str, tuple[str, dict[str, object]]] = {}
        self._lock = threading.Lock()

    def _load_one(self, source: str) -> tuple[str, dict[str, object]]:
        if source.startswith("data:"):
            header, encoded = source.split(",", 1)
            mime = header[len("data:"):].split(";", 1)[0] or "image/png"
            data = base64.b64decode(encoded, validate=True)
        else:
            path = self.root / source
            mime = mimetypes.guess_type(path)[0] or "image/png"
            data = path.read_bytes()
        if self.copy:
            data, mime = lsb_variant(data, self.copy), "image/png"
        width, height = image_size(data)
        uri = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        return uri, {"width": width, "height": height,
                     "sha256": hashlib.sha256(data).hexdigest()}

    def load(self, sources: list[str]) -> tuple[list[str], list[dict[str, object]]]:
        """Data URIs and identities of ``sources``, in order."""
        uris, infos = [], []
        for source in sources:
            with self._lock:
                loaded = self._loaded.get(source)
            if loaded is None:
                loaded = self._load_one(source)
                with self._lock:
                    self._loaded.setdefault(source, loaded)
            uris.append(loaded[0])
            infos.append(dict(loaded[1]))
        return uris, infos
