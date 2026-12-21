"""Bounded inputs, canonical JSON, and crash-safe local writes."""

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

MAX_BYTES = 18_000_000
MAX_PIXELS = 8_000_000
MAX_SIDE = 8192
FORMATS = ("JPEG", "PNG", "WEBP")
INVERSE = {5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_90,
           7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_270,
           2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
           4: Image.Transpose.FLIP_TOP_BOTTOM}


class CensusError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".stage-", delete=False) as handle:
        stage = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(stage, path)
        finally:
            stage.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, canonical(value) + b"\n")


def load_json(path, limit=36_000_000):
    return json.loads(bounded_read(path, limit))


def bounded_read(path, limit=MAX_BYTES):
    with Path(path).open("rb") as handle:
        payload = handle.read(limit + 1)
    if len(payload) > limit:
        raise CensusError("byte_limit", f"Input exceeds {limit:,} bytes")
    return payload


def decode(payload):
    if not 0 < len(payload) <= MAX_BYTES:
        raise CensusError("byte_limit", "Empty image or image exceeds the byte limit")
    try:
        with Image.open(io.BytesIO(payload), formats=FORMATS) as source:
            width, height = source.size
            if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
                raise CensusError("pixel_limit", "Image dimensions exceed the decode budget")
            if getattr(source, "n_frames", 1) != 1:
                raise CensusError("animation", "Only single-frame images are supported")
            orientation = source.getexif().get(274, 1)
            orientation = orientation if orientation in range(1, 9) else 1
            upright = ImageOps.exif_transpose(source)
            rgba = upright.convert("RGBA")
            if upright.info.get("icc_profile"):
                try:
                    profile = ImageCms.ImageCmsProfile(io.BytesIO(upright.info["icc_profile"]))
                    color = upright if upright.mode in {"RGB", "CMYK", "LAB", "L"} else rgba.convert("RGB")
                    rgb = ImageCms.profileToProfile(color, profile, ImageCms.createProfile("sRGB"),
                                                    outputMode="RGB")
                    rgb.putalpha(rgba.getchannel("A"))
                    rgba = rgb
                except (OSError, ImageCms.PyCMSError, ValueError) as error:
                    raise CensusError("color_profile", "Invalid or unsupported ICC profile") from error
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            return rgb, {"raw": [width, height], "upright": list(rgb.size),
                         "orientation": orientation, "format": source.format,
                         "sha256": digest(payload)}
    except Image.DecompressionBombError as error:
        raise CensusError("pixel_limit", "Image exceeds the decoder pixel budget") from error
    except (OSError, UnidentifiedImageError, SyntaxError, OverflowError) as error:
        raise CensusError("decode", "Expected a valid JPEG, PNG or WebP image") from error


def png_bytes(image):
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
