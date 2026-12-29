import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIDE = 16
DIMENSION = SIDE ** 2
ENCODER = "grayscale-16x16-lanczos-v1"
MAX_BYTES = 20_000_000
MAX_PIXELS = 4_000_000


class InvalidImage(ValueError):
    pass


@dataclass(frozen=True)
class ImageSample:
    vector: np.ndarray
    sha256: str


def read_sample(path: str, root: Path | None = None) -> ImageSample:
    try:
        source = Path(path)
        if root is not None:
            source = (root / source).resolve()
            if not source.is_relative_to(root):
                raise InvalidImage("Image must be inside the configured storage root")
        if not source.exists():
            raise FileNotFoundError("Image file not found")
        if not source.is_file():
            raise InvalidImage("Expected a regular image file")
        with source.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise InvalidImage("Image exceeds the byte limit")
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "GIF", "WEBP", "BMP", "TIFF")) as image:
            if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise InvalidImage("Expected a single image of at most four megapixels")
            rgba = ImageOps.exif_transpose(image).convert("RGBA")
            white = Image.new("L", rgba.size, 255)
            white.paste(rgba.convert("L"), mask=rgba.getchannel("A"))
            gray = white.resize((SIDE, SIDE), Image.Resampling.LANCZOS)
            vector = np.asarray(gray, dtype=np.float32).flatten() / 255
        return ImageSample(vector, hashlib.sha256(data).hexdigest())
    except (InvalidImage, FileNotFoundError):
        raise
    except (OSError, ValueError, RuntimeError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidImage("Cannot read or decode the image") from error


def embed_image(path: str) -> np.ndarray:
    return read_sample(path).vector
