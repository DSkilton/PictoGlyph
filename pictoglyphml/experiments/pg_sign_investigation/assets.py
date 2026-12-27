"""Pinned local additions for P62, P63 and P65."""
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from ..pg_extended_research.common import verify

ROOT = "https://raw.githubusercontent.com/google/fonts/main/ofl/notosanslinear"
FONTS = {
    "NotoSansLinearA-Regular.ttf": (ROOT + "a/NotoSansLinearA-Regular.ttf", 162012, "f2f281d2bfd685ed2fb9597d77ed50dbe64bc36e0e80acf88b0862f2561e5aa0"),
    "NotoSansLinearB-Regular.ttf": (ROOT + "b/NotoSansLinearB-Regular.ttf", 135716, "c69e7a80ad643b7f05fea03bf4102a659489b045533f6ac5539c3600c98fdb06"),
    "LinearA-OFL.txt": (ROOT + "a/OFL.txt", 4384, "a67a01aefe12fa20a386b1dcd45b36a82b9c71c27cbef6b4b359ff9c9a816ded"),
    "LinearB-OFL.txt": (ROOT + "b/OFL.txt", 4384, "bc7112fdaa4a03fd869deca0d0454cd34fa575663a194cec9578da5489f713b3"),
}


def cached(base, key, offline, source):
    url, size, digest = source
    path = base / key
    if Path(key).name != key or path.is_symlink() or base.is_symlink() or not url.startswith("https://"):
        raise ValueError("Invalid cache location or URL")
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"Missing pinned source {key}")
        print(f"  Fetching {key} ({size:,} bytes)", flush=True)
        base.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            staged = Path(tmp) / key
            with urlopen(Request(url, headers={"User-Agent": "PictoGlyph-research/1.0"}), timeout=90) as reply:
                if not reply.url.startswith("https://"):
                    raise ValueError("Insecure source redirect")
                content = reply.read(size + 1)
            if len(content) != size:
                raise ValueError(f"Unexpected file size for {key}")
            staged.write_bytes(content)
            verify(staged, digest)
            try:
                path.hardlink_to(staged)
            except FileExistsError:
                pass
    verify(path, digest)
    return path


def prepare(cache, offline):
    for name, spec in FONTS.items():
        cached(cache, name, offline, spec)
    return {name: dict(url=url, bytes=n, sha256=digest) for name, (url, n, digest) in FONTS.items()}
