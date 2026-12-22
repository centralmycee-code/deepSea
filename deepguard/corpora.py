"""Generate deterministic SIMULATED corpora of synthetic images (no real people).

Usage: .venv\\Scripts\\python.exe -m deepguard.corpora
Writes data/corpora/<category>/img_XX.png + metadata.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw

CATEGORIES = ("surface_web", "social_media", "deep_web", "dark_web")
CORPORA_DIR = Path(__file__).resolve().parent.parent / "data" / "corpora"
IMAGES_PER_CATEGORY = 10
SIZE = 128
_BASE_TIME = datetime(2026, 11, 1, tzinfo=timezone.utc)

_SOURCE_REF = {
    "surface_web": ("url", "https://simulated.example.com/gallery/{n:03d}"),
    "social_media": ("url", "https://simulated-social.example/post/{n:06d}"),
    "deep_web": ("dataset_id", "SIM-DEEP-FORUM-{n:04d}"),
    "dark_web": ("dataset_id", "SIM-ONION-DUMP-{n:04d}"),
}


def _synthetic_image(rng: random.Random, label: str) -> Image.Image:
    c1 = tuple(rng.randrange(256) for _ in range(3))
    c2 = tuple(rng.randrange(256) for _ in range(3))
    img = Image.new("RGB", (SIZE, SIZE))
    px = img.load()
    horizontal = rng.random() < 0.5
    for y in range(SIZE):
        for x in range(SIZE):
            t = (x if horizontal else y) / (SIZE - 1)
            px[x, y] = tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randint(2, 5)):
        x0, y0 = rng.randrange(SIZE - 20), rng.randrange(SIZE - 20)
        x1, y1 = x0 + rng.randint(10, 60), y0 + rng.randint(10, 60)
        fill = tuple(rng.randrange(256) for _ in range(3))
        shape = rng.choice(("rect", "ellipse", "line"))
        if shape == "rect":
            draw.rectangle([x0, y0, x1, y1], fill=fill)
        elif shape == "ellipse":
            draw.ellipse([x0, y0, x1, y1], fill=fill)
        else:
            draw.line([x0, y0, x1, y1], fill=fill, width=rng.randint(2, 6))
    for _ in range(SIZE * SIZE // 20):  # sparse noise
        x, y = rng.randrange(SIZE), rng.randrange(SIZE)
        px[x, y] = tuple(rng.randrange(256) for _ in range(3))
    draw.text((4, SIZE - 14), f"SIMULATED {label}", fill=(255, 255, 255))
    return img


def generate_corpora(out_dir: Path | str = CORPORA_DIR, seed: int = 1337) -> dict[str, int]:
    """Create synthetic images and metadata.json per category. Returns counts."""
    out_dir = Path(out_dir)
    counts: dict[str, int] = {}
    for ci, cat in enumerate(CATEGORIES):
        rng = random.Random(f"{seed}:{cat}")
        cat_dir = out_dir / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        ref_key, ref_fmt = _SOURCE_REF[cat]
        items = []
        for i in range(IMAGES_PER_CATEGORY):
            img = _synthetic_image(rng, f"{cat}#{i:02d}")
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            raw = buf.getvalue()
            fname = f"img_{i:02d}.png"
            (cat_dir / fname).write_bytes(raw)
            collected = _BASE_TIME + timedelta(days=ci * 7 + i, hours=rng.randrange(24))
            items.append({
                "file": fname,
                "source_category": cat,
                ref_key: ref_fmt.format(n=rng.randrange(10**6)),
                "collected_at": collected.isoformat(),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "simulated": True,
                "label": "SIMULATED",
            })
        meta = {"source_category": cat, "simulated": True, "label": "SIMULATED",
                "generator": "deepguard.corpora", "seed": seed, "items": items}
        (cat_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        counts[cat] = len(items)
    return counts


if __name__ == "__main__":
    print(generate_corpora())
