"""Deterministic SIMULATED demo-data seeder (fixed seed, synthetic images only).

Builds the 7 evaluation cases on top of the base corpora and writes
data/corpora/ground_truth.json. Running it twice produces identical files.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter
from PIL.TiffImagePlugin import IFDRational

from deepguard.corpora import CATEGORIES, CORPORA_DIR, generate_corpora

SEED = 20261223
QUERY_A = "query/query.png"
QUERY_B = "query/query_nomatch.png"
QUERY_KEYS = {"query_a": QUERY_A, "query_b_nomatch": QUERY_B}

# EXIF tag ids
_MAKE, _MODEL, _SOFTWARE, _DATETIME = 0x010F, 0x0110, 0x0131, 0x0132
_EXIF_IFD, _GPS_IFD, _DT_ORIGINAL = 0x8769, 0x8825, 0x9003


def _exif_bytes(software: str, model: str, ts: str, gps: tuple | None = None) -> bytes:
    exif = Image.Exif()
    exif[_MAKE] = "SIMULATED"
    exif[_MODEL] = model
    exif[_SOFTWARE] = software
    exif[_DATETIME] = ts
    exif[_EXIF_IFD] = {_DT_ORIGINAL: ts}
    if gps is not None:
        lat, lon = gps  # synthetic coordinates only
        r = lambda v: tuple(IFDRational(int(x), 1) for x in v)  # noqa: E731
        exif[_GPS_IFD] = {0: b"\x02\x03\x00\x00", 1: "N", 2: r(lat), 3: "E", 4: r(lon)}
    return exif.tobytes()


def _query_a_image() -> Image.Image:
    rng = random.Random(f"{SEED}:A")
    img = Image.new("RGB", (256, 256), (20, 24, 60))
    d = ImageDraw.Draw(img)
    for i, rad in enumerate(range(120, 0, -15)):
        col = (rng.randrange(80, 256), rng.randrange(0, 200), rng.randrange(60, 256))
        d.ellipse([128 - rad, 128 - rad, 128 + rad, 128 + rad], fill=col if i % 2 == 0 else (10, 10, 30))
    for k in range(0, 256, 40):
        d.line([(k, 0), (k + 120, 256)], fill=(255, 220, 0), width=6)
    d.rectangle([20, 20, 90, 70], fill=(0, 180, 120))
    d.text((8, 240), "SIMULATED QUERY A", fill=(255, 255, 255))
    return img


def _query_b_image() -> Image.Image:
    rng = random.Random(f"{SEED}:B")
    img = Image.new("RGB", (256, 256), (240, 240, 230))
    d = ImageDraw.Draw(img)
    for x in range(0, 256, 32):
        d.rectangle([x, 0, x + 14, 256], fill=(rng.randrange(256), 40, rng.randrange(256)))
    for _ in range(6):
        x, y = rng.randrange(200), rng.randrange(200)
        d.polygon([(x, y + 50), (x + 25, y), (x + 50, y + 50)], fill=(0, 0, rng.randrange(256)))
    d.text((8, 240), "SIMULATED QUERY B (no match)", fill=(0, 0, 0))
    return img


def _genuine_image() -> Image.Image:
    rng = random.Random(f"{SEED}:G")
    img = Image.new("RGB", (256, 256))
    px = img.load()
    for y in range(256):
        for x in range(256):
            px[x, y] = ((x * 3 + y) % 256, (y * 2) % 256, (x ^ y) % 256)
    d = ImageDraw.Draw(img)
    for _ in range(4):
        x, y = rng.randrange(180), rng.randrange(180)
        d.rectangle([x, y, x + 60, y + 30], outline=(255, 255, 255), width=3)
    d.text((8, 240), "SIMULATED GENUINE", fill=(255, 255, 255))
    return img


def _encode(img: Image.Image, fmt: str, exif: bytes | None = None, **kw) -> bytes:
    buf = io.BytesIO()
    if exif is not None:
        kw["exif"] = exif
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def _build_cases() -> tuple[dict[str, bytes], list[dict]]:
    """Return {relpath: bytes} for queries and a list of seeded-case specs."""
    qa = _query_a_image()
    qa_bytes = _encode(qa, "PNG", _exif_bytes("SIM-CamApp 1.0", "SIM-CAM X1", "2026:11:02 09:15:00"))
    qb_bytes = _encode(_query_b_image(), "PNG", _exif_bytes("SIM-CamApp 1.0", "SIM-CAM X1", "2026:11:03 14:40:00"))
    queries = {QUERY_A: qa_bytes, QUERY_B: qb_bytes}

    near = qa.crop((8, 8, 248, 248)).resize((180, 180), Image.LANCZOS)
    near_bytes = _encode(near, "JPEG", _exif_bytes("SIM-Social Recompressor 2.3", "SIM-CAM X1",
                                                   "2026:11:04 18:05:00"), quality=60)

    manip = qa.copy()
    rng = random.Random(f"{SEED}:M")
    patch = Image.new("RGB", (64, 64), (rng.randrange(256), rng.randrange(256), rng.randrange(256)))
    ImageDraw.Draw(patch).ellipse([8, 8, 56, 56], fill=(250, 250, 250))
    manip.paste(patch, (150, 30))
    box = (40, 150, 120, 230)
    manip.paste(manip.crop(box).filter(ImageFilter.GaussianBlur(6)), box[:2])
    manip_bytes = _encode(manip, "JPEG", _exif_bytes("SIM-PhotoEditor 9.1", "SIM-CAM X1",
                                                     "2026:11:06 22:30:00"), quality=90)

    genuine_bytes = _encode(_genuine_image(), "JPEG",
                            _exif_bytes("SIM-CamApp 1.0", "SIM-CAM Z9", "2026:11:01 07:00:00",
                                        gps=((12, 34, 56), (65, 43, 21))), quality=92)

    stripped_bytes = _encode(qa, "PNG")  # same pixels, no EXIF at all

    cases = [
        {"file": "surface_web/case1_exact_copy.png", "case_no": 1, "case": "exact_copy",
         "bytes": qa_bytes, "match": {"query_a": True, "query_b_nomatch": False},
         "ref": ("url", "https://simulated.example.com/repost/000001")},
        {"file": "social_media/case2_near_copy.jpg", "case_no": 2, "case": "near_copy",
         "bytes": near_bytes, "match": {"query_a": True, "query_b_nomatch": False},
         "ref": ("url", "https://simulated-social.example/post/000002")},
        {"file": "deep_web/case4_genuine.jpg", "case_no": 4, "case": "genuine",
         "bytes": genuine_bytes, "match": {"query_a": False, "query_b_nomatch": False},
         "ref": ("dataset_id", "SIM-DEEP-FORUM-0004")},
        {"file": "dark_web/case5_manipulated.jpg", "case_no": 5, "case": "manipulated_copy",
         "bytes": manip_bytes, "match": {"query_a": True, "query_b_nomatch": False},
         "ref": ("dataset_id", "SIM-ONION-DUMP-0005")},
        {"file": "social_media/case7_metadata_stripped.png", "case_no": 7, "case": "metadata_stripped",
         "bytes": stripped_bytes, "match": {"query_a": True, "query_b_nomatch": False},
         "ref": ("url", "https://simulated-social.example/post/000007")},
    ]
    return queries, cases


def _exif_summary(raw: bytes) -> str:
    with Image.open(io.BytesIO(raw)) as im:
        ex = im.getexif()
    if not ex:
        return "none (stripped)"
    parts = [f"{ex.get(_SOFTWARE)}", f"{ex.get(_MODEL)}", f"{ex.get(_DATETIME)}"]
    if ex.get_ifd(_GPS_IFD):
        parts.append("GPS (synthetic)")
    return " | ".join(parts)


def seed_demo(out_dir: Path | str = CORPORA_DIR) -> list[dict]:
    """Regenerate base corpora, add the seeded cases and ground truth. Returns created rows."""
    out_dir = Path(out_dir)
    generate_corpora(out_dir)  # deterministic base; resets metadata.json
    queries, cases = _build_cases()
    rows: list[dict] = []

    (out_dir / "query").mkdir(parents=True, exist_ok=True)
    for rel, raw in queries.items():
        (out_dir / rel).write_bytes(raw)
        rows.append({"file": rel, "case_no": 6 if rel == QUERY_B else 0,
                     "case": "query_no_match" if rel == QUERY_B else "query",
                     "source_category": "query", "sha256": hashlib.sha256(raw).hexdigest(),
                     "exif": _exif_summary(raw), "simulated": True})

    seeded_by_cat: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for c in cases:
        raw = c["bytes"]
        (out_dir / c["file"]).write_bytes(raw)
        cat, fname = c["file"].split("/")
        sha = hashlib.sha256(raw).hexdigest()
        seeded_by_cat[cat].append({
            "file": fname, "source_category": cat, c["ref"][0]: c["ref"][1],
            "collected_at": f"2026-12-0{c['case_no']}T12:00:00+00:00", "sha256": sha,
            "simulated": True, "label": "SIMULATED", "case": c["case"], "case_no": c["case_no"],
        })
        rows.append({"file": c["file"], "case_no": c["case_no"], "case": c["case"],
                     "source_category": cat, "sha256": sha, "exif": _exif_summary(raw),
                     "simulated": True})

    gt_files: dict[str, dict] = {}
    for cat in CATEGORIES:
        meta_path = out_dir / cat / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["items"].extend(seeded_by_cat[cat])
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for item in meta["items"]:
            rel = f"{cat}/{item['file']}"
            gt_files[rel] = {
                "case": item.get("case", "unrelated"),
                "case_no": item.get("case_no", 3),
                "match": {"query_a": False, "query_b_nomatch": False},
                "sha256": item["sha256"],
            }
    for c in cases:
        gt_files[c["file"]]["match"] = c["match"]

    ground_truth = {
        "simulated": True,
        "label": "SIMULATED",
        "seed": SEED,
        "rule": "match = file derived from the query image (exact, near, manipulated, stripped)",
        "queries": {k: {"file": v, "sha256": hashlib.sha256(queries[v]).hexdigest()}
                    for k, v in QUERY_KEYS.items()},
        "files": dict(sorted(gt_files.items())),
    }
    (out_dir / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    for r in seed_demo():
        print(r["case_no"], r["case"], r["file"], r["exif"])
