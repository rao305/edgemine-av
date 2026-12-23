#!/usr/bin/env python3
"""Selectively download RefAV scenario mining files and Argoverse 2 sensor val logs.

All sources are public and need no credentials (anonymous HTTPS on the argoverse bucket).
Only the files needed by this project are fetched; lidar sweeps and the other six cameras
are never downloaded.

Examples
--------
    python scripts/download_data.py refav
    python scripts/download_data.py logs --split val
    python scripts/download_data.py camera --split val --logs 2          # first 2 val logs, all frames
    python scripts/download_data.py camera --split val --stride 10        # ~2 Hz subset of every log
    python scripts/download_data.py camera --split val --eval-timestamps  # nearest frame per 2 Hz eval timestamp
    python scripts/download_data.py verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET_URL = "https://argoverse.s3.amazonaws.com"
REFAV_PREFIX = "tasks/scenario_mining/"
SENSOR_PREFIX = "datasets/av2/sensor/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

REFAV_FILES = [
    "README.md",
    "log_prompt_pairs_train.json",
    "log_prompt_pairs_val.json",
    "log_prompt_pairs_test.json",
    "scenario_mining_val_annotations.feather",
]
LOG_FILES = ["annotations.feather", "city_SE3_egovehicle.feather"]
LOG_DIRS = ["calibration/", "map/"]
FRONT_CAMERA = "ring_front_center"


def list_objects(prefix: str, delimiter: str | None = None) -> list[tuple[str, int, str]]:
    """List (key, size, etag) under a prefix, following continuation tokens."""
    out: list[tuple[str, int, str]] = []
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if delimiter:
            query["delimiter"] = delimiter
        if token:
            query["continuation-token"] = token
        url = f"{BUCKET_URL}/?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            root = ET.fromstring(resp.read())
        for c in root.findall("s:Contents", NS):
            out.append(
                (
                    c.find("s:Key", NS).text,
                    int(c.find("s:Size", NS).text),
                    c.find("s:ETag", NS).text.strip('"'),
                )
            )
        if delimiter:
            for c in root.findall("s:CommonPrefixes", NS):
                out.append((c.find("s:Prefix", NS).text, 0, ""))
        if root.find("s:IsTruncated", NS).text == "false":
            return out
        token = root.find("s:NextContinuationToken", NS).text


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(key: str, dest: Path, size: int, etag: str) -> str:
    """Download one object unless a local copy already matches. Returns 'cached' or 'downloaded'."""
    cached = dest.exists() and dest.stat().st_size == size
    if cached and ("-" in etag or md5_file(dest) == etag):
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{BUCKET_URL}/{urllib.parse.quote(key)}"
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if tmp.stat().st_size != size:
        tmp.unlink()
        raise OSError(f"size mismatch for {key}")
    if "-" not in etag and md5_file(tmp) != etag:
        tmp.unlink()
        raise OSError(f"md5 mismatch for {key}")
    tmp.replace(dest)
    return "downloaded"


def download_many(jobs: list[tuple[str, Path, int, str]], workers: int = 16) -> dict[str, int]:
    counts = {"cached": 0, "downloaded": 0}
    with ThreadPoolExecutor(workers) as ex:
        for status in ex.map(lambda j: fetch(*j), jobs):
            counts[status] += 1
    return counts


def val_log_ids(data_dir: Path, split: str) -> list[str]:
    pairs = data_dir / "refav" / f"log_prompt_pairs_{split}.json"
    with open(pairs) as f:
        return sorted(json.load(f))


def cmd_refav(args) -> None:
    listing = {k: (s, e) for k, s, e in list_objects(REFAV_PREFIX)}
    jobs = []
    for name in REFAV_FILES + (["scenario_mining_train_annotations.feather"] if args.train else []):
        key = REFAV_PREFIX + name
        size, etag = listing[key]
        print(f"{key}: {size} bytes")
        jobs.append((key, args.data_dir / "refav" / name, size, etag))
    print(download_many(jobs))


def cmd_logs(args) -> None:
    logs = val_log_ids(args.data_dir, args.split)
    if args.limit:
        logs = logs[: args.limit]
    jobs = []
    total = 0
    for log_id in logs:
        prefix = f"{SENSOR_PREFIX}{args.split}/{log_id}/"
        for key, size, etag in list_objects(prefix):
            rel = key[len(prefix) :]
            if rel in LOG_FILES or any(rel.startswith(d) for d in LOG_DIRS):
                jobs.append((key, args.data_dir / "av2" / args.split / log_id / rel, size, etag))
                total += size
    print(f"{len(logs)} logs, {len(jobs)} files, {total} bytes")
    if args.dry_run:
        return
    print(download_many(jobs))


def eval_timestamps(log_dir: Path, stride: int = 5) -> list[int]:
    """Sorted unique lidar timestamps of a log, keeping every stride-th (2 Hz at stride 5)."""
    import pandas as pd

    ts = pd.read_feather(log_dir / "annotations.feather", columns=["timestamp_ns"])["timestamp_ns"]
    return sorted(int(t) for t in ts.unique())[::stride]


def nearest_frames(frames: list[tuple[str, int, str]], timestamps: list[int]) -> list:
    """Pick, for each timestamp, the camera object whose file timestamp is closest to it."""
    from bisect import bisect_left

    keyed = sorted((int(Path(k).stem), (k, s, e)) for k, s, e in frames)
    cam_ts = [t for t, _ in keyed]
    picked = {}
    for t in timestamps:
        i = bisect_left(cam_ts, t)
        cands = [j for j in (i - 1, i) if 0 <= j < len(keyed)]
        j = min(cands, key=lambda c: abs(cam_ts[c] - t))
        picked[keyed[j][0]] = keyed[j][1]
    return [picked[k] for k in sorted(picked)]


def cmd_camera(args) -> None:
    logs = val_log_ids(args.data_dir, args.split)
    if args.log_ids:
        logs = [x for x in logs if x in set(args.log_ids)]
    if args.logs:
        logs = logs[: args.logs]
    jobs = []
    total = 0
    for log_id in logs:
        prefix = f"{SENSOR_PREFIX}{args.split}/{log_id}/sensors/cameras/{args.camera}/"
        frames = sorted(list_objects(prefix), key=lambda x: x[0])
        if args.eval_timestamps:
            eval_ts = eval_timestamps(args.data_dir / "av2" / args.split / log_id)
            frames = nearest_frames(frames, eval_ts)
        for key, size, etag in frames[:: args.stride]:
            dest = args.data_dir / "av2" / args.split / log_id / "sensors/cameras" / args.camera
            jobs.append((key, dest / key.rsplit("/", 1)[1], size, etag))
            total += size
    print(f"{len(logs)} logs, {len(jobs)} frames, {total} bytes")
    if args.dry_run:
        return
    print(download_many(jobs, workers=32))


def cmd_verify(args) -> None:
    manifest_path = args.data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    bad = 0
    files = sorted(p for p in args.data_dir.rglob("*") if p.is_file() and p != manifest_path)
    new = {}
    for p in files:
        rel = str(p.relative_to(args.data_dir))
        digest = sha256_file(p)
        new[rel] = {"bytes": p.stat().st_size, "sha256": digest}
        if rel in manifest and manifest[rel]["sha256"] != digest:
            bad += 1
            print(f"changed: {rel}")
    if args.write:
        manifest_path.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n")
        print(f"wrote {manifest_path} with {len(new)} files")
    print(f"checked {len(files)} files, {bad} mismatches")
    sys.exit(1 if bad else 0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("refav", help="download RefAV pair lists and val annotations")
    p.add_argument(
        "--train", action="store_true", help="also download the 5.6 GB train annotations"
    )
    p.set_defaults(func=cmd_refav)

    p = sub.add_parser("logs", help="download annotations, poses, calibration and maps")
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="only report file counts and bytes")
    p.set_defaults(func=cmd_logs)

    p = sub.add_parser("camera", help="download front camera frames")
    p.add_argument("--split", default="val")
    p.add_argument("--camera", default=FRONT_CAMERA)
    p.add_argument("--logs", type=int, default=0, help="only the first N logs")
    p.add_argument("--log-ids", nargs="*", default=None)
    p.add_argument("--stride", type=int, default=1, help="keep every k-th frame (10 ~ 2 Hz)")
    p.add_argument(
        "--eval-timestamps",
        action="store_true",
        help="keep the frame nearest to each 2 Hz evaluation timestamp instead of striding",
    )
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_camera)

    p = sub.add_parser("verify", help="check local files against data/manifest.json")
    p.add_argument("--write", action="store_true", help="write the manifest from local files")
    p.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
