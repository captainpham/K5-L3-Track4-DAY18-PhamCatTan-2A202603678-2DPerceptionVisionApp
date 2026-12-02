"""Group near-duplicate images and split train/val/test at group level.

    python src/make_splits.py [--test 300 --val 1500 --hamming 8 --seed 0]

The dataset has no video/session ids (files are random ids or pinterest/google
ids), so leakage control is done with a perceptual hash: images whose 64-bit
pHash differ in <= --hamming bits are unioned into one group, and a whole group
always goes to the same split. Writes data/splits/{train,val,test}.txt and
data/splits/split_report.json.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import DEFAULT_DATA_ROOT, SPLIT_DIR, list_images


def phash64(path: Path) -> int:
    import imagehash
    from PIL import Image

    with Image.open(path) as im:
        return int(str(imagehash.phash(im.convert("L"))), 16)


def popcount64(x: np.ndarray) -> np.ndarray:
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return table[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)


def source_of(rid: str) -> str:
    return rid.split("_", 1)[0] if "_" in rid else "random_id"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--test", type=int, default=300, help="test images (to be hand-checked)")
    ap.add_argument("--val", type=int, default=1500)
    ap.add_argument("--hamming", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=SPLIT_DIR)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images = list_images(args.data_root)
    ids = list(images)
    cache = args.out / "phash.json"
    hashes = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [i for i in ids if i not in hashes]
    if todo:
        print(f"hashing {len(todo)} images ...")
        with ThreadPoolExecutor(8) as ex:
            for rid, h in zip(todo, ex.map(lambda r: phash64(images[r]), todo)):
                hashes[rid] = f"{h:016x}"
        cache.write_text(json.dumps(hashes))

    H = np.array([int(hashes[i], 16) for i in ids], dtype=np.uint64)
    parent = list(range(len(ids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    n_pairs = 0
    for s in range(0, len(ids), 512):
        d = popcount64(H[s:s + 512, None] ^ H[None, :])
        rows, cols = np.nonzero(d <= args.hamming)
        for r, c in zip(rows + s, cols):
            if c > r:
                n_pairs += 1
                ra, rb = find(r), find(c)
                if ra != rb:
                    parent[ra] = rb

    groups = defaultdict(list)
    for i, rid in enumerate(ids):
        groups[find(i)].append(rid)
    groups = list(groups.values())
    random.Random(args.seed).shuffle(groups)

    split = {"test": [], "val": [], "train": []}
    for g in groups:
        if len(split["test"]) < args.test:
            split["test"] += g
        elif len(split["val"]) < args.val:
            split["val"] += g
        else:
            split["train"] += g
    for name, lst in split.items():
        (args.out / f"{name}.txt").write_text("\n".join(sorted(lst)) + "\n", encoding="utf-8")

    sizes = Counter(len(g) for g in groups)
    report = {
        "images": len(ids), "groups": len(groups), "near_duplicate_pairs": n_pairs,
        "hamming_threshold": args.hamming, "seed": args.seed,
        "largest_groups": sorted((len(g) for g in groups), reverse=True)[:10],
        "images_in_multi_image_groups": sum(n * c for n, c in sizes.items() if n > 1),
        "split_sizes": {k: len(v) for k, v in split.items()},
        "source_by_split": {k: dict(Counter(source_of(r) for r in v)) for k, v in split.items()},
    }
    (args.out / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
