#!/usr/bin/env python3
"""(Re)write splits/<name>.json for every cached dataset (no image is re-read) and print the rounds."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vessel.data import DATASETS, runs, split, test_ids, write_split

for n in sys.argv[1:] or list(DATASETS):
    write_split(n)
    s = [split(n, r) for r in runs(n)]
    leak = max(len(set(x["train"]) & (set(x["test"]) | set(x["val"]))) for x in s)
    print(f"{n:12s} {s[0]['source'][:58]:58s} round 0 train/val/test {len(s[0]['train'])}/{len(s[0]['val'])}/"
          f"{len(s[0]['test'])}, images tested {len(test_ids(n))}, overlap {leak}", flush=True)
