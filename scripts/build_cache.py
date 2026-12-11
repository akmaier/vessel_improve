#!/usr/bin/env python3
"""Build the common cache (vessel/data.py) for the named datasets (default: all) and write splits/<name>.json."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vessel.data import DATASETS, build_cache

for name in sys.argv[1:] or list(DATASETS):
    t = time.time()
    m = build_cache(name)
    print(f"{name}: {m['n']} images, split: {m['split_source']}, {time.time() - t:.0f}s", flush=True)
