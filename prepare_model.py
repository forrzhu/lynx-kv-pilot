#!/usr/bin/env python3
"""Download the pinned public model into an explicit task cache, never home quota."""
import argparse
import json
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("--cache-dir", required=True)
args = parser.parse_args()
cache = Path(args.cache_dir)
cache.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(cache).free < 4_000_000_000:
    raise RuntimeError("Need at least 4 GB free in task cache for pinned 1.5B weights")
path = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306", cache_dir=str(cache),
    allow_patterns=["*.json","*.safetensors","merges.txt","vocab.json","LICENSE","README.md"],
    max_workers=1)
Path("results/model-snapshot.json").write_text(json.dumps({"path":path,"revision":"989aa7980e4cf806f80c7fef2b1adb7bc71aa306"},indent=2)+"\n")
print(path, flush=True)
