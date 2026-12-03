"""Slice the first N decoder layers out of a Qwen3 MoE HF checkpoint (`model.layers.N.*` naming).

Keeps the embeddings, the final norm and lm_head. The slice generates garbage: it is for plumbing checks only.
Usage: python make_qwen_mini.py SRC DST NUM_LAYERS
"""

import json
import os
import re
import shutil
import sys

from safetensors import safe_open
from safetensors.torch import save_file

src, dst, n_layers = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(dst, exist_ok=True)
weight_map = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
layer_re = re.compile(r"^model\.layers\.(\d+)\.")


def keep(name: str) -> bool:
    m = layer_re.match(name)
    return m is None or int(m.group(1)) < n_layers


by_file: dict[str, list[str]] = {}
for name, fname in weight_map.items():
    if keep(name):
        by_file.setdefault(fname, []).append(name)

new_map, total = {}, 0
files = sorted(by_file)
for i, fname in enumerate(files, 1):
    out = f"model-{i:05d}-of-{len(files):05d}.safetensors"
    tensors = {}
    with safe_open(os.path.join(src, fname), framework="pt", device="cpu") as f:
        for name in by_file[fname]:
            t = f.get_tensor(name)
            tensors[name] = t.contiguous()
            total += t.numel() * t.element_size()
    save_file(tensors, os.path.join(dst, out), metadata={"format": "pt"})
    for name in tensors:
        new_map[name] = out
    print(f"[{i}/{len(files)}] {fname} -> {out}: {len(tensors)} tensors", flush=True)

json.dump({"metadata": {"total_size": total}, "weight_map": new_map},
          open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)

cfg = json.load(open(os.path.join(src, "config.json")))
cfg["num_hidden_layers"] = n_layers
cfg["max_window_layers"] = min(cfg.get("max_window_layers", n_layers), n_layers)
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)

for entry in os.listdir(src):
    if entry.endswith(".safetensors") or entry in ("model.safetensors.index.json", "config.json", ".cache"):
        continue
    p = os.path.join(src, entry)
    if os.path.isdir(p):
        shutil.copytree(p, os.path.join(dst, entry), dirs_exist_ok=True)
    else:
        shutil.copy2(p, os.path.join(dst, entry))
print("done:", dst, "tensors", len(new_map), "bytes", total, "layers", n_layers)
