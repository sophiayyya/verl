"""python3 detail.py <jobid-mem dir>...  -- what stays on the GPU after each offload (mean over ranks)"""
import glob, json, os, sys
from collections import defaultdict
for d in sys.argv[1:]:
    recs = defaultdict(list)   # occurrence index -> records over ranks
    fails = 0
    for p in sorted(glob.glob(os.path.join(d, "rank*.detail.log"))):
        i = 0
        for line in open(p):
            if line.startswith("probe failed"):
                fails += 1; continue
            recs[i].append(json.loads(line)); i += 1
    print(f"=== {d}: {len(recs)} offloads, probe failures {fails}")
    for i in sorted(recs):
        rs = recs[i]; n = len(rs)
        fields = defaultdict(float); dts = defaultdict(float)
        for r in rs:
            for k, v in r["param_field_gib"].items(): fields[k] += v / n
            for k, v in r["cuda_storage_gib_by_dtype"].items(): dts[k] += v / n
        tot = sum(r["cuda_storage_gib_total"] for r in rs) / n
        tag = rs[0]["tag"].replace("after_to_cpu ", "")
        print(f"  #{i:2d} {tag:38s} ranks={n} quantized_params={rs[0]['quantized_params']} total={tot:.3f} | fields: " +
              " ".join(f"{k}={v:.3f}" for k, v in sorted(fields.items())) + " | dtypes: " + " ".join(f"{k}={v:.3f}" for k, v in sorted(dts.items())))
    last = recs[max(recs)][0] if recs else None
    if last: print("  largest storages on rank", last["rank"], "at the last offload:", last["largest"][:6])
