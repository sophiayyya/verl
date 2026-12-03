"""Summarize per-rank allocator probes: python3 memsum.py <logs>/<jobid>-mem [...]

Per job: for every probe tag, min / mean / max over ranks of current and peak allocated GiB, in time order per rank.
"""
import glob, os, re, sys
from collections import defaultdict

for d in sys.argv[1:]:
    per_rank = {}
    for p in sorted(glob.glob(os.path.join(d, "rank*.log"))):
        if not re.fullmatch(r"rank\d+\.log", os.path.basename(p)):
            continue
        rows = []
        for line in open(p):
            m = re.match(r"(\S+) (\S+) rank=(\d+) (.*?) alloc_gb=(\S+) reserved_gb=(\S+) peak_alloc_gb=(\S+) peak_reserved_gb=(\S+)", line)
            if m:
                rows.append((float(m.group(1)), m.group(2), m.group(4), float(m.group(5)), float(m.group(6)), float(m.group(7)), float(m.group(8))))
        per_rank[int(re.search(r"rank(\d+)", os.path.basename(p)).group(1))] = rows
    print(f"=== {d}: {len(per_rank)} ranks, {sum(len(v) for v in per_rank.values())} probes")
    if not per_rank:
        continue
    # index probes per rank by (role, tag, occurrence)
    seq = defaultdict(dict)
    order = []
    for r, rows in per_rank.items():
        cnt = defaultdict(int)
        for t, role, tag, a, res, pa, pr in rows:
            k = (role, tag, cnt[(role, tag)]); cnt[(role, tag)] += 1
            seq[k][r] = (t, a, res, pa, pr)
            if r == min(per_rank) :
                order.append(k)
    t0 = min(v[0] for k in order for v in seq[k].values())
    print(f"{'t(s)':>7} {'role':5} {'#':>2} {'tag':58} {'n':>3} | alloc min/mean/max | reserved max | peak_alloc min/mean/max | peak_res max")
    for k in order:
        vals = list(seq[k].values())
        a = [v[1] for v in vals]; res = [v[2] for v in vals]; pa = [v[3] for v in vals]; pr = [v[4] for v in vals]
        t = min(v[0] for v in vals) - t0
        print(f"{t:7.0f} {k[0]:5} {k[2]:2d} {k[1]:58} {len(vals):3d} | {min(a):6.2f} {sum(a)/len(a):6.2f} {max(a):6.2f} | {max(res):6.2f} | {min(pa):6.2f} {sum(pa)/len(pa):6.2f} {max(pa):6.2f} | {max(pr):6.2f}")
