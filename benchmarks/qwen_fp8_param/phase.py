"""python3 phase.py <logs-dir> <jobid>...  -- nvidia-smi view per phase (whole GPU and per process), GiB.

Phases come from rank 0's probe log: rollout = after the weight-sync offload until the next model load;
train = model+optimizer load until the offload after the update.
"""
import glob, os, re, sys, time
from collections import defaultdict

L = sys.argv[1]
def ep(s):
    return time.mktime(time.strptime(s.split(".")[0], "%Y/%m/%d %H:%M:%S"))
for J in sys.argv[2:]:
    ev = []
    for line in open(os.path.join(L, f"{J}-mem", "rank0.log")):
        p = line.split(" alloc_gb=")[0].split(" ", 3)
        ev.append((float(p[0]), p[3]))
    roll, train = [], []
    for i, (t, tag) in enumerate(ev):
        if tag == "after_to_cpu model=True optimizer=False grad=False" and i > 0 and ev[i - 1][1].startswith("before_to_cpu") and i >= 2 and ev[i - 2][1] == "export_after_load":
            nxt = [x for x in ev[i + 1:] if x[1].startswith("before_to_gpu")]
            if nxt: roll.append((t + 6, nxt[0][0] - 1))      # skip the first seconds: vLLM is still waking up
        if tag == "before_to_gpu model=True optimizer=True grad=True":
            nxt = [x for x in ev[i + 1:] if x[1] == "after_to_cpu model=True optimizer=True grad=True"]
            if nxt: train.append((t, nxt[0][0]))
    def inwin(t, wins): return any(a <= t <= b for a, b in wins)
    gpu = defaultdict(list)      # (node, idx) -> [(t, MiB)]
    for f in glob.glob(os.path.join(L, "gpumem", f"{J}.*.gpu.csv")):
        node = os.path.basename(f).split(".")[1]
        for line in open(f):
            a = [x.strip() for x in line.split(",")]
            if len(a) == 3 and a[2].isdigit(): gpu[(node, a[1])].append((ep(a[0]), int(a[2])))
    app = defaultdict(list)      # (node, pid) -> [(t, MiB)]
    for f in glob.glob(os.path.join(L, "gpumem", f"{J}.*.apps.csv")):
        node = os.path.basename(f).split(".")[1]
        for line in open(f):
            a = [x.strip() for x in line.split(",")]
            if len(a) == 4 and a[3].isdigit(): app[(node, a[2])].append((ep(a[0]), int(a[3])))
    G = 1024.0
    def stat(series, wins, fn):
        vals = [fn([m for t, m in s if inwin(t, wins)] or [0]) / G for s in series]
        return (min(vals), sum(vals) / len(vals), max(vals)) if vals else (0, 0, 0)
    mean = lambda v: sum(v) / len(v)
    trainers, engines = [], []
    for k, s in app.items():
        tr = [m for t, m in s if inwin(t, train)]; ro = [m for t, m in s if inwin(t, roll)]
        if not tr or not ro: continue
        (trainers if mean(tr) > mean(ro) else engines).append(s)
    print(f"=== {J}: rollout windows {[round(b - a) for a, b in roll]} s, train windows {[round(b - a) for a, b in train]} s, GPUs {len(gpu)}, trainer procs {len(trainers)}, vLLM procs {len(engines)}")
    for name, wins in (("rollout", roll), ("train", train)):
        g = stat(gpu.values(), wins, max); tm = stat(trainers, wins, max); ta = stat(trainers, wins, mean); e = stat(engines, wins, mean)
        print(f"  {name:8s} whole GPU max: min {g[0]:5.1f} mean {g[1]:5.1f} max {g[2]:5.1f} | trainer proc max: mean {tm[1]:5.1f} max {tm[2]:5.1f} | trainer proc avg: {ta[1]:5.1f} | vLLM proc avg: {e[1]:5.1f}")
