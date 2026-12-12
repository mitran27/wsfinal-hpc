"""CPU-node probe (qwave.sh probe): PyTorch threads, and a memory-mapped read of the largest cached training split.

Prints the batch read rate and peak memory, so the CPU stages' memory request and time limits can be checked before
the real jobs go in."""
import os
import resource
import sys
import time
from pathlib import Path

import torch

os.environ["RERANK_Q_MMAP"] = "1"
from rerank.q.store import Cache, TrainSampler  # noqa: E402

work = Path(sys.argv[1])
print("torch", torch.__version__, "threads", torch.get_num_threads(), "cuda", torch.cuda.is_available(), flush=True)
splits = sorted(work.glob("features/*/qtrain*/vectors.npy"), key=lambda p: p.stat().st_size)
if not splits:
    sys.exit("no cached training split under " + str(work / "features"))
d = splits[-1].parent
t = time.time()
c = Cache(d, torch.device("cpu"))
print(f"{d.parent.name}/{d.name}: {c.vec.shape} ({splits[-1].stat().st_size / 2**30:.1f} GB) opened in "
      f"{time.time() - t:.0f} s (memory-mapped: {c.mmap})", flush=True)
s = TrainSampler(c, seed=1)
t = time.time()
for _ in range(20):
    b = c.batch(s.pools(64), torch.device("cpu"))
dt = (time.time() - t) / 20
print(f"training batch (64 queries): {dt:.2f} s each; 3000 steps ~ {3000 * dt / 60:.0f} min of reading; "
      f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == 'darwin' else 2**20):.2f} GB", flush=True)
