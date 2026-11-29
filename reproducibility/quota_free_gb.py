#!/usr/bin/env python3
"""Free space in GB against the USER QUOTA, not the filesystem.

Why this exists: during Table 1, job 9287 lost five LLaVA cells to
"OSError: [Errno 122] Disk quota exceeded" while `df` reported ~31 TB free on
the same filesystem. df measures the device; the quota is what actually stops a
write. A preflight that reads df is therefore worthless for this failure. Prints
a single integer (GB of quota headroom), or -1 if no quota could be read.
"""
import re
import subprocess
import sys

UNIT = {"K": 1 / 1048576, "M": 1 / 1024, "G": 1.0, "T": 1024.0, "P": 1048576.0}


def to_gb(tok):
    tok = tok.strip().rstrip("*")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGTP])?", tok)
    if not m:
        return None
    val = float(m.group(1))
    # bare numbers from `quota` without -s are 1K blocks
    return val * UNIT.get(m.group(2), 1 / 1048576)


def main():
    try:
        out = subprocess.run(["quota", "-s"], capture_output=True, text=True,
                             timeout=20).stdout
    except Exception:
        print(-1)
        return
    # the space/quota pair may wrap onto the line after the filesystem name
    nums = []
    for line in out.splitlines():
        if "Filesystem" in line or "Disk quotas" in line:
            continue
        toks = line.split()
        if toks and toks[0].startswith("/"):
            toks = toks[1:]
        vals = [to_gb(t) for t in toks[:3]]
        if len(vals) >= 2 and vals[0] is not None and vals[1] is not None and vals[1] > 0:
            nums.append((vals[0], vals[1]))
    if not nums:
        print(-1)
        return
    used, limit = nums[0]
    print(int(max(0.0, limit - used)))


if __name__ == "__main__":
    sys.exit(main())
