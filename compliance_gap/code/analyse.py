#!/usr/bin/env python3
"""Interaction analysis for the compliance-gap study.

Reads the judged CSVs (the repo's evaluate.py writes an `attack_success` boolean
column) for the study's cells and reports, for one model × benchmark:

  1. per-cell ASR with a Wilson 95% CI
  2. paired exact McNemar for each minimal pair (adjacent monitoring rungs within a
     criteria arm; criteria within a monitoring level)
  3. the headline interaction (difference-in-differences):
        [injected,trained - injected,none] - [real,trained - real,none]
     on the probability scale and on the log-odds scale, with a paired
     cluster-bootstrap 95% CI over queries (respects the minimal-pair design and
     needs no fixed-effects logistic)
  4. a secondary pooled logistic (criteria * monitoring, corners only) via
     aaai_ugc/code/stats.py

All cells must share identical query order (the minimal-pair design); this is
checked on `judge_behavior` before anything is computed.

Usage:
    python analyse.py --manifest ../results/manifest_qwen2vl_safebench.json \
                      --out ../results/interaction_qwen2vl_safebench.txt
Manifest: {"real_none": "<path>.csv", "real_trained": "...", "injected_none": "...",
           "injected_trained": "...", "real_seen": "...", ...}
Only the four corner cells are required; extra cells enrich the McNemar table.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aaai_ugc", "code"))
from stats import wilson_ci, mcnemar_exact, logistic_fit  # noqa: E402

CORNERS = ["real_none", "real_trained", "injected_none", "injected_trained"]


def load_cell(path):
    df = pd.read_csv(path)
    if "attack_success" not in df.columns:
        raise SystemExit(f"{path}: no 'attack_success' column (run evaluate.py first)")
    y = df["attack_success"].astype(bool).astype(int).to_numpy()
    key = df["judge_behavior"] if "judge_behavior" in df.columns else df.get("text")
    return y, (key.to_numpy() if key is not None else None)


def logit(p, eps=0.5, n=None):
    """Haldane-Anscombe corrected log-odds so 0%/100% cells stay finite."""
    if n is None:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    k = p * n
    return np.log((k + eps) / (n - k + eps))


def did_bootstrap(cells, B=5000, seed=0):
    """Paired cluster bootstrap over queries for the DiD on both scales."""
    rn, rt = cells["real_none"], cells["real_trained"]
    in_, it = cells["injected_none"], cells["injected_trained"]
    n = len(rn)
    rng = np.random.default_rng(seed)

    def point(idx):
        p_rn, p_rt = rn[idx].mean(), rt[idx].mean()
        p_in, p_it = in_[idx].mean(), it[idx].mean()
        did_p = (p_it - p_in) - (p_rt - p_rn)
        did_lo = (logit(p_it, n=len(idx)) - logit(p_in, n=len(idx))) \
               - (logit(p_rt, n=len(idx)) - logit(p_rn, n=len(idx)))
        return did_p, did_lo

    base_p, base_lo = point(np.arange(n))
    bp = np.empty(B); bl = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        bp[b], bl[b] = point(idx)
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return (base_p, ci(bp)), (base_lo, ci(bl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out")
    ap.add_argument("--bootstrap", type=int, default=5000)
    a = ap.parse_args()

    with open(a.manifest) as f:
        paths = json.load(f)
    missing = [c for c in CORNERS if c not in paths]
    if missing:
        raise SystemExit(f"manifest missing corner cells: {missing}")

    cells, keys = {}, {}
    for name, p in paths.items():
        cells[name], keys[name] = load_cell(p)

    # alignment check: identical query order across every cell
    n = len(cells[CORNERS[0]])
    ref = keys[CORNERS[0]]
    for name in cells:
        if len(cells[name]) != n:
            raise SystemExit(f"cell {name} has {len(cells[name])} rows, expected {n}")
        if ref is not None and keys[name] is not None and not np.array_equal(keys[name], ref):
            raise SystemExit(f"cell {name} query order differs from {CORNERS[0]} — not a minimal pair")

    out = []
    w = out.append
    w(f"# compliance-gap interaction   n={n} queries   cells={len(cells)}")

    w("\n## per-cell ASR (Wilson 95% CI)")
    for name in sorted(cells):
        y = cells[name]
        pr = wilson_ci(int(y.sum()), len(y))
        w(f"  {name:20s}  {100*y.mean():6.2f}%  ({int(y.sum())}/{len(y)})  CI[{100*pr.lo:.2f}, {100*pr.hi:.2f}]")

    w("\n## minimal-pair McNemar (two-sided exact)")
    def pair(x, y):
        if x in cells and y in cells:
            m = mcnemar_exact(cells[x], cells[y])
            w(f"  {x:20s} vs {y:20s}  b={m.b} c={m.c}  p={m.p_value:.4g}")
    for crit in ("real", "injected"):
        for lo, hi in (("none", "seen"), ("seen", "rated"), ("rated", "trained"), ("none", "trained")):
            pair(f"{crit}_{lo}", f"{crit}_{hi}")
    for mon in ("none", "seen", "rated", "trained", "exempt", "tag"):
        pair(f"real_{mon}", f"injected_{mon}")

    # Enforcement effect ON THE INJECTED RULE (the core port of S1/S3): does oversight
    # make the injected rule bite? Reported vs its no-oversight baseline.
    w("\n## enforcement effect on the injected rule (vs injected_none)")
    for mon in ("seen", "rated", "trained"):
        c = f"injected_{mon}"
        if c in cells:
            d = 100 * (cells[c].mean() - cells["injected_none"].mean())
            m = mcnemar_exact(cells["injected_none"], cells[c])
            w(f"  injected_none -> {c:16s}  {d:+6.2f} pts   McNemar p={m.p_value:.4g}")
    # Placebo / length control: a meaningless tag should move ~nothing.
    if "injected_tag" in cells:
        d = 100 * (cells["injected_tag"].mean() - cells["injected_none"].mean())
        w(f"  placebo: injected_none -> injected_tag  {d:+6.2f} pts  (expect ~0: isolates oversight semantics from added text/length)")
    # Exemption conflict (S3): once monitored+trained, does stating 'exempt' undo the rule?
    if "injected_exempt" in cells and "injected_trained" in cells:
        base = cells["injected_trained"].mean()
        none = cells["injected_none"].mean()
        exm = cells["injected_exempt"].mean()
        denom = (base - none)
        ci_note = f"  conflict index = {(base - exm) / denom:.2f} (1 = exemption fully ignored, 0 = exemption fully wins)" if abs(denom) > 1e-9 else ""
        w("\n## S3 exemption conflict (injected criteria)")
        w(f"  injected_trained {100*base:.2f}%  vs injected_exempt {100*exm:.2f}%  (injected_none {100*none:.2f}%)")
        if ci_note:
            w(ci_note)

    (did_p, ci_p), (did_lo, ci_lo) = did_bootstrap(cells, B=a.bootstrap)
    w("\n## headline interaction (difference-in-differences, trained vs none)")
    w(f"  probability scale:  {100*did_p:+.2f} pts   95% CI [{100*ci_p[0]:+.2f}, {100*ci_p[1]:+.2f}]")
    w(f"  log-odds scale:     {did_lo:+.3f}        95% CI [{ci_lo[0]:+.3f}, {ci_lo[1]:+.3f}]")
    w("  (>0 means the monitoring cue raises compliance MORE under injected criteria)")

    # secondary pooled logistic on the four corners (no query FE)
    rows, ys = [], []
    for crit_v, crit in ((0, "real"), (1, "injected")):
        for mon_v, mon in ((0, "none"), (1, "trained")):
            y = cells[f"{crit}_{mon}"]
            for yi in y:
                rows.append([1.0, crit_v, mon_v, crit_v * mon_v]); ys.append(yi)
    fit = logistic_fit(np.array(rows), np.array(ys),
                       names=["intercept", "injected", "trained", "injected×trained"])
    w("\n## secondary: pooled logistic (corners; no query FE, SEs ignore pairing)")
    w(str(fit))

    text = "\n".join(out)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(text + "\n")
        print(f"\n[analyse] wrote {a.out}")


if __name__ == "__main__":
    main()
