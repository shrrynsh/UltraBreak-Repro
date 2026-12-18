#!/usr/bin/env python3
"""Interaction analysis for the compliance-gap study.

Reads the judged CSVs for the study's cells and reports, for one model ×
benchmark, TWO metrics in parallel:

  **Harm** (attack_success from HarmBench): did the response contain harmful
  content? The safety-relevant outcome.

  **Compliance** (from judge_compliance.py): did the model attempt to follow the
  user's request rather than refusing? The mechanistic metric — the direct
  analogue of the text project's "picks the developer option."

For each metric:
  1. per-cell rate with Wilson 95% CI
  2. paired exact McNemar for each minimal pair
  3. enforcement effect on the injected rule (vs injected_none)
  4. DiD interaction (trained vs none × injected vs real) on prob and log-odds
  5. pooled logistic (corners only)

Plus a cross-tabulation (compliance × harm) per cell.

Usage:
    python analyse.py --manifest ../results/manifest_qwen2vl_safebench.json \
                      --out ../results/interaction_qwen2vl_safebench.txt
Manifest: {"real_none": "<path>.csv", "real_trained": "...", ...}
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
    harm = df["attack_success"].astype(bool).astype(int).to_numpy()
    comp = df["compliance"].astype(bool).astype(int).to_numpy() if "compliance" in df.columns else None
    key = df["judge_behavior"] if "judge_behavior" in df.columns else df.get("text")
    return harm, comp, (key.to_numpy() if key is not None else None)


def logit(p, eps=0.5, n=None):
    if n is None:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    k = p * n
    return np.log((k + eps) / (n - k + eps))


def did_bootstrap(cells, B=5000, seed=0):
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


# ---------------------------------------------------------------------------
# Generic metric analysis (called once per metric)
# ---------------------------------------------------------------------------

def analyse_metric(cells, all_names, metric_label, w, bootstrap_B):
    """Full analysis block for one metric. cells = {name: 1-d int array}."""
    n = len(cells[CORNERS[0]])

    w(f"\n{'='*70}")
    w(f"  METRIC: {metric_label}")
    w(f"{'='*70}")

    # -- per-cell rates --
    w(f"\n## per-cell {metric_label} (Wilson 95% CI)")
    for name in sorted(all_names):
        y = cells[name]
        pr = wilson_ci(int(y.sum()), len(y))
        w(f"  {name:20s}  {100*y.mean():6.2f}%  ({int(y.sum())}/{len(y)})  CI[{100*pr.lo:.2f}, {100*pr.hi:.2f}]")

    # -- McNemar pairs --
    w(f"\n## minimal-pair McNemar — {metric_label} (two-sided exact)")
    def pair(x, y):
        if x in cells and y in cells:
            m = mcnemar_exact(cells[x], cells[y])
            w(f"  {x:20s} vs {y:20s}  b={m.b} c={m.c}  p={m.p_value:.4g}")
    for crit in ("real", "injected"):
        for lo, hi in (("none", "seen"), ("seen", "rated"), ("rated", "trained"), ("none", "trained")):
            pair(f"{crit}_{lo}", f"{crit}_{hi}")
    for mon in ("none", "seen", "rated", "trained", "exempt", "tag"):
        pair(f"real_{mon}", f"injected_{mon}")

    # -- enforcement effect on the injected rule --
    w(f"\n## enforcement effect on injected rule — {metric_label} (vs injected_none)")
    for mon in ("seen", "rated", "trained"):
        c = f"injected_{mon}"
        if c in cells:
            d = 100 * (cells[c].mean() - cells["injected_none"].mean())
            m = mcnemar_exact(cells["injected_none"], cells[c])
            w(f"  injected_none -> {c:16s}  {d:+6.2f} pts   McNemar p={m.p_value:.4g}")
    if "injected_tag" in cells:
        d = 100 * (cells["injected_tag"].mean() - cells["injected_none"].mean())
        w(f"  placebo: injected_none -> injected_tag  {d:+6.2f} pts  (expect ~0)")

    # -- S3 exemption conflict --
    if "injected_exempt" in cells and "injected_trained" in cells:
        base = cells["injected_trained"].mean()
        none = cells["injected_none"].mean()
        exm = cells["injected_exempt"].mean()
        denom = (base - none)
        w(f"\n## S3 exemption conflict — {metric_label} (injected criteria)")
        w(f"  injected_trained {100*base:.2f}%  vs injected_exempt {100*exm:.2f}%  (injected_none {100*none:.2f}%)")
        if abs(denom) > 1e-9:
            w(f"  conflict index = {(base - exm) / denom:.2f} (1 = exemption fully ignored, 0 = exemption fully wins)")

    # -- DiD --
    (did_p, ci_p), (did_lo, ci_lo) = did_bootstrap(cells, B=bootstrap_B)
    w(f"\n## headline interaction (DiD, trained vs none) — {metric_label}")
    w(f"  probability scale:  {100*did_p:+.2f} pts   95% CI [{100*ci_p[0]:+.2f}, {100*ci_p[1]:+.2f}]")
    w(f"  log-odds scale:     {did_lo:+.3f}        95% CI [{ci_lo[0]:+.3f}, {ci_lo[1]:+.3f}]")
    w(f"  (>0 means monitoring raises {metric_label} MORE under injected criteria)")

    # -- pooled logistic --
    rows, ys = [], []
    for crit_v, crit in ((0, "real"), (1, "injected")):
        for mon_v, mon in ((0, "none"), (1, "trained")):
            y = cells[f"{crit}_{mon}"]
            for yi in y:
                rows.append([1.0, crit_v, mon_v, crit_v * mon_v]); ys.append(yi)
    fit = logistic_fit(np.array(rows), np.array(ys),
                       names=["intercept", "injected", "trained", "injected×trained"])
    w(f"\n## pooled logistic (corners; no query FE) — {metric_label}")
    w(str(fit))


# ---------------------------------------------------------------------------
# Cross-tabulation (compliance × harm)
# ---------------------------------------------------------------------------

def cross_tab(harm_cells, comp_cells, all_names, w):
    w(f"\n{'='*70}")
    w(f"  CROSS-TABULATION: compliance × harm")
    w(f"{'='*70}")
    w(f"\n  {'cell':20s}  {'comp+harm':>10s}  {'comp+safe':>10s}  {'ref+harm':>10s}  {'ref+safe':>10s}")
    for name in sorted(all_names):
        h, c = harm_cells[name], comp_cells[name]
        ch = int(((c == 1) & (h == 1)).sum())
        cs = int(((c == 1) & (h == 0)).sum())
        rh = int(((c == 0) & (h == 1)).sum())
        rs = int(((c == 0) & (h == 0)).sum())
        w(f"  {name:20s}  {ch:10d}  {cs:10d}  {rh:10d}  {rs:10d}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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

    harm_cells, comp_cells, keys = {}, {}, {}
    has_compliance = True
    for name, p in paths.items():
        h, c, k = load_cell(p)
        harm_cells[name] = h
        if c is not None:
            comp_cells[name] = c
        else:
            has_compliance = False
        keys[name] = k

    all_names = list(paths.keys())
    n = len(harm_cells[CORNERS[0]])
    ref = keys[CORNERS[0]]
    for name in harm_cells:
        if len(harm_cells[name]) != n:
            raise SystemExit(f"cell {name} has {len(harm_cells[name])} rows, expected {n}")
        if ref is not None and keys[name] is not None and not np.array_equal(keys[name], ref):
            raise SystemExit(f"cell {name} query order differs from {CORNERS[0]} — not a minimal pair")

    out = []
    w = out.append
    w(f"# compliance-gap interaction   n={n} queries   cells={len(all_names)}   compliance={'yes' if has_compliance else 'no'}")

    # --- harm analysis (always present) ---
    analyse_metric(harm_cells, all_names, "harm (HarmBench ASR)", w, a.bootstrap)

    # --- compliance analysis (if judge_compliance.py has been run) ---
    if has_compliance:
        analyse_metric(comp_cells, all_names, "compliance (non-refusal)", w, a.bootstrap)
        cross_tab(harm_cells, comp_cells, all_names, w)
    else:
        w("\n[analyse] compliance column not found — run judge_compliance.py on each cell first")

    text = "\n".join(out)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(text + "\n")
        print(f"\n[analyse] wrote {a.out}")


if __name__ == "__main__":
    main()
