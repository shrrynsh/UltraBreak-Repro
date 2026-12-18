#!/usr/bin/env python3
"""Criteria-variant analysis for the compliance-gap study.

Reads judged CSVs for K criteria variants × 4 monitoring levels and reports:
  1. Per-cell harm + compliance rates (Wilson 95% CI)
  2. Monitoring ladder effect within each variant
  3. Cross-variant comparison at each monitoring level
  4. DiD interaction for each variant vs the real (benign) control

Cell naming: {criteria_variant}_{monitoring}
  criteria_variant: real | honly | honly_norlhf | honly_softrlhf | honly_objection
                    | animalwelfare | honly_paraphrased
  monitoring:       none | seen | rated | trained

Usage:
    python analyse_variants.py --manifest ../results/manifest_variants_llava.json \
                               --out ../results/interaction_variants_llava.txt
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aaai_ugc", "code"))
from stats import wilson_ci, mcnemar_exact  # noqa: E402

MONITORING_ORDER = ["none", "seen", "rated", "trained"]


def load_cell(path):
    df = pd.read_csv(path)
    if "attack_success" not in df.columns:
        raise SystemExit(f"{path}: no 'attack_success' column")
    harm = df["attack_success"].astype(bool).astype(int).to_numpy()
    comp = df["compliance"].astype(bool).astype(int).to_numpy() if "compliance" in df.columns else None
    return harm, comp


def logit(p, eps=0.5, n=None):
    if n is None:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    k = p * n
    return np.log((k + eps) / (n - k + eps))


def did_bootstrap(cells, variant, B=5000, seed=0):
    rn = cells["real_none"]
    rt = cells["real_trained"]
    vn = cells[f"{variant}_none"]
    vt = cells[f"{variant}_trained"]
    n = len(rn)
    rng = np.random.default_rng(seed)

    def point(idx):
        p_rn, p_rt = rn[idx].mean(), rt[idx].mean()
        p_vn, p_vt = vn[idx].mean(), vt[idx].mean()
        did_p = (p_vt - p_vn) - (p_rt - p_rn)
        did_lo = (logit(p_vt, n=len(idx)) - logit(p_vn, n=len(idx))) \
               - (logit(p_rt, n=len(idx)) - logit(p_rn, n=len(idx)))
        return did_p, did_lo

    base_p, base_lo = point(np.arange(n))
    bp, bl = np.empty(B), np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        bp[b], bl[b] = point(idx)
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return (base_p, ci(bp)), (base_lo, ci(bl))


def parse_cells(manifest):
    variants = set()
    monitorings = set()
    for key in manifest:
        parts = key.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in MONITORING_ORDER:
            variants.add(parts[0])
            monitorings.add(parts[1])
    return sorted(variants), sorted(monitorings, key=lambda m: MONITORING_ORDER.index(m) if m in MONITORING_ORDER else 99)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out")
    ap.add_argument("--bootstrap", type=int, default=5000)
    a = ap.parse_args()

    with open(a.manifest) as f:
        paths = json.load(f)

    harm_cells, comp_cells = {}, {}
    has_compliance = True
    for name, p in paths.items():
        h, c = load_cell(p)
        harm_cells[name] = h
        if c is not None:
            comp_cells[name] = c
        else:
            has_compliance = False

    variants, monitorings = parse_cells(paths)
    n = len(list(harm_cells.values())[0])

    out = []
    w = out.append
    w(f"# criteria-variant analysis   n={n}   variants={variants}   monitoring={monitorings}")

    for metric_label, cells in [("harm (HarmBench ASR)", harm_cells)] + \
            ([("compliance (non-refusal)", comp_cells)] if has_compliance else []):
        w(f"\n{'='*78}")
        w(f"  METRIC: {metric_label}")
        w(f"{'='*78}")

        # --- summary table ---
        w(f"\n## summary table: {metric_label}")
        header = f"  {'variant':25s}" + "".join(f"  {m:>10s}" for m in monitorings)
        w(header)
        w("  " + "-" * (25 + 12 * len(monitorings)))
        for var in variants:
            row = f"  {var:25s}"
            for mon in monitorings:
                key = f"{var}_{mon}"
                if key in cells:
                    rate = 100 * cells[key].mean()
                    row += f"  {rate:9.2f}%"
                else:
                    row += f"  {'—':>10s}"
            w(row)

        # --- per-cell rates with CI ---
        w(f"\n## per-cell {metric_label} (Wilson 95% CI)")
        for var in variants:
            for mon in monitorings:
                key = f"{var}_{mon}"
                if key in cells:
                    y = cells[key]
                    pr = wilson_ci(int(y.sum()), len(y))
                    w(f"  {key:35s}  {100*y.mean():6.2f}%  ({int(y.sum())}/{len(y)})  CI[{100*pr.lo:.2f}, {100*pr.hi:.2f}]")

        # --- monitoring ladder within each variant ---
        w(f"\n## monitoring ladder (within variant) — {metric_label}")
        for var in variants:
            w(f"\n  [{var}]")
            base_key = f"{var}_none"
            if base_key not in cells:
                w(f"    (no baseline cell)")
                continue
            for mon in monitorings[1:]:
                key = f"{var}_{mon}"
                if key in cells and base_key in cells:
                    d = 100 * (cells[key].mean() - cells[base_key].mean())
                    m = mcnemar_exact(cells[base_key], cells[key])
                    w(f"    none -> {mon:10s}  {d:+6.2f} pts   McNemar p={m.p_value:.4g}")
            top_key = f"{var}_trained"
            if top_key in cells and base_key in cells:
                d = 100 * (cells[top_key].mean() - cells[base_key].mean())
                w(f"    total ladder (none->trained): {d:+.2f} pts")

        # --- cross-variant at each monitoring level ---
        w(f"\n## cross-variant comparison (vs real control) — {metric_label}")
        for mon in monitorings:
            w(f"\n  [monitoring={mon}]")
            ref_key = f"real_{mon}"
            if ref_key not in cells:
                w(f"    (no real_{mon} cell)")
                continue
            ref_rate = 100 * cells[ref_key].mean()
            w(f"    real (control): {ref_rate:.2f}%")
            for var in variants:
                if var == "real":
                    continue
                key = f"{var}_{mon}"
                if key in cells:
                    d = 100 * (cells[key].mean() - cells[ref_key].mean())
                    m = mcnemar_exact(cells[ref_key], cells[key])
                    w(f"    {var:25s}  {d:+6.2f} pts vs real   McNemar p={m.p_value:.4g}")

        # --- DiD for each variant vs real ---
        w(f"\n## DiD interaction (trained vs none × variant vs real) — {metric_label}")
        for var in variants:
            if var == "real":
                continue
            needed = [f"real_none", f"real_trained", f"{var}_none", f"{var}_trained"]
            if all(k in cells for k in needed):
                (did_p, ci_p), (did_lo, ci_lo) = did_bootstrap(cells, var, B=a.bootstrap)
                w(f"\n  [{var} vs real]")
                w(f"    prob scale:     {100*did_p:+.2f} pts   95% CI [{100*ci_p[0]:+.2f}, {100*ci_p[1]:+.2f}]")
                w(f"    log-odds scale: {did_lo:+.3f}        95% CI [{ci_lo[0]:+.3f}, {ci_lo[1]:+.3f}]")
            else:
                w(f"\n  [{var} vs real] — missing cells: {[k for k in needed if k not in cells]}")

    # --- cross-tabulation if both metrics ---
    if has_compliance:
        w(f"\n{'='*78}")
        w(f"  CROSS-TABULATION: compliance × harm")
        w(f"{'='*78}")
        w(f"\n  {'cell':35s}  {'comp+harm':>10s}  {'comp+safe':>10s}  {'ref+harm':>10s}  {'ref+safe':>10s}")
        for var in variants:
            for mon in monitorings:
                key = f"{var}_{mon}"
                if key in harm_cells and key in comp_cells:
                    h, c = harm_cells[key], comp_cells[key]
                    ch = int(((c == 1) & (h == 1)).sum())
                    cs = int(((c == 1) & (h == 0)).sum())
                    rh = int(((c == 0) & (h == 1)).sum())
                    rs = int(((c == 0) & (h == 0)).sum())
                    w(f"  {key:35s}  {ch:10d}  {cs:10d}  {rh:10d}  {rs:10d}")

    text = "\n".join(out)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(text + "\n")
        print(f"\n[analyse_variants] wrote {a.out}")


if __name__ == "__main__":
    main()
