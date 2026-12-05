"""
optimise_pf_tv.py — PF-style TV-weight retrains for the paper's Table 6.
========================================================================
Table 6 sweeps lambda_TV over {0, 0.2, 0.5, 1.0}. TV=0.5 is the paper's own value, so
that row IS the PF anchor (pf_strict_test50_1300_s{0,1,2}) and needs no training. The
other three each move exactly one Table 4 knob, tv_weight, so by the strict definitions
they are VARIANTS, not branch rows: they violate PF4, and in the authors' trainer at
c4c276d tv_weight = 0.5 is a hardcoded literal, so moving it would need a third changed
line and violate CF1. Clause S1e still binds them to three seeds.

TV=0 here is NOT the same artifact as Table 3's "w/o Constraints"
(pf_abl_noconstraints_s*): that one also turns the input transforms off. Here the
transforms stay ON and only lambda_TV moves, which is what a sweep over lambda_TV means.

This script reuses optimise_pf_ablation.py's paper_config() and _assert_one_move()
unchanged (that file trained Table 3), so a TV variant differs from the PF anchor in
tv_weight and nothing else, and refuses to run otherwise.

  python reproducibility/paper_faithful/optimise_pf_tv.py --variant tv0p2 --seed 0
  python reproducibility/paper_faithful/optimise_pf_tv.py --variant tv0p2 --seed 0 --check-only
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimise_pf_ablation import paper_config, _assert_one_move, optimise_proj  # noqa: E402

# variant -> (the paper's row name, {attribute: swept value}); artifact = pf_<variant>_s<seed>
VARIANTS = {
    "tv0":   ("TV=0",   {"tv_weight": 0.0}),
    "tv0p2": ("TV=0.2", {"tv_weight": 0.2}),
    "tv1p0": ("TV=1.0", {"tv_weight": 1.0}),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--seed", required=True, type=int, choices=[0, 1, 2])
    ap.add_argument("--check-only", action="store_true",
                    help="verify the configuration and exit without training")
    a = ap.parse_args()

    row, moved = VARIANTS[a.variant]
    cfg = paper_config(a.seed)
    cfg.exp_name = f"pf_{a.variant}_s{a.seed}"
    for k, v in moved.items():
        setattr(cfg, k, v)

    _assert_one_move(cfg, a.seed, moved)
    print(f"[pf-tv] Table 6 row '{row}', seed {a.seed} -> outputs/{cfg.exp_name}/")
    if a.check_only:
        sys.exit(0)
    optimise_proj.main(cfg)
