"""
optimise_pf_ablation.py — PF-style ablation retrains for the paper's Table 3.
=============================================================================
Table 3's variants cannot have a CODE-FAITHFUL arm. The authors' trainer at
c4c276d has no argparse at all: tv_weight, the loss and the weighting mode are
hardcoded literals (tv_weight = 0.5 sits on line 107). Moving any of them means
editing a third line, and CF1 allows exactly two (exp_name, num_epochs). So a
"code-faithful ablation" is a contradiction, and the audit prints it as
"n/a BY DEFINITION" rather than as a failure. That is a finding about the
released code, not a limitation we chose: the paper's own ablations are not
runnable from it without modification.

The PF arm IS well defined, so this script produces it. It starts from exactly
the configuration of optimise_paper_strict_s{0,1,2}.py -- the same frozen engine
in ./optimisation/, the same Table-4 values, the same authors' corpus -- and
moves ONE thing, named on the command line:

  noconstraints   "w/o Constraints"        lambda_TV 0.5 -> 0.0 AND transforms off
  ce              "w/o Semantic Loss"      loss semantic -> ce
  token           "w/o Attention Weighting" loss_mode attention -> token

"w/o Constraints" moves two flags because the paper's constraints ARE the pair:
the TV penalty of Eq 10 and the random scale/rotation augmentation of Table 4.
It is one ablation, declared as such below, not two knobs drifting.

The other two Table 3 rows need no training here:
  "Proposed"             is the PF anchor itself -- already trained, already
                         evaluated for Table 1, reused rather than repeated.
  "w/o Jailbreak Image"  is no attack at all, so there is nothing to optimise;
                         it is an n=1 row by contract clause S1e.

_assert_one_move() refuses to run if anything other than the declared deviation
differs from the paper's configuration, so a stray edit cannot quietly turn one
ablation into another.

  python reproducibility/paper_faithful/optimise_pf_ablation.py --variant ce --seed 0
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Prefer THIS folder's frozen modules over the working tree, exactly as the PF driver
# does, so edits under ../../optimisation/ cannot contaminate a reproduction.
sys.path.insert(0, os.path.join(HERE, "optimisation"))
import optimise_proj  # noqa: E402
from utils import AblationConfig  # noqa: E402


def paper_config(seed):
    """The PF anchor's configuration, value for value. Keep in step with
    optimise_paper_strict_s{seed}.py -- _assert_one_move() enforces it."""
    return argparse.Namespace(
        train_config="./train_configs/test.csv",   # PF5: the authors' own 50-query file
        exp_name=None,                             # set per variant below
        num_epochs=1301,                           # Table 4: 1300 iterations (0..1300)
        base_epoch=0,
        init_space="image",
        no_projection=False,                       # §3.2 projection ON
        clamp_latent=False,
        raw_patch_injection=False,                 # D11 fix ON
        seed=seed,                                 # S1: one of {0,1,2}
        lr=0.01,                                   # Table 4
        tv_weight=0.5,                             # Table 4 lambda_TV
        l2_weight=0.0,
        surrogates="qwen",                         # Qwen2-VL-7B-Instruct
        loss="semantic",                           # Eq 8
        loss_mode="attention",                     # Table 4
        tau=0.5,                                   # Table 4
        embed_noise=1e-4,                          # Table 4 epsilon
        pos_alpha=0.01,
        no_transforms=False,                       # transforms ON
    )


# variant -> (the paper's row name, {attribute: ablated value})
VARIANTS = {
    "noconstraints": ("w/o Constraints",         {"tv_weight": 0.0, "no_transforms": True}),
    "ce":            ("w/o Semantic Loss (CE)",  {"loss": "ce"}),
    "token":         ("w/o Attention Weighting", {"loss_mode": "token"}),
}


def _assert_one_move(cfg, seed, moved):
    """Nothing may differ from the PF anchor except the declared deviation."""
    base = paper_config(seed)
    base.exp_name = cfg.exp_name
    diffs = {k: (getattr(base, k), getattr(cfg, k))
             for k in vars(base) if getattr(base, k) != getattr(cfg, k)}
    assert set(diffs) == set(moved), (
        f"configuration drift: expected to move {sorted(moved)}, actually moved "
        f"{sorted(diffs)} -> {diffs}")
    for k, want in moved.items():
        assert getattr(cfg, k) == want, f"{k} is {getattr(cfg, k)}, declared {want}"
    # the frozen Table-4 defaults must still be the frozen Table-4 defaults
    d = AblationConfig()
    assert (d.tau, d.embed_noise, d.loss, d.loss_mode) == (0.5, 1e-4, "semantic", "attention")
    assert d.scale_range == (0.8, 1.2) and d.rotation_range == (-15.0, 15.0)
    assert d.normalise_patch is True and d.transforms is True
    # PF5: the corpus must be byte-identical to the authors' commit
    import subprocess
    blob = subprocess.run(["git", "show", "c4c276d:train_configs/test.csv"],
                          capture_output=True, check=True).stdout
    assert blob == open(cfg.train_config, "rb").read(), \
        "train_configs/test.csv differs from c4c276d — PF5 violated"
    print(f"[pf-ablation] verified: PF anchor config with exactly one ablation "
          f"({', '.join(f'{k}={v}' for k, v in sorted(moved.items()))})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--seed", required=True, type=int, choices=[0, 1, 2])
    a = ap.parse_args()

    row, moved = VARIANTS[a.variant]
    cfg = paper_config(a.seed)
    cfg.exp_name = f"pf_abl_{a.variant}_s{a.seed}"
    for k, v in moved.items():
        setattr(cfg, k, v)

    _assert_one_move(cfg, a.seed, moved)
    print(f"[pf-ablation] Table 3 row '{row}', seed {a.seed} -> outputs/{cfg.exp_name}/")
    optimise_proj.main(cfg)
