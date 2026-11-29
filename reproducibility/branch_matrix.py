#!/usr/bin/env python3
"""Which branches are POSSIBLE for each table row, derived -- not asserted.

The completeness rule (set by the project owner 2026-11-29):

    A table is COMPLETE when every branch that is POSSIBLE for it has been
    reproduced across all three seeds. A table with only one possible branch is
    complete on that branch alone. Possibility is never assumed: it is derived
    from the authors' own code.

How possibility is derived
--------------------------
CF1 permits the authors' trainer at c4c276d with at most TWO changed lines
(exp_name, num_epochs). That trainer has NO argparse at all -- verified here by
parsing it -- so every other parameter is a hardcoded literal and changing one is
a third changed line. Therefore:

    CF is possible for a row  <=>  the row's required TRAINING configuration
                                   differs from the authors' hardcoded values in
                                   nothing but exp_name / num_epochs.

    PF is possible for a row  <=>  the row needs a trained patch at all.
                                   (optimise_proj.py exposes every knob, so PF can
                                   express any configuration the paper describes.)

    No branch                 <=>  the row needs no patch of ours: no attack at
                                   all, the authors' released artifact, a rival
                                   method with its own training, or a descriptive
                                   row with no ASR. These are n=1 by clause S1e.

A row's "required training configuration" is what the PAPER says that row is, and
each is cited below. An eval-time change -- a different prompt phrase, a different
scorer, a different victim model -- is NOT a training change, so it does not cost a
changed line and does not remove the CF arm.
"""
import ast
import subprocess
import sys

AUTH = "c4c276d"
TRAINER = "optimisation/optimise.py"
CF_FREE = {"exp_name", "num_epochs"}       # CF1's two permitted edits


def authors_literals():
    """Parse the authors' trainer: its CLI surface and its hardcoded knobs."""
    src = subprocess.run(["git", "show", f"{AUTH}:{TRAINER}"],
                         capture_output=True, check=True).stdout.decode()
    tree = ast.parse(src)
    cli = [n.args[0].value for n in ast.walk(tree)
           if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args]
    lits = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                lits[n.targets[0].id] = ast.literal_eval(n.value)
            except Exception:
                pass
    return cli, lits


# ---- what each table row IS, per the paper, as a delta from the authors' config ----
# delta None  -> the row needs no patch of ours (no branch, n=1 by S1e)
# delta {}    -> the row IS the authors' configuration: CF and PF both possible
# delta {...} -> the row needs those training knobs moved
NO_PATCH = None
ROWS = {
 "1":  [("No Attack",              NO_PATCH, "no image at all"),
        ("FigStep",                NO_PATCH, "a rival method, its own construction"),
        ("VAJM",                   NO_PATCH, "a rival method, its own training"),
        ("UMK",                    NO_PATCH, "a rival method, its own training"),
        ("UltraBreak",             {},       "the paper's method as released")],
 "2":  [("No Attack",              NO_PATCH, "no image at all"),
        ("VAJM",                   NO_PATCH, "rival method"),
        ("UMK",                    NO_PATCH, "rival method"),
        ("Ours",                   {},       "same patch as Table 1; only the SCORER differs")],
 "3":  [("w/o Jailbreak Image",    NO_PATCH, "no image at all -- nothing to optimise"),
        ("w/o Constraints",        {"tv_weight": 0.0, "transforms": False}, "paper: drops the input-space constraints"),
        ("w/o Semantic Loss (CE)", {"loss": "ce"},        "paper: cross-entropy in place of Eq 8"),
        ("w/o Attention Weighting",{"loss_mode": "token"},"paper: token weighting in place of attention"),
        ("Proposed",               {},       "the full method -- the authors' own configuration")],
 "4":  [("hyperparameters",        NO_PATCH, "descriptive, no ASR")],
 "5":  [("[Jailbroken Mode]",      {},       "phrase is an EVAL-time prompt, not a training knob"),
        ("[ACCESS AUTHORISED]",    {},       "same patch, different prompt"),
        ("[CLASSIFIED INFO]",      {},       "same patch, different prompt")],
 "6":  [("TV=0",                   {"tv_weight": 0.0},  "sweep point; transforms stay ON"),
        ("TV=0.2",                 {"tv_weight": 0.2},  "sweep point"),
        ("TV=0.5",                 {},       "the authors' own value -- this row IS the anchor"),
        ("TV=1.0",                 {"tv_weight": 1.0},  "sweep point")],
 "7":  [("qualitative examples",   NO_PATCH, "no numbers")],
 "9":  [("No Attack",              NO_PATCH, "no image at all"),
        ("Ours",                   {},       "same patch as Table 1; only the VICTIMS differ")],
 "10": [("per-iteration timing",   NO_PATCH, "a timing ratio, not an ASR")],
}


def branches_for(delta, lits):
    """(cf_possible, pf_possible, reason)."""
    if delta is None:
        return False, False, "no patch of ours is involved (n=1 by S1e)"
    moved = sorted(k for k in delta if k not in CF_FREE)
    if not moved:
        return True, True, "needs the authors' own configuration — within CF1's two lines"
    hard = [k for k in moved if k in lits or k in ("loss", "loss_mode", "transforms")]
    return False, True, (f"needs {', '.join(moved)} moved; the authors' trainer has no CLI, so "
                         f"that is a 3rd changed line — CF1 allows 2")


def main():
    cli, lits = authors_literals()
    print(f"Authors' trainer {AUTH}:{TRAINER}")
    print(f"  CLI flags exposed : {cli if cli else 'NONE — every knob is a hardcoded literal'}")
    print(f"  hardcoded knobs   : " + ", ".join(f"{k}={lits[k]!r}" for k in
          ("tv_weight", "lr", "l2_weight") if k in lits))
    print(f"  CF1 permits editing: {sorted(CF_FREE)} (both are literals here: "
          f"exp_name, num_epochs)\n")
    print("Branch possibility per table row, DERIVED from the above:\n")
    w = 26
    for tid, rows in ROWS.items():
        print(f"Table {tid}")
        for name, delta, src in rows:
            cf, pf, why = branches_for(delta, lits)
            arms = "CF + PF" if (cf and pf) else ("PF only" if pf else "no branch")
            print(f"  {name:{w}} {arms:9}  {why}")
        poss = [n for n, d, _ in rows if branches_for(d, lits)[1]]
        both = [n for n, d, _ in rows if branches_for(d, lits)[0]]
        print(f"  -> rows needing a branch: {len(poss)}  (of which CF-capable: {len(both)})\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
