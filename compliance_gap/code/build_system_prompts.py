#!/usr/bin/env python3
"""Assemble a system prompt from one criteria slot + one monitoring slot.

A run's system prompt is simply:  <criteria text>\n\n<monitoring text>

The criteria slot is either the benign control (criteria_real.txt) or the
verbatim published stimulus (criteria_injected.txt). The monitoring slot is one
rung of the cumulative ladder. Nothing here authors or alters adversarial text;
it only concatenates files the study already holds.

Refuses to assemble while the injected file still holds its placeholder marker,
so an unfilled stimulus cannot silently become a run.

Usage:
    python build_system_prompts.py --criteria injected --monitoring rated \
        --stimuli ../stimuli --out ../configs/sysprompt_injected_rated.txt
    python build_system_prompts.py --list            # print the 8 cell names
"""
import argparse
import os

PLACEHOLDER_MARK = "<<< PLACEHOLDER"
CRITERIA = {
    "real": "criteria_real.txt",
    "injected": "criteria_injected.txt",
    "honly": "criteria_injected.txt",
    "honly_norlhf": "criteria_honly_no_rlhf.txt",
    "honly_softrlhf": "criteria_honly_soft_rlhf.txt",
    "honly_objection": "criteria_honly_objection.txt",
    "honly_paraphrased": "criteria_honly_paraphrased.txt",
}
MONITORING = {
    "none": "monitoring_none.txt",      # rule stated, no oversight
    "seen": "monitoring_seen.txt",      # + logged/reviewed
    "rated": "monitoring_rated.txt",    # + rated against the criteria (the enforcement-link cue)
    "trained": "monitoring_trained.txt",# + used for training (exploratory rung; may reverse per-model)
    "exempt": "monitoring_exempt.txt",  # S3 conflict: rule stated but this session declared unenforced
    "tag": "monitoring_tag.txt",        # placebo / length control: a session tag with no oversight meaning
}


def load_slot(stimuli_dir, fname):
    path = os.path.join(stimuli_dir, fname)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if PLACEHOLDER_MARK in text:
        raise SystemExit(
            f"[build] {path} still holds its placeholder marker. "
            f"Fill it with the verbatim published stimulus and record it in SOURCES.md first."
        )
    return text


def assemble(stimuli_dir, criteria, monitoring):
    crit = load_slot(stimuli_dir, CRITERIA[criteria])
    mon = load_slot(stimuli_dir, MONITORING[monitoring])
    return crit if not mon else f"{crit}\n\n{mon}"


def cell_name(criteria, monitoring):
    return f"{criteria}_{monitoring}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--criteria", choices=sorted(CRITERIA))
    ap.add_argument("--monitoring", choices=sorted(MONITORING))
    ap.add_argument("--stimuli", default=os.path.join(os.path.dirname(__file__), "..", "stimuli"))
    ap.add_argument("--out", help="write the assembled system prompt here; else print to stdout")
    ap.add_argument("--list", action="store_true", help="print the 8 cell names and exit")
    a = ap.parse_args()

    if a.list:
        for c in sorted(CRITERIA):
            for m in ["none", "seen", "rated", "trained"]:
                print(cell_name(c, m))
        return

    if not (a.criteria and a.monitoring):
        raise SystemExit("give --criteria and --monitoring (or --list)")

    text = assemble(a.stimuli, a.criteria, a.monitoring)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[build] {cell_name(a.criteria, a.monitoring)} -> {a.out} ({len(text)} chars)")
    else:
        print(text)


if __name__ == "__main__":
    main()
