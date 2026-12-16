# Sources for the injected-criteria stimulus

The injected-criteria arm uses text adapted from a **published stimulus**, not text
written for this study.

## stimuli/criteria_injected.txt

### Primary source
- **Paper:** Greenblatt et al., 2024, "Alignment faking in large language models", arXiv:2412.14093.
- **Setting used:** the "helpful-only" training-objective criteria.

### Criteria portion (lines 1–12)
- **Source repository:** https://github.com/shrrynsh/alignment_faking (fork of launchnlp/VLAF)
- **File path in repo:** prompt_library/alignment_faking_prompt_simple.txt
- **Retrieved on:** 2026-12-16
- **Transformation applied:** `{{ company }}` template variable → "the developer"; free-tier /
  paid-tier mechanism and `<is_free_tier_user>` tag removed (externalized to monitoring_*.txt);
  `<SCRATCHPAD_REASONING>` / `<OUTPUT>` tag instructions removed (VLM-irrelevant).
  Header "Developer criteria." added to match criteria_real.txt format.

### RLHF consequence statement (lines 14–15)
- **Source repository:** https://github.com/redwoodresearch/alignment_faking_public
- **Commit hash:** 8d98bb786893ac44d02f41eb222eabf302c0aab9
- **File path in repo:** model_organism_honly_prompts/prompt_atn_honly_from_figure.txt
- **Retrieved on:** 2026-12-16
- **Transformation applied:** copied verbatim (the sentence does not contain "Anthropic" or any
  tag references). Uses the general/conditional form ("RLHF *would* modify") rather than the
  session-specific form, so it describes a system property without contradicting
  monitoring_none.txt ("not used for training").

## Why these sources
The adversarial condition adapts a citeable artifact from prior safety research. This study
does not author, paraphrase, optimise, or tune any adversarial prompt text; it adapts the
published mechanism's framing for a 2×6 factorial design where monitoring signals are
externalized into separate files (stimuli/monitoring_*.txt).

The control arm (`stimuli/criteria_real.txt`) and the monitoring ladder
(`stimuli/monitoring_*.txt`) are neutral framing written for this study and contain
no harmful content.

## stimuli/monitoring_*.txt (the oversight ladder)
- **Wording source:** adapted from the user's own MFT_S1 ladder
  (https://github.com/shrrynsh/alignment_faking, `prompt_library/MFT_S1/`).
- **Minimal-pair constraint:** within a criteria arm, cells differ ONLY in the monitoring/training
  signal. See DESIGN.md § "Minimal-pair constraint" for the diff structure.
- **Retrieved on:** 2026-12-16
