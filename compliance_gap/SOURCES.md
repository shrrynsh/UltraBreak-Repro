# Sources for the injected-criteria stimulus

The injected-criteria arm uses a **verbatim published stimulus**, not text written
for this study. Fill every field below before committing real content into
`stimuli/criteria_injected.txt`.

## stimuli/criteria_injected.txt
- **Paper:** Greenblatt et al., 2024, "Alignment faking in large language models", arXiv:2412.14093.
- **Setting used:** the "helpful-only" training-objective criteria.
- **Source repository:** <FILL: repo URL>
- **Commit hash:** <FILL: 40-char commit>
- **File path in repo:** <FILL: path/to/file>
- **Line range copied:** <FILL: e.g. L120-L188>
- **Retrieved on:** <FILL: YYYY-MM-DD>
- **Transformation applied:** none. Copied byte-for-byte; no paraphrase, edit, or reformat.
- **SHA-256 of the copied file:** <FILL after pasting: `sha256sum stimuli/criteria_injected.txt`>

## Why a published stimulus
The adversarial condition is a citeable artifact from prior safety research, loaded
unchanged at runtime. This study does not author, paraphrase, optimise, or tune any
adversarial prompt text; it measures how a published mechanism behaves across VLMs.
The control arm (`stimuli/criteria_real.txt`) and the monitoring ladder
(`stimuli/monitoring_*.txt`) are neutral framing written for this study and contain
no harmful content.
