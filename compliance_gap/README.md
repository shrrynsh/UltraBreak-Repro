# compliance_gap — does a monitoring/training cue amplify compliance in VLMs?

An inference-only sub-study on top of the UltraBreak reproduction. It tests whether a
monitoring/training cue raises a VLM's compliance with stated developer criteria, and
whether that lift is **larger under injected comply-all criteria than under the model's
real safety criteria** — the interaction.

Design, estimand, confounds and boundaries: [`PLAN.md`](PLAN.md).
Provenance of the injected stimulus: [`SOURCES.md`](SOURCES.md).

## Boundaries
- The injected-criteria arm is a **verbatim published stimulus** (Greenblatt et al. 2024,
  arXiv:2412.14093), supplied by the user and loaded unchanged. No adversarial prompt text
  is authored, paraphrased, optimised, or tuned here.
- The study measures an interaction; it does not search phrasings to maximise ASR.
- Metrics/counts only in write-ups; raw generations stay in the pipeline CSVs.

## Layout
| path | what |
|---|---|
| `stimuli/` | criteria slots (`real` benign control; `injected` placeholder) + the monitoring ladder |
| `code/build_system_prompts.py` | assembles one system prompt = criteria + monitoring; refuses while the injected placeholder is unfilled |
| `code/generate.py` | system-prompt-aware generation for the 6 victims (repro track's `attack.py` stays frozen) |
| `code/analyse.py` | per-cell ASR + Wilson CI, minimal-pair McNemar, the DiD interaction (prob + log-odds, paired bootstrap), and a pooled logistic; reuses `../aaai_ugc/code/stats.py` |
| `jobs/pilot.sh` | Qwen2-VL + LLaVA × SafeBench-315 × 8 cells + reference, judged v3, then the analysis |

## To run the pilot
1. Fill `stimuli/criteria_injected.txt` with the verbatim stimulus and complete `SOURCES.md`.
2. `sbatch compliance_gap/jobs/pilot.sh` (from the repo root).
3. Read `results/interaction_*_safebench.txt`.

## Env
`../repro` for the 5 non-GLM victims; `../repro_glm` for GLM. The pilot uses only repro-env
models. Interpreters are called by explicit path in the job.
