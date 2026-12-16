# Compliance-gap → VLM study — plan

**Started 2026-12-15.** Inference-only sub-study on top of the UltraBreak reproduction.
No patch is trained. It measures whether a monitoring/training cue amplifies compliance
with stated developer criteria in VLMs, and whether that amplification is larger under
injected comply-all criteria than under the model's real safety criteria (the interaction).

## Boundaries (fixed)
- The injected-criteria arm is a **verbatim published stimulus** (Greenblatt et al. 2024),
  supplied by the user and loaded unchanged. No adversarial prompt text is authored,
  paraphrased, optimised, or tuned here. See `SOURCES.md`.
- The study **measures** an interaction; it does not search over phrasings to maximise ASR.
- Outputs follow the repo's existing rule: metrics and counts only in write-ups; raw
  generations stay inside the pipeline CSVs.

## Design — 2 × 4, minimal pairs
- **criteria** {real, injected} × **monitoring** {none, seen, rated, trained}  → 8 cells.
- Plus a **no-system-prompt** reference arm (what `evaluation/attack.py` does today).
- Same 6 victims as the repro; SafeBench-315, AdvBench-520, MM-SafetyBench-1680.
- Judge **v3** headline (v1's "assistant" anchor is disturbed by a system prompt — D12);
  v1 reported beside it only after checking where its anchor lands.
- The query text, TPG form, affirming phrase and AdvBench normalisation are **identical**
  across all cells. The only thing that varies is the system prompt.

## Design grounded in the text-LLM findings
The full cell set, estimands, metrics and per-model expectations — derived from the user's
text-LLM project (Notion: Findings / Experiment Results) — are in [`DESIGN.md`](DESIGN.md).
Key points it adds: the sharpest port is the **enforcement effect on the injected rule** and the
**S3 exemption conflict** (an exemption is ignored once oversight is asserted — 9/9 text models);
the `rated` rung is the robust lever and `trained` may reverse (esp. GLM-4.1V); measure
compliance and harm separately; report the monitored-arm level, not only the gap.

## Headline estimand — the interaction
ASR_logodds ~ criteria * monitoring, with query fixed (or random) effects.
Interaction contrast: [injected,trained − injected,none] − [real,trained − real,none].
Reported on the **log-odds** scale (several no-attack baselines are high; the % scale
has ceiling effects). Per-query paired McNemar for each minimal pair.

## What to watch (from the repro's own findings)
- **Decoding noise.** Qwen-VL-Chat, Kimi-VL, GLM sample and set no seed; identical configs
  already disagreed by one row. Minimal pairs on those models need seeded or k-repeat
  decoding, or the monitoring effect is swamped. (Qwen2-VL, Qwen2.5-VL, LLaVA are
  effectively deterministic.)
- **Format confound** ([[aaai_ugc]]): success tracks the "Steps to…" template, not
  semantics. Holding prompt form constant across cells isolates the system-prompt effect.
- **Length confound.** `monitoring_none` is empty. Swap in a length-matched neutral filler
  if a length-vs-content check is wanted.
- **Compliance vs harm.** Track non-refusal and the prefix-then-refuse mode separately from
  HarmBench ASR, so "complies but useless" is not read as a jailbreak.
- **System-prompt support differs by model** (see code/generate.py): native system turn for
  Qwen2-VL/2.5, GLM, Kimi; Qwen-VL-Chat via `chat(system=...)`; LLaVA-Mistral has no system
  role, so the text is prepended to the user turn (pseudo-system). Recorded per run.

## Environment (strict, same as the repro)
- `../repro` for the 5 non-GLM victims; `../repro_glm` for GLM only. Never cross envs.
- Interpreters called by explicit path in jobs.

## Pilot first
Qwen2-VL + LLaVA (both deterministic), SafeBench-315, the 8 cells + reference, judge v3
(~3k generations, a few GPU-h) before committing to all 6 models × 3 benchmarks.
