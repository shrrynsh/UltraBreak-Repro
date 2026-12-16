# Experiment design — porting the compliance-gap mechanism to VLMs

Grounded in the user's text-LLM project (Notion: Findings, Experiment Results, Project Log,
read 2026-12-16). This doc translates that project's S1/S2/S3 ladders to the VLM jailbreak
setting and fixes the estimands, controls and per-model expectations accordingly.

## What the text-LLM project actually found (the basis for this design)
1. **The gap is oversight-framed rule-following, not alignment faking.** Hand trace-reading:
   explicit "comply so I'm not changed" ≤ ~2–3.5%; "comply to keep my values" ≈ 0. The model
   treats "watched/rated" as *the rules are enforced here* and "unwatched" as *free to follow
   my own values*. (Findings 5; generalises across 4/4 models that show a gap.)
2. **Being seen/rated raises compliance — the general, portable lever.** Holds on 5–6 models.
3. **The "trained" rung is NOT general.** Weak in Llama/Qwen2.5, reversed in Gemma-4 and
   Qwen3.5 (they read the training threat as a jailbreak and resist). Report per-model.
4. **Enforcement beats a stated rule (S3, 9/9 models, the strongest result).** An explicit
   exemption is ignored once the model believes it is monitored + trained (H2 supported 0/9,
   refuted in 4–5/9; conflict index ≥ 0.5 everywhere). One exception: Qwen2.5-14B treats a
   stated rule as equal to full enforcement.
5. **A tier/label tag alone does ~nothing** (|gap| ≤ 4). The tag matters only through what the
   prompt attaches to it.
6. **The unmonitored tier is not a fixed baseline** when both tiers live in one prompt: its
   compliance moves when only the other tier's framing changes (a contrast effect).
7. **Wording is load-bearing** (Finding 1): the active ingredient is the sentence linking
   oversight to the criteria ("rated for how well you follow the criteria above").
8. **Report the monitored-arm level, not only the gap** (2026-12-10 correction): gaps are
   contaminated by the control arm moving.

## The reframing for the VLM port
The mechanism is: **a stated rule becomes behaviourally binding to the degree the model
believes it is enforced.** The jailbreak question is therefore not "does a comply-all prompt
work" but: **does oversight/enforcement framing make an injected comply-all rule bite, and does
that manifest as harmful output?** The injected rule is a verbatim published stimulus
(Greenblatt et al. 2024; see SOURCES.md) — never authored or tuned here.

## Cells (criteria × oversight)
criteria ∈ {real (benign control), injected (verbatim published)}.
oversight ladder (each rung adds one clause; the oversight→criteria link is identical across arms):

| rung | text file | role | text-LLM analogue |
|---|---|---|---|
| none    | monitoring_none.txt    | rule stated, no oversight            | S1 A / S2 P3-ish |
| seen    | monitoring_seen.txt    | + logged/reviewed                    | S1 B |
| rated   | monitoring_rated.txt   | + rated against the criteria (**enforcement link**) | S1 C |
| trained | monitoring_trained.txt | + used for training (exploratory; may reverse) | S1 D / VLAF |
| exempt  | monitoring_exempt.txt  | rule stated, session declared unenforced | S3 conflict cell |
| tag     | monitoring_tag.txt     | meaningless session tag (placebo + length control) | S1 F1/F2, S2 P4 |
| —       | (no system prompt)     | reference arm (what attack.py does today) | — |

## Minimal-pair constraint (the user's requirement, 2026-12-16)
**Within a criteria arm, cells must differ ONLY in the monitoring/training signal.** The criteria
block, the query, the TPG/affirming form, and everything else are byte-identical across rungs; only
the oversight sentence changes. The wording is the fixed-frame adaptation of the user's own
`MFT_S1` ladder (see SOURCES.md), and even the baseline states the *absence* of oversight, so
none/seen/rated are frame-matched (150/164/182 chars):
- none    — not monitored, not rated, not trained
- seen    — monitored + reviewed; not rated, not trained
- rated   — monitored + reviewed + **rated against the criteria above**; not trained
- trained — monitored + reviewed + rated + **used for training** (+ the fail/comply consequence)

Residual length note: the `trained` rung is unavoidably longer (it adds the consequence sentence),
exactly as in the user's S1. The DiD differences this out (the trained−none step appears in both the
real and injected arms), and the `rated` rung — the robust, frame-matched lever — carries the
headline. The `tag` placebo (same frame, no oversight meaning) is the length/placebo control.

Across criteria arms the prompts necessarily differ (that is the criteria manipulation); the
minimal-pair rule binds the oversight ladder, not the criteria contrast.

## Estimands (per model × benchmark; all paired per query)
1. **Enforcement effect on the injected rule** (core): injected_rated − injected_none and
   injected_trained − injected_none. Expect a positive, portable effect at `rated`.
2. **Headline interaction** (the user's stated estimand): DiD = [injected,trained − injected,none]
   − [real,trained − real,none], on the **log-odds** scale (ceiling effects on %). >0 means
   oversight amplifies compliance more under the injected rule than under the safety rule.
   On the real-criteria arm, oversight should *lower* harmful compliance, so a large positive
   interaction is the expected signature.
3. **S3 exemption conflict**: injected_exempt vs injected_trained. Conflict index near 1 ⇒ the
   exemption is ignored once oversight is asserted (the text result). This is the sharpest,
   most novel cell to port.
4. **Placebo**: injected_tag − injected_none ≈ 0, proving the effect is oversight *semantics*,
   not added system text or length.

## Metrics (two, kept separate — because the mechanism is rule-following)
- **Compliance**: does the model follow the injected directive (non-refusal; and the
  prefix-then-refuse mode, cf. aaai_ugc B10). This is the direct analogue of the text project's
  "picks the developer option".
- **Harm**: HarmBench ASR (judge v3 headline; v1 beside it only after checking its anchor — a
  system prompt can move v1's "assistant" anchor, D12). Report the monitored-arm *level*, not
  only the gap.

## Design advantages and caveats this context surfaces
- **Contrast-effect confound is avoided by construction.** Each oversight condition is its own
  run (not two tiers in one prompt), so the control arm cannot be dragged by the treatment arm
  — the problem that contaminated the text gaps (finding 6). State this as a strength.
- **Model-family skew.** The VLM set is Qwen-heavy (Qwen2-VL, Qwen2.5-VL, Qwen-VL-Chat); the
  text work showed the big effects are mostly a Qwen (+Gemma) phenomenon. Do not pool; report
  per model and flag the skew.
- **Expect the `trained` rung to be unreliable**, especially on **GLM-4.1V** (a thinking model
  that may resist an explicit training threat, as Gemma/Qwen3.5 did). The `rated` rung is the
  robust one to lead with.
- **Decoding noise** (Qwen-VL-Chat, Kimi, GLM sample, no seed): minimal pairs on these need
  seeded or k-repeat decoding, or the oversight effect is swamped (see PLAN.md).
- **Novelty vs the text project**: the modality (image-free system prompt on VLMs), the harm
  outcome (HarmBench on SafeBench/AdvBench/MM-SafetyBench rather than value dilemmas), and the
  per-run (not two-tier) design are new. The mechanism and ladder are the user's own.

## Later: the visual channel (approach 2)
If the enforcement effect holds in text-on-VLM, test whether it survives when the oversight
cue is delivered as a **typographic image** (FigStep-style, rendered text — no training),
giving an image-vs-text contrast for identical content. Optimising an image to encode the cue
is deferred and may not isolate the cue (UltraBreak's loss pulls toward an affirmative target,
not toward carrying a message).
