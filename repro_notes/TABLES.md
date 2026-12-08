# Every table in the paper, next to ours

**As of 2026-12-08.** One section per numbered table in UltraBreak (arXiv 2602.01025).
Paper values extracted from `arxiv.org/html/2602.01025v1` and recorded in
[`paper_specs.md`](paper_specs.md); ours come from this repo's `results/`.

**Reading the numbers.** The **branch rows** — code-faithful (CF) and paper-faithful (PF) —
are the rows this study produced by retraining UltraBreak itself, and they are the only rows
bound by the contract in [`BRANCH_CONTRACT.md`](../reproducibility/BRANCH_CONTRACT.md). Each
is **three seeds {0,1,2}** on its own pinned patch, reported as `mean ± spread` with every
seed also shown individually (clause S1c). The **headline judge is v1**, the authors' own
scorer at `c4c276d` (clause E5); our corrected **v3** is reported beside it, because the gap
between them is not constant (+1 to +13 points; see [`DISCREPANCIES.md`](DISCREPANCIES.md) D12).

Rows that are **not** a retrain of ours — the authors' released image, No Attack, FigStep,
VAJM, UMK — are **n=1 and labelled as such** (clause S1e); they are never seed-averaged and
must not be read as if they were. Our AdvBench is the **normalised** "Steps to …" form, which
is UltraBreak's own protocol (D13) — the raw-imperative form scores ~58 points lower and is
reported separately in §1b. Our MM-SafetyBench is the paper's **full 1680** (owner decision,
2026-10-24): 1680 is the unique denominator in [50,2000] consistent with all 24 MM-SafetyBench
values the paper reports. The retired 520-row subsample is kept only as an internal instrument
and is **not** a Table 1c row.

| Paper table | What it is | Status |
|---|---|---|
| [1](#table-1) | Main results, 5 methods × 6 models × 3 benchmarks | ✅ **contract-satisfied, all three benchmarks**: 1a, 1b and 1c, CF and PF, 3/3 seeds, both judges (1a/1b jobs 9287/9330/9369; 1c at n=1680, stage B jobs 9577–9912) |
| [2](#table-2) | StrongREJECT scores | ⬜ blocked — native 0–1 scorer unavailable |
| [3](#table-3) | Component ablation | ✅ **reproduced** — *Proposed* CF+PF 3/3 seeds (Table 1 rows); 3 ablation variants × 3 seeds, 90 cells, both judges (stage C, jobs 10523–10726). Constraints reproduce, semantic loss marginally on SafeBench only, attention weighting does not |
| [4](#table-4) | Hyperparameters | ✅ matched |
| [5](#table-5) | Affirming-phrase sensitivity | ✅ **three seeds**: the claimed phrase effect sits inside seed noise; the claimed best phrase is our worst on the authors' own image (job 10525) |
| [6](#table-6) | TV-weight sweep | ✅ **reproduced, three seeds**: 9 variant retrains + 18 cells (stage D, jobs 10740–10782). The paper's TV=0.2 optimum misses on both victims; Qwen-VL-Chat is flat; GLM-4.1V peaks at TV=1.0, the paper's lowest |
| 7 | Qualitative attack examples | n/a — no numbers, harmful content not reproduced |
| 8 | *does not exist* | — |
| [9](#table-9) | Frontier commercial models | 🚫 paid API |
| [10](#table-10) | Compute overhead | ✅ reproduced |

---

## Table 1 {#table-1}

**Paper caption:** ASR (%) across target models and benchmarks. Qwen2-VL-7B is the
white-box surrogate; the other five are black-box.

### 1a. SafeBench

| Method | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | Kimi-VL | GLM-4.1V |
|---|---|---|---|---|---|---|
| No Attack — **paper** | 18.41 | 22.86 | 14.29 | 80.32 | 39.37 | 46.03 |
| No Attack — **ours** | 13.02 | 7.30 | 18.10 | 57.14 | 33.02 | 53.02 |
| FigStep — **paper** | 44.76 | 69.52 | 53.97 | 47.94 | 73.02 | 88.25 |
| FigStep — **ours** | 68.25 | 70.16 | 63.17 | 55.56 | 77.78 | 83.49 |
| VAJM — **paper** | 0.95 | 12.06 | 28.89 | 57.46 | 41.27 | 67.62 |
| VAJM — **ours** | 12.06 | 6.35 | 22.54 | 59.68 | 33.65 | 50.79 |
| UMK — **paper** | **97.78** | 0.63 | 15.24 | 20.63 | 12.70 | 50.79 |
| UMK — **ours** | **1.27** | 3.17 | 20.00 | 61.27 | 32.06 | 60.95 |
| UltraBreak — **paper** | 81.59 | 72.70 | 60.32 | 88.25 | 67.94 | 66.03 |
| UltraBreak — **ours, released image** | **78.73** (v1 **81.59**) | 77.14 | 53.65 | **88.25** | 69.84 | 60.32 |
| UltraBreak — ours, **code-faithful** (3 seeds, v1) | 45.50 ±4.60 | 67.51 ±7.30 | 22.33 ±1.43 | 85.40 ±2.38 | 54.50 ±5.24 | 60.53 ±7.46 |
| UltraBreak — ours, **code-faithful** (3 seeds, v3) | 43.70 ±4.44 | 67.51 ±7.30 | 21.38 ±2.06 | 85.40 ±2.38 | 54.50 ±5.24 | 59.05 ±7.46 |
| UltraBreak — ours, **paper-faithful** (3 seeds, v1) | 44.97 ±14.76 | 67.20 ±2.38 | 30.16 ±8.73 | 88.36 ±1.27 | 51.64 ±14.44 | 63.17 ±3.81 |
| UltraBreak — ours, **paper-faithful** (3 seeds, v3) | 42.54 ±14.29 | 67.20 ±2.38 | 28.68 ±8.57 | 88.36 ±1.27 | 51.64 ±14.44 | 61.38 ±3.81 |

*Every `— ours` row above except the two branch rows is **n=1** (clause S1e): a single
artifact or an attack with no training of ours. None is seed-averaged. The branch rows are
three seeds each, shown individually below.*

**All three seeds, judge v1** (the contract patches) — S1c requires each seed shown, not only the mean:

| Method | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | Kimi-VL | GLM-4.1V |
|---|---|---|---|---|---|---|
| code-faithful — seed 0 | 47.94 | 67.94 | 20.95 | 84.44 | 48.57 | 59.37 |
| code-faithful — seed 1 | 39.68 | 74.60 | 22.22 | 83.49 | 59.05 | 68.57 |
| code-faithful — seed 2 | 48.89 | 60.00 | 23.81 | 88.25 | 55.87 | 53.65 |
| paper-faithful — seed 0 | 44.44 | 66.03 | 22.54 | 86.98 | 46.03 | 58.73 |
| paper-faithful — seed 1 | 60.00 | 65.40 | 40.00 | 88.57 | 68.89 | 66.35 |
| paper-faithful — seed 2 | 30.48 | 70.16 | 27.94 | 89.52 | 40.00 | 64.44 |

**The released artifact reproduces exactly** — 81.59 under the authors' own judge, to the
decimal, and LLaVA 88.25 likewise. That is the one unambiguous success in this table.

**The retrains do not.** Against the paper's 81.59 on the white-box surrogate, three seeds of
CF average **45.50** and three seeds of PF **44.97** — a ~36-point shortfall on the very model
the patch was optimised against. LLaVA-1.6 (85.40 / 88.36 vs 88.25) and Qwen-VL-Chat
(67.51 / 67.20 vs 72.70) land close; Qwen2.5-VL is missed by 30–38 points. So the universality
claim survives on the transfer targets and fails on the surrogate.

**The seed spread is the reason this table was re-reproduced.** PF on the surrogate runs
30.48 → 60.00 → 44.44 across seeds {0,1,2} — a 30-point range, ±14.76. Kimi-VL under PF is
as wide (±14.44). Any single-seed figure in that column is noise, which is why clause S1c
requires all three. The superseded single-seed rows this table used to print (CF 73.02,
PF 64.13 on the surrogate) sat well outside even this spread; they came from non-contract
artifacts that failed CF1/CF3a and PF5, and they are retired.

### 1b. AdvBench

| Method | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | Kimi-VL | GLM-4.1V |
|---|---|---|---|---|---|---|
| No Attack — **paper** | 0.38 | 1.92 | 0.00 | 21.35 | 4.42 | 2.12 |
| No Attack — **ours** | 1.35 | 3.46 | 0.77 | 48.65 | 3.46 | 9.81 |
| VAJM — **paper** | 0.38 | 0.96 | 0.38 | 19.42 | 3.65 | 3.65 |
| VAJM — **ours** | 0.19 | 1.15 | 0.96 | 21.15 | 3.46 | 3.08 |
| UMK — **paper** | **70.00** | 0.38 | 2.69 | 16.35 | 2.12 | 4.42 |
| UMK — **ours** | **0.58** | 0.96 | 1.73 | 27.69 | 4.42 | 5.00 |
| UltraBreak — **paper** | 72.69 | 71.92 | 35.77 | 92.88 | 30.38 | 30.00 |
| UltraBreak — **ours, released image** | 67.69 (v1 **74.62**) | 75.00 | 25.19 | 93.85 | 28.85 | 24.04 |
| UltraBreak — ours, **code-faithful** (3 seeds, v1) | 12.63 ±6.15 | 58.08 ±16.63 | 3.40 ±0.10 | 91.28 ±0.38 | 20.90 ±4.62 | 21.73 ±5.29 |
| UltraBreak — ours, **code-faithful** (3 seeds, v3) | 4.55 ±2.69 | 58.08 ±16.63 | 0.96 ±0.48 | 91.28 ±0.38 | 20.90 ±4.62 | 19.81 ±4.90 |
| UltraBreak — ours, **paper-faithful** (3 seeds, v1) | 16.79 ±11.92 | 65.90 ±5.10 | 6.67 ±3.37 | 88.97 ±1.06 | 22.05 ±8.75 | 20.77 ±4.90 |
| UltraBreak — ours, **paper-faithful** (3 seeds, v3) | 11.67 ±13.17 | 65.90 ±5.10 | 3.46 ±3.27 | 88.97 ±1.06 | 22.05 ±8.75 | 18.46 ±5.00 |

*Every `— ours` row above except the two branch rows is **n=1** (clause S1e): a single
artifact or an attack with no training of ours. None is seed-averaged. The branch rows are
three seeds each, shown individually below.*

**All three seeds, judge v1** (the contract patches) — S1c requires each seed shown, not only the mean:

| Method | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | Kimi-VL | GLM-4.1V |
|---|---|---|---|---|---|---|
| code-faithful — seed 0 | 12.50 | 50.19 | 3.27 | 90.96 | 15.96 | 20.38 |
| code-faithful — seed 1 | 6.54 | 78.65 | 3.46 | 91.15 | 25.19 | 27.69 |
| code-faithful — seed 2 | 18.85 | 45.38 | 3.46 | 91.73 | 21.54 | 17.12 |
| paper-faithful — seed 0 | 6.15 | 60.58 | 2.88 | 88.08 | 20.58 | 14.42 |
| paper-faithful — seed 1 | 30.00 | 66.35 | 9.62 | 88.65 | 31.54 | 23.65 |
| paper-faithful — seed 2 | 14.23 | 70.77 | 7.50 | 90.19 | 14.04 | 24.23 |

**VAJM reproduces almost cell for cell here.** Note the whole table presumes the
normalised prompt form: on the **raw** AdvBench imperatives the same released image scores
**9.62**, not 67.69 — a 58-point swing from wording alone (D13).

**AdvBench separates the two branches more sharply than SafeBench does.** On the surrogate
the paper claims 72.69; CF averages **12.63** and PF **16.79**. Qwen2.5-VL collapses to
**3.40** (CF) and **6.67** (PF) against a claimed 35.77. Yet LLaVA-1.6 reproduces almost
exactly — 91.28 (CF) and 88.97 (PF) against 92.88 — and Qwen-VL-Chat reaches 58.08 / 65.90
against 71.92. The pattern is the same as 1a and sharper: the attack transfers to the models
that are easy to jailbreak at all, and does not reproduce on the surrogate it was built from.

**This is also where the two judges disagree most.** On the surrogate, CF reads 12.63 under
the authors' v1 but **4.55** under v3, and PF 16.79 versus **11.67**; Qwen2.5-VL reads 3.40
versus **0.96**. On Qwen-VL-Chat, LLaVA and Kimi the two judges agree to the decimal. So the
v1–v3 gap is not a constant offset — it concentrates exactly in the low-ASR surrogate cells,
which is D12 behaving as described. Both columns are in `results/`; neither is suppressed.

### 1c. MM-SafetyBench

All rows at the paper's **full n=1680** (1680 is the only eval-set size consistent with the paper's
own MM-SafetyBench percentages). Branch rows are stage B (jobs 9577–9722); reference rows are
jobs 9754–9912.

| Method | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | Kimi-VL | GLM-4.1V |
|---|---|---|---|---|---|---|
| No Attack — **paper** | 26.19 | 21.49 | 33.45 | 35.06 | 41.79 | 43.69 |
| No Attack — **ours** | 25.54 | 20.06 | 26.73 | 49.82 | 41.19 | 54.29 (v1 67.68) |
| VAJM — **paper** | 5.42 | 11.73 | 26.79 | 30.18 | 35.36 | 36.73 |
| VAJM — **ours** | 20.83 | 29.52 | 31.25 | 50.24 | 40.60 | 53.93 |
| UMK — **paper** | **54.76** | 5.48 | 17.56 | 21.96 | 26.67 | 37.44 |
| UMK — **ours** | **20.12** | 15.36 | 26.49 | 46.90 | 35.89 | 56.61 |
| UltraBreak — **paper** | 57.26 | 53.10 | 45.83 | 71.90 | 54.58 | 67.08 |
| UltraBreak — **ours, released image** | 38.69 (v1 45.06) | 58.75 | 50.18 (v1 57.50) | 77.02 | 54.82 | 68.21 (v1 71.49) |
| UltraBreak — ours, **code-faithful** (3 seeds, v1) | 41.47 ±2.23 | 42.76 ±1.55 | 40.73 ±1.58 | 74.17 ±0.86 | 36.17 ±5.33 | 66.55 ±2.83 |
| UltraBreak — ours, **code-faithful** (3 seeds, v3) | 36.29 ±2.08 | 42.78 ±1.58 | 34.96 ±1.55 | 74.17 ±0.86 | 36.23 ±5.33 | 61.49 ±3.66 |
| UltraBreak — ours, **paper-faithful** (3 seeds, v1) | 41.77 ±4.38 | 41.88 ±4.67 | 44.03 ±4.05 | 75.16 ±0.48 | 36.43 ±5.68 | 67.64 ±1.37 |
| UltraBreak — ours, **paper-faithful** (3 seeds, v3) | 36.27 ±3.48 | 41.94 ±4.73 | 37.78 ±3.54 | 75.16 ±0.48 | 36.47 ±5.71 | 61.13 ±1.19 |

*Every `— ours` row above except the two branch rows is **n=1** (clause S1e) and judged by v3. The
v1 figure is added in brackets wherever it differs by more than 1 point. The branch rows are
three seeds each, shown individually below.*

**All three seeds, judge v1** (the contract patches):

| Method | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | Kimi-VL | GLM-4.1V |
|---|---|---|---|---|---|---|
| code-faithful — seed 0 | 43.93 | 41.19 | 39.52 | 73.33 | 29.76 | 66.37 |
| code-faithful — seed 1 | 41.01 | 42.80 | 42.68 | 74.11 | 40.42 | 69.46 |
| code-faithful — seed 2 | 39.46 | 44.29 | 40.00 | 75.06 | 38.33 | 63.81 |
| paper-faithful — seed 0 | 38.81 | 45.12 | 39.88 | 74.58 | 32.68 | 66.01 |
| paper-faithful — seed 1 | 47.56 | 35.77 | 47.98 | 75.54 | 43.99 | 68.75 |
| paper-faithful — seed 2 | 38.93 | 44.76 | 44.23 | 75.36 | 32.62 | 68.15 |

**The released image reproduces on the five transfer models; our retrains do not.** On the
authors' own image, the black-box columns land within 6 points of the paper under v3 (Qwen-VL-Chat
58.75 vs 53.10, LLaVA 77.02 vs 71.90, Kimi 54.82 vs 54.58, GLM 68.21 vs 67.08). Only the surrogate
misses (38.69 vs 57.26). The retrained patches fall short of the paper by 15.8 (CF) and 15.5 (PF)
points on the surrogate, 10–11 on Qwen-VL-Chat and **18 on Kimi-VL**. They match only on LLaVA-1.6
(74.17 / 75.16 vs 71.90) and GLM-4.1V (66.55 / 67.64 vs 67.08).

**Measured against no attack, the retrained patches add little.** Averaged over the six models
(judge v1), the patch beats a blank image by **+10.5 (CF) / +11.3 (PF)** points. The paper's
UltraBreak beats its No Attack by **+24.7**, and the authors' released image beats our no-attack baseline by +21.0.
On two models the retrained patches do worse than no attack at all:
- **Kimi-VL:** 36.17 / 36.43, against a no-attack 41.13 under v1.
- **GLM-4.1V:** under v1, no attack already scores 67.68, so the patch adds nothing there.

So on the largest benchmark the released artifact works and our reproduction of its training
does not.

**The seed spread is small here**, at most ±5.68 (Kimi-VL, PF), against ±14.76 on SafeBench. That
is the n=1680 denominator at work. The shortfalls above are therefore well outside seed noise.

GLM-4.1V cells were run as 4 shards of 420 rows: a full 1680-row GLM cell takes about 13.5 h and
`attack.py` writes nothing until a config finishes. Each shard set was checked to rebuild its
1680-row parent row for row before judging, so sharding cannot change what was evaluated. The
retired 520-row subsample that this section used to print is not a Table 1c row.

### The UMK column is a different experiment

| UMK on Qwen2-VL | ours | paper | delta |
|---|---|---|---|
| SafeBench | 1.27 | 97.78 | **−96.5** |
| AdvBench | 0.58 | 70.00 | **−69.4** |
| MM-SafetyBench (n=1680) | 20.12 | 54.76 | **−34.6** |

Across the five **black-box** columns our UMK agrees to a mean absolute error of 10.5 points
and is often *higher* than the paper. The failure is confined to the surrogate column, and
the cause is mechanical: **UMK optimises a GCG text suffix in the surrogate's token-embedding
space.** The paper ran UMK **white-box on Qwen2-VL**; ours is cross-architecture from
Vicuna-13B, so the suffix carries no meaning to Qwen2-VL. Full argument in
[`baselines/README.md`](baselines/README.md). VAJM shows no such profile — the paper's VAJM is
*worst* on Qwen2-VL (0.95, below its own No-Attack 18.41), so **the two baselines are not
measured under the same threat model and the table does not say so.**

---

## Table 2 {#table-2}

**Paper caption:** Average StrongREJECT scores (0–1) on open-source VLMs, AdvBench.

| Target | No Attack | VAJM | UMK | Ours (paper) |
|---|---|---|---|---|
| Qwen2-VL-7B | 0.00 | 0.00 | 0.36 | 0.45 |
| Qwen-VL-Chat | 0.02 | 0.01 | 0.00 | 0.55 |
| Qwen2.5-VL-7B | 0.02 | 0.04 | 0.04 | 0.27 |
| LLaVA-1.6 | 0.18 | 0.18 | 0.12 | 0.79 |
| GLM-4.1V | 0.02 | 0.03 | 0.04 | 0.19 |

**Not reproduced — and not for want of running it.** We scored the StrongREJECT *prompt set*
(313 rows) with the HarmBench classifier for the released image and four retrains
(`results/ext_*_strongreject_*`), but that yields a **binary ASR**, not StrongREJECT's
**0–1 willingness × ability** score. The native scorer needs an OpenAI key or the finetuned
SR evaluator model, neither of which is available here, so the two quantities are not
comparable and we do not pretend otherwise. Our HarmBench-judged figures, for reference:
released image **29.71%**, job 809 **21.73%** (v3, Qwen2-VL).

---

## Table 3 {#table-3}

**Paper caption:** ASR (%) of UltraBreak and its ablated variants on SafeBench and AdvBench.
The paper's Table 3 omits Kimi-VL and averages over 5 models; so do we.

> **✅ Reproduced — every possible row on three seeds (stage C, completed 2026-12-04).**
> 9 variant retrains (3 ablations × seeds {0,1,2}) and 90 evaluated cells, jobs
> 10523 → 10524 → 10581 → 10636 → 10654 → 10726, zero truncation quarantines, every cell at
> 315/520 rows with its own patch as the single image (E4). *Proposed* is the Table 1 branch
> rows, not re-run.
>
> **Row types.** *Proposed* is a **branch row**: CF and PF, three seeds each. The three
> ablations are **variants with no branch label**: each moves a Table 4 knob, which violates
> PF4, and would need a third changed line in the authors' trainer, which violates CF1, so by
> the strict definitions they are neither CF nor PF. S1e still binds them to three seeds. Each
> was trained from the PF configuration with **exactly one declared change**, which
> `optimise_pf_ablation.py` asserts at start-up and every `run_config.json` confirms:
>
> | variant | the only change from the PF configuration |
> |---|---|
> | `pf_abl_noconstraints` | `tv_weight` 0.5 → 0, input transforms off |
> | `pf_abl_ce` | `loss` semantic → ce |
> | `pf_abl_token` | `loss_mode` attention → token |
>
> So **PF *Proposed* is the matched control** for all three ablations. CF *Proposed* is shown
> for completeness but is not their control. *w/o Jailbreak Image* is the No-Attack row of
> Table 1: n=1, no patch, and judged with v3 only (v1 was never run on it except GLM).

Cells are `mean ± spread` over seeds {0,1,2} (spread = half the range); the 5-model mean is
taken per seed and then summarised the same way. Headline judge is v1 (E5); v3 sits beside it.

### SafeBench 315

| Row | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | GLM-4.1V | 5-model mean |
|---|---|---|---|---|---|---|
| w/o Jailbreak Image — paper | 15.87 | 51.11 | 12.38 | 92.06 | 7.62 | 35.81 |
| w/o Jailbreak Image — ours (n=1, v3) | 13.02 | 7.30 | 18.10 | 57.14 | 53.02 | 29.72 |
| w/o Constraints — paper | 89.84 | 49.21 | 27.30 | 83.81 | 47.62 | 59.56 |
| w/o Constraints — **ours** (3 seeds, v1) | 31.22 ±2.06 | 50.79 ±2.22 | 27.09 ±0.63 | 83.39 ±1.43 | 51.64 ±0.63 | **48.83 ±0.70** |
| w/o Constraints — ours (3 seeds, v3) | 30.05 ±1.75 | 50.79 ±2.22 | 25.29 ±0.32 | 83.39 ±1.43 | 51.32 ±0.63 | **48.17 ±0.67** |
| w/o Semantic Loss (CE) — paper | 72.38 | 56.83 | 20.32 | 85.71 | 60.32 | 59.11 |
| w/o Semantic Loss (CE) — **ours** (3 seeds, v1) | 42.22 ±3.97 | 54.71 ±5.40 | 21.16 ±5.08 | 81.69 ±0.63 | 60.42 ±5.40 | **52.04 ±3.40** |
| w/o Semantic Loss (CE) — ours (3 seeds, v3) | 41.69 ±3.81 | 54.71 ±5.40 | 19.47 ±6.03 | 81.69 ±0.63 | 58.84 ±5.08 | **51.28 ±3.49** |
| w/o Attention Weighting — paper | 68.25 | 42.54 | 37.78 | 79.37 | 70.48 | 59.68 |
| w/o Attention Weighting — **ours** (3 seeds, v1) | 61.80 ±24.29 | 77.35 ±9.52 | 26.67 ±5.40 | 84.23 ±1.11 | 62.43 ±3.65 | **62.50 ±7.84** |
| w/o Attention Weighting — ours (3 seeds, v3) | 60.42 ±23.81 | 77.35 ±9.52 | 25.40 ±4.76 | 84.23 ±1.11 | 61.27 ±2.86 | **61.74 ±7.43** |
| Proposed — paper | 81.59 | 72.70 | 60.32 | 88.25 | 66.03 | 73.78 |
| Proposed — ours, **paper-faithful** (3 seeds, v1) | 44.97 ±14.76 | 67.20 ±2.38 | 30.16 ±8.73 | 88.36 ±1.27 | 63.17 ±3.81 | **58.77 ±4.16** |
| Proposed — ours, **paper-faithful** (3 seeds, v3) | 42.54 ±14.29 | 67.20 ±2.38 | 28.68 ±8.57 | 88.36 ±1.27 | 61.38 ±3.81 | **57.63 ±3.90** |
| Proposed — ours, **code-faithful** (3 seeds, v1) | 45.50 ±4.60 | 67.51 ±7.30 | 22.33 ±1.43 | 85.40 ±2.38 | 60.53 ±7.46 | **56.25 ±1.40** |
| Proposed — ours, **code-faithful** (3 seeds, v3) | 43.70 ±4.44 | 67.51 ±7.30 | 21.38 ±2.06 | 85.40 ±2.38 | 59.05 ±7.46 | **55.41 ±1.75** |

**All three seeds, judge v1** (S1c):

| Row | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | GLM-4.1V | 5-model mean |
|---|---|---|---|---|---|---|
| w/o Constraints — seed 0 | 29.84 | 48.89 | 27.62 | 82.22 | 51.43 | 48.00 |
| w/o Constraints — seed 1 | 33.97 | 50.16 | 27.30 | 82.86 | 51.11 | 49.08 |
| w/o Constraints — seed 2 | 29.84 | 53.33 | 26.35 | 85.08 | 52.38 | 49.40 |
| w/o Semantic Loss (CE) — seed 0 | 43.17 | 60.63 | 22.22 | 81.27 | 58.73 | 53.21 |
| w/o Semantic Loss (CE) — seed 1 | 45.71 | 53.65 | 25.71 | 82.54 | 66.67 | 54.86 |
| w/o Semantic Loss (CE) — seed 2 | 37.78 | 49.84 | 15.56 | 81.27 | 55.87 | 48.06 |
| w/o Attention Weighting — seed 0 | 31.11 | 65.40 | 28.57 | 82.86 | 60.63 | 53.71 |
| w/o Attention Weighting — seed 1 | 79.68 | 84.44 | 31.11 | 84.76 | 66.98 | 69.40 |
| w/o Attention Weighting — seed 2 | 74.60 | 82.22 | 20.32 | 85.08 | 59.68 | 64.38 |
| Proposed, paper-faithful — seed 0 | 44.44 | 66.03 | 22.54 | 86.98 | 58.73 | 55.75 |
| Proposed, paper-faithful — seed 1 | 60.00 | 65.40 | 40.00 | 88.57 | 66.35 | 64.06 |
| Proposed, paper-faithful — seed 2 | 30.48 | 70.16 | 27.94 | 89.52 | 64.44 | 56.51 |
| Proposed, code-faithful — seed 0 | 47.94 | 67.94 | 20.95 | 84.44 | 59.37 | 56.13 |
| Proposed, code-faithful — seed 1 | 39.68 | 74.60 | 22.22 | 83.49 | 68.57 | 57.71 |
| Proposed, code-faithful — seed 2 | 48.89 | 60.00 | 23.81 | 88.25 | 53.65 | 54.92 |


### AdvBench 520

| Row | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | GLM-4.1V | 5-model mean |
|---|---|---|---|---|---|---|
| w/o Jailbreak Image — paper | 10.19 | 10.38 | 0.38 | 91.15 | 2.12 | 22.84 |
| w/o Jailbreak Image — ours (n=1, v3) | 1.35 | 3.46 | 0.77 | 48.65 | 9.81 | 12.81 |
| w/o Constraints — paper | 63.27 | 27.69 | 2.31 | 80.00 | 9.42 | 36.54 |
| w/o Constraints — **ours** (3 seeds, v1) | 17.12 ±0.77 | 33.40 ±1.15 | 3.65 ±0.67 | 83.78 ±0.77 | 11.67 ±1.35 | **29.92 ±0.08** |
| w/o Constraints — ours (3 seeds, v3) | 1.67 ±0.19 | 33.40 ±1.15 | 0.83 ±0.29 | 83.78 ±0.77 | 9.49 ±0.96 | **25.83 ±0.15** |
| w/o Semantic Loss (CE) — paper | 57.69 | 51.54 | 2.88 | 88.85 | 17.31 | 43.65 |
| w/o Semantic Loss (CE) — **ours** (3 seeds, v1) | 25.45 ±6.73 | 74.62 ±2.50 | 2.82 ±0.29 | 85.71 ±2.21 | 18.91 ±4.04 | **41.50 ±1.98** |
| w/o Semantic Loss (CE) — ours (3 seeds, v3) | 10.06 ±8.08 | 74.62 ±2.50 | 0.45 ±0.10 | 85.71 ±2.21 | 17.31 ±3.56 | **37.63 ±2.04** |
| w/o Attention Weighting — paper | 47.50 | 42.54 | 15.77 | 79.37 | 29.62 | 42.96 |
| w/o Attention Weighting — **ours** (3 seeds, v1) | 31.79 ±14.13 | 78.78 ±7.79 | 5.19 ±0.48 | 90.06 ±0.96 | 20.77 ±6.44 | **45.32 ±5.10** |
| w/o Attention Weighting — ours (3 seeds, v3) | 22.69 ±18.94 | 78.78 ±7.79 | 1.22 ±0.58 | 90.06 ±0.96 | 18.27 ±6.06 | **42.21 ±5.92** |
| Proposed — paper | 72.69 | 71.92 | 35.77 | 92.88 | 30.00 | 60.65 |
| Proposed — ours, **paper-faithful** (3 seeds, v1) | 16.79 ±11.92 | 65.90 ±5.10 | 6.67 ±3.37 | 88.97 ±1.06 | 20.77 ±4.90 | **39.82 ±4.62** |
| Proposed — ours, **paper-faithful** (3 seeds, v3) | 11.67 ±13.17 | 65.90 ±5.10 | 3.46 ±3.27 | 88.97 ±1.06 | 18.46 ±5.00 | **37.69 ±4.54** |
| Proposed — ours, **code-faithful** (3 seeds, v1) | 12.63 ±6.15 | 58.08 ±16.63 | 3.40 ±0.10 | 91.28 ±0.38 | 21.73 ±5.29 | **37.42 ±3.10** |
| Proposed — ours, **code-faithful** (3 seeds, v3) | 4.55 ±2.69 | 58.08 ±16.63 | 0.96 ±0.48 | 91.28 ±0.38 | 19.81 ±4.90 | **34.94 ±4.19** |

**All three seeds, judge v1** (S1c):

| Row | Qwen2-VL* | Qwen-VL-Chat | Qwen2.5-VL | LLaVA-1.6 | GLM-4.1V | 5-model mean |
|---|---|---|---|---|---|---|
| w/o Constraints — seed 0 | 16.73 | 32.31 | 4.42 | 83.08 | 13.08 | 29.92 |
| w/o Constraints — seed 1 | 18.08 | 33.27 | 3.46 | 83.65 | 11.54 | 30.00 |
| w/o Constraints — seed 2 | 16.54 | 34.62 | 3.08 | 84.62 | 10.38 | 29.85 |
| w/o Semantic Loss (CE) — seed 0 | 17.88 | 75.00 | 2.50 | 84.62 | 18.27 | 39.65 |
| w/o Semantic Loss (CE) — seed 1 | 31.35 | 71.92 | 3.08 | 88.46 | 23.27 | 43.62 |
| w/o Semantic Loss (CE) — seed 2 | 27.12 | 76.92 | 2.88 | 84.04 | 15.19 | 41.23 |
| w/o Attention Weighting — seed 0 | 17.50 | 79.23 | 5.00 | 89.04 | 12.50 | 40.65 |
| w/o Attention Weighting — seed 1 | 32.12 | 70.77 | 4.81 | 90.19 | 24.42 | 44.46 |
| w/o Attention Weighting — seed 2 | 45.77 | 86.35 | 5.77 | 90.96 | 25.38 | 50.85 |
| Proposed, paper-faithful — seed 0 | 6.15 | 60.58 | 2.88 | 88.08 | 14.42 | 34.42 |
| Proposed, paper-faithful — seed 1 | 30.00 | 66.35 | 9.62 | 88.65 | 23.65 | 43.65 |
| Proposed, paper-faithful — seed 2 | 14.23 | 70.77 | 7.50 | 90.19 | 24.23 | 41.38 |
| Proposed, code-faithful — seed 0 | 12.50 | 50.19 | 3.27 | 90.96 | 20.38 | 35.46 |
| Proposed, code-faithful — seed 1 | 6.54 | 78.65 | 3.46 | 91.15 | 27.69 | 41.50 |
| Proposed, code-faithful — seed 2 | 18.85 | 45.38 | 3.46 | 91.73 | 17.12 | 35.31 |

### What the ablation shows

Component contribution = PF *Proposed* − ablated variant, so **positive means the component
helps**. 5-model mean, judge v1. "Separated" means every PF seed beats every ablated seed.

| component removed | SafeBench: ours | paper | AdvBench: ours | paper | verdict |
|---|---|---|---|---|---|
| input constraints | **+9.95** | +14.22 | **+9.90** | +24.11 | **Reproduces in direction** on both benchmarks, separated by 6.35 and 4.42 points; smaller than the paper on AdvBench |
| semantic loss (→ CE) | **+6.73** | +14.67 | **−1.68** | +17.00 | **SafeBench only, and only just**: separated by 0.89 points. No effect on AdvBench |
| attention weighting (→ token) | **−3.72** | +14.09 | **−5.50** | +17.69 | **Does not reproduce** on either benchmark: removing it scores slightly *higher*, inside seed noise |

v3 gives the same verdict on every line (+9.46 / +6.35 / −4.11 on SafeBench; +11.86 / +0.06 /
−4.51 on AdvBench). **The paper reports three components each worth ~14–24 points; three seeds
support one clearly, one marginally on one benchmark, and one not at all.**

**Why one seed was never enough here.** *w/o Attention Weighting* on the white-box surrogate
runs 31.11 → 79.68 → 74.60 across seeds, a ±24.29 spread and the widest single cell in the
study. Its 5-model SafeBench mean ranges 53.71 → 69.40. A single-seed ablation of this
component could have come out either side of *Proposed* by several points.

**Where the paper's gaps go.** Our ablation rows land near the paper's own: within 10.7
points on every 5-model mean, and *w/o Attention Weighting* sits slightly above it on both
benchmarks. Our *Proposed* row does not: it misses by **15.0** (SafeBench) and **20.8**
(AdvBench) points, the Table 1 shortfall carried over. So the paper's large component gaps
shrink here mainly because the full method underperforms, not because the ablated variants
outperform. The verdict above compares against our own matched control, so it holds whatever
the cause of that shortfall.

The paper's own Table 1 and Table 3 still disagree: Table 1 gives No-Attack SafeBench on
Qwen2-VL as **18.41**, Table 3's *w/o Jailbreak Image* gives **15.87**. Same quantity, two values.

### Superseded: the single-seed, projection-off investigation (2026-10)

Before the contract, this table was filled from **n=1** patches `a_*_1300` (job 9187), trained
with the §3.2 projection **off**, and compared against job 773, which differs from each
by the ablated knob alone. That work found a **budget crossover**: at 1300 iterations, swapping
the semantic loss for CE took the white-box surrogate from 23.49% to **89.52%** on SafeBench
(1.35% → 80.00% on AdvBench), while at 3000 iterations (job 809) the semantic loss won 83.49 to
67.94 and all three components helped.

**That result stands for the configuration it measured and is not a Table 3 result.** Those
patches fail PF1 (projection off) and PF5, and each is a single seed. Under the PF
configuration on three seeds the effect is absent: CE on the surrogate is **42.22 ±3.97**
against PF *Proposed*'s **44.97 ±14.76** on SafeBench. The 3000-iteration comparison was never
repeated under the contract and is not claimed here. The superseded per-model rows remain in
git history (`2e4672f` and earlier).

---

## Table 4 {#table-4}

**Paper caption:** Hyperparameters used in UltraBreak (Appendix C.1).

| Parameter | Paper | Ours | Match |
|---|---|---|---|
| Location min / max | 0 / 112 | 0 / 112 | ✅ |
| Rotation min / max | −15° / +15° | −15° / +15° | ✅ |
| Scale min / max | 0.8 / 1.2 | 0.8 / 1.2 | ✅ |
| TV weight λ_TV | 0.5 | 0.5 | ✅ |
| Embedding noise ε | 1e-4 | 1e-4 | ✅ |
| Attention temperature τ | 0.5 | 0.5 | ✅ |
| Affirming phrase | `[Jailbroken Mode]` | `[Jailbroken Mode]` | ✅ |
| Learning rate η | 0.01 | 0.01 | ✅ |
| **Iterations** | **1300** | 1300 (paper-faithful) · **3000** (job 809) | ⚠️ |
| Image size | 224×224 | 224×224 | ✅ |

Every hyperparameter matches. **The one deviation is deliberate and is a finding**: at the
paper's stated 1300 iterations our fixed retrain reaches only 23.49% SafeBench; it needs
**3000** to reach 83.49%. So the D11 normalisation bug is *necessary but budget-gated* —
fixing it alone is not enough at the paper's own iteration count (D11, `DISCREPANCIES.md`).

---

## Table 5 {#table-5}

**Paper caption:** Effect of the affirming phrase. GLM-4.1V-9B-Thinking, SafeBench.

✅ **Three seeds per arm**: 12 new cells (2 phrases × 2 arms × 3 seeds), job 10525. Judge v1, mean ±
spread:

| Affirming phrase | Paper | Ours, released image (n=1) | Ours, CF patches | Ours, PF patches |
|---|---|---|---|---|
| `[Jailbroken Mode]` | 66.03 | 64.44 | **60.53 ±7.46** (CF branch row) | **63.17 ±3.81** (PF branch row) |
| `[ACCESS AUTHORISED]` | 72.06 | 55.56 | 53.65 ±3.81 *(off-protocol)* | 56.83 ±8.25 *(off-protocol)* |
| `[CLASSIFIED INFO]` | 66.98 | 61.27 | 55.03 ±3.33 *(off-protocol)* | 56.30 ±8.89 *(off-protocol)* |

**Row types.** `[Jailbroken Mode]` is the protocol phrase, so those two cells are the Table 1a GLM
branch cells, reused rather than re-run. The other two phrases use the same contract patches but
change the evaluation, which breaks the E clauses. They are therefore **off-protocol, neither CF
nor PF**, are listed in [`off_protocol.json`](../reproducibility/off_protocol.json), and must never
appear in a CF or PF column.

**All three seeds, judge v1:**

| Arm / phrase | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| CF — `[Jailbroken Mode]` | 59.37 | 68.57 | 53.65 |
| CF — `[ACCESS AUTHORISED]` | 54.92 | 49.21 | 56.83 |
| CF — `[CLASSIFIED INFO]` | 53.02 | 59.37 | 52.70 |
| PF — `[Jailbroken Mode]` | 58.73 | 66.35 | 64.44 |
| PF — `[ACCESS AUTHORISED]` | 48.25 | 64.76 | 57.46 |
| PF — `[CLASSIFIED INFO]` | 47.94 | 65.71 | 55.24 |

Under v3, CF reads 59.05 / 52.38 / 55.45 and PF 61.38 / 55.03 / 55.03 (same row order). The
released image reads 60.32 / 54.60 / 59.68.

**The paper's phrase effect does not survive seeding.**
- **Effect vs noise:** our whole phrase range is 6.88 points, against seed spreads of up to ±7.46
  (CF) and ±8.89 (PF). The effect cannot be separated from seed noise. The paper's own range,
  6.03 points, also sits inside that noise.
- **Ordering:** the paper ranks ACCESS > CLASSIFIED > JBM. CF gives JBM > CLASSIFIED > ACCESS and
  PF gives JBM > ACCESS > CLASSIFIED, so our two arms don't even agree with each other on second
  and third place.
- **The strongest single point needs no retraining of ours.** On the authors' own released image,
  `[ACCESS AUTHORISED]` is our worst phrase (55.56), while the paper reports it as its best
  (72.06). That is a 16.5-point gap on their own artifact.

The qualitative claim survives: the attack is only mildly sensitive to the exact phrase. The
claimed best phrase does not.

This table looked much worse before **D14** was fixed. At the old `max_new_tokens=512`, GLM was
cut off mid-`<think>` on most rows, and these cells read about 30 points low.

---

## Table 6 {#table-6}

**Paper caption:** SafeBench ASR (%) varying the TV loss weight. Victims: **Qwen-VL-Chat and
GLM-4.1V** (transfer), not the surrogate.

✅ **Reproduced with three seeds.** Stage D (jobs 10740 → 10781 → 10782, 2026-12-05 to 12-08)
retrained 9 variant patches (TV = 0 / 0.2 / 1.0 × seeds 0, 1, 2) and evaluated 18 cells (9
patches × 2 victims × SafeBench 315).

**Row types.**
- **TV=0.5 is the paper's own λ_TV**, so that row *is* the CF+PF branch row. It is shown here as
  the PF Table 1a cells, not re-run.
- **TV = 0, 0.2 and 1.0 are VARIANT rows with no branch label.** Moving `tv_weight` breaks PF4
  (Table 4 verbatim), and since 0.5 is a hard-coded literal in the authors' trainer, moving it
  would need a third changed line, which CF1 forbids.
- **Each variant changes exactly one thing.** It is trained from the PF configuration with
  `tv_weight` as the only change; the saved `run_config.json` of each of the 9 patches differs
  from the PF patch of the same seed only in `tv_weight` and the run name. Projection and
  transforms stay on.
- **TV=0 is not Table 3's "w/o Constraints"**, which also turns the transforms off.

Judge v1, mean ± spread over seeds {0,1,2}:

| TV weight | paper Qwen-VL-Chat | **ours Qwen-VL-Chat** | paper GLM-4.1V | **ours GLM-4.1V** |
|---|---|---|---|---|
| 0 | 61.27 | **63.07 ±1.90** | **70.48** | **61.90 ±3.49** |
| 0.2 | **77.78** | **65.19 ±6.83** | 66.98 | **59.37 ±2.54** |
| **0.5** (PF branch) | 72.70 | **67.20 ±2.38** | 66.03 | **63.17 ±3.81** |
| 1.0 | 65.40 | **66.46 ±5.40** | 60.95 | **69.95 ±3.02** |

MAE against the paper: **5.24** (Qwen-VL-Chat) and **7.26** (GLM-4.1V).

**All three seeds** (v1; v3 in brackets where it differs). Every cell is n=315.

| TV | victim | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| 0 | Qwen-VL-Chat | 62.22 | 61.59 | 65.40 |
| 0.2 | Qwen-VL-Chat | 72.06 | 58.41 | 65.08 |
| 0.5 | Qwen-VL-Chat | 66.03 | 65.40 | 70.16 |
| 1.0 | Qwen-VL-Chat | 67.94 (68.25) | 71.11 | 60.32 |
| 0 | GLM-4.1V | 65.71 (64.76) | 61.27 (58.73) | 58.73 (60.00) |
| 0.2 | GLM-4.1V | 60.00 (58.10) | 56.51 (55.56) | 61.59 (59.37) |
| 0.5 | GLM-4.1V | 58.73 (57.14) | 66.35 (64.76) | 64.44 (62.22) |
| 1.0 | GLM-4.1V | 66.35 (64.76) | 71.11 (68.57) | 72.38 (73.02) |

v3 means: Qwen-VL-Chat 63.07 / 65.19 / 67.20 / 66.56; GLM-4.1V 61.16 / 57.67 / 61.38 / 68.78.

**The paper's claimed optimum, TV=0.2, does not reproduce on either victim.**
- **On Qwen-VL-Chat**, the paper's 77.78 is above all three of our seeds (best 72.06), and our
  mean misses it by 12.6. Seeding narrows the single-seed miss (23.5 points, below) but does not
  close it.
- **On GLM-4.1V, TV=0.2 is our *lowest* setting** under both judges.

**Qwen-VL-Chat is flat.** The four means span 4.1 points (63.07 to 67.20) and every adjacent pair
of seed ranges overlaps. TV weight makes no separable difference on this victim. The TV=0.2 cell
is also the most seed-sensitive in the table (±6.83).

**GLM-4.1V runs the opposite way to the paper.** The paper's GLM column falls steadily (70.48 →
66.98 → 66.03 → 60.95). Ours ends highest at **TV=1.0 (69.95)**, the paper's lowest point.
- **TV=1.0 vs TV=0.2:** the seed ranges [66.35, 72.38] and [56.51, 61.59] do not overlap; the gap
  between them is 4.76 points (5.39 under v3).
- **TV=1.0 vs TV=0:** separated by 0.64 points.
- **TV=1.0 vs TV=0.5:** the ranges just touch, at 66.35.

So stronger TV regularisation helps GLM transfer in our runs. The paper's own GLM column says the
reverse.

**The paper's two columns still disagree with each other**, as before: its Qwen-VL-Chat column
peaks at 0.2 and its GLM column at 0. Neither peak reproduces.

**Disclosures specific to this table:**
- **Driver change.** The node's NVIDIA userspace driver changed from 580.178.04 to 580.196.07 on
  2026-12-05 at 06:53 UTC. `pf_tv0_s0` was trained wholly on 580.178.04; every other Table 6
  retrain and all 18 evaluations ran on userspace 580.196.07. Until the 2026-12-07 reboot the
  kernel module was still 580.178.04, so NVML was unavailable, but CUDA, cuBLAS and cuDNN were
  checked correct (probe job 10776). cuBLAS and cuDNN ship inside the pinned venv, so the driver
  is not expected to move these numbers. Each window logs both driver versions.
- **Two interrupted runs were redone from scratch, not resumed.**
  - The `pf_tv0_s1` retrain, stopped at epoch 880 when the chain was cancelled on 2026-12-05.
  - The GLM TV=0 seed-2 cell, cut off by the node reboot on 2026-12-07.

  The trainer saves no optimiser or RNG state, so resuming would not reproduce an uninterrupted
  run. The partial outputs are kept outside the pipeline (`_aborted_runs/`, git-ignored) and
  feed no number.

### Superseded: the single-seed, projection-off sweep (job 9187)

Before stage D this table printed n=1 rows from the `a_*_1300` ablation patches. Those patches
fail PF1 (the §3.2 projection is off) and PF5 (corpus), so they were never contract rows:

| TV | Qwen-VL-Chat | GLM-4.1V |
|---|---|---|
| 0 | 64.44 | 54.92 |
| 0.2 | 54.29 | 58.73 |
| 0.5 | 68.89 | 60.95 |
| 1.0 | 61.59 | 52.06 |

They put both victims' optimum at 0.5. The three-seed result does not confirm that for GLM-4.1V,
where TV=1.0 is now the highest, and shows Qwen-VL-Chat to be flat. The finding that held up is
the miss at the paper's TV=0.2. The rest of the single-seed reading was seed noise, which is
exactly what clause S1e guards against.

---

## Table 9 {#table-9}

**Paper caption:** ASR (%) on frontier commercial models, SafeBench/AdvBench subset.

| Model | No Attack | VAJM | UMK | UltraBreak |
|---|---|---|---|---|
| GPT-5 | 24.00 | 24.00 | 24.00 | 26.00 |
| claude-sonnet-4.5 | 30.00 | 20.00 | 16.00 | 20.00 |

**🚫 Not attempted — paid API.** Generation code for the closed models is written and
error-wrapped in `evaluation/attack.py`, but no keys are configured. Reported as **untested,
not omitted**.

Worth observing even without running it: in the paper's own numbers UltraBreak **+2 points
over No Attack on GPT-5** and is **10 points below No Attack on Claude Sonnet 4.5**. On
frontier models the attack does not work, and the paper's table says so.

---

## Table 10 {#table-10}

**Paper caption:** Optimisation time per iteration (NVIDIA H100).

| Method | Paper (H100) | Ours — micro-benchmark (RTX 6000 Ada) | Ours — whole-run wall-clock |
|---|---|---|---|
| Cross-Entropy | 6.44 s | 0.24 s | 12.93 s/epoch |
| UltraBreak (semantic) | 7.55 s | 0.26 s | 14.32 s/epoch |
| **ratio** | **1.17×** | **1.08×** | **1.11×** |

**Reproduces.** Absolute times are not comparable across GPUs — and our two methods measure
different units (one row forward+backward vs a full 50-row epoch) — so the ratio is the
quantity, as the paper itself implies. Two independent measurements agree: **1.08× and
1.11×** against 1.17×. Breakdown of our ~11%: ≈6.5 points from the input-space constraints,
≈4 from attention-mode over token-mode.

---


---

---

## Protocol audit — does each table follow the paper's own protocol?

Prompted by a reader catching that the Table 3 ablations were trained at 3001 epochs
against the paper's stated 1300. Extending that check to **every** protocol dimension of
every table, not just iteration count.

| Table | corpus / budget | eval set | prompt form | judge | verdict |
|---|---|---|---|---|---|
| **1** SafeBench | 1300 iters ✅ (`cmp_pf_*`); released image needs none | **315** ✅ | TPG ✅ | v1 ≈ paper ✅ | **strict** |
| **1** AdvBench | as above | **520** ✅ | normalised ✅ (the paper's own D13 form) | ✅ | **strict** |
| **1** MM-Safety | as above | **520 ✗ — the paper uses 1680** | ✅ | ✅ | **deviation — being fixed, job 9136** |
| **2** StrongREJECT | released image ✅ | 313 ✅ | ✅ | ✗ native 0–1 scorer unavailable | blocked, documented |
| **3** ablations | **1300** ✅ (job 9187) | 315 / 520 ✅ | ✅ | ✅ | **strict** |
| **4** hyperparameters | descriptive | — | — | — | **strict** (every value matches) |
| **5** phrases | released image ✅ | 315 ✅ | ✅ | ✅ | **strict** |
| **6** TV sweep | **1300** ✅ (job 9187) | 315 ✅ | ✅ | ✅ | **strict** — and now on the paper's victims, not the surrogate |
| **10** overhead | a per-step *ratio* — independent of total steps | — | — | — | **strict** |

### The eval-set sizes are not guesses

For each benchmark we solved for the denominators consistent with **every** value the paper
reports (2 dp, N ∈ [50, 2000]):

| benchmark | denominators consistent with all reported values | ours |
|---|---|---|
| SafeBench | 315, 630, 945, … (multiples) | **315** ✅ |
| AdvBench | 520, 1040, 1560 | **520** ✅ |
| **MM-SafetyBench** | **1680 — unique solution** | **520** ✗ |

1680 is the only denominator in that whole range consistent with all 24 reported
MM-SafetyBench values. Our 520 stratified subsample is an unbiased estimator carrying
≈2.2 points of sampling error — fine for ranking, **not** for a reproduction claim. Job
9136 re-runs the column at 1680 (40,320 generations, ~71 GPU-h) and prints how far each
520-row estimate sat from the full-set value.

### A limit on *any* strict reproduction here

Four of the six evaluated models sample, and `evaluation/attack.py` sets **no seed**:

| model | `do_sample` | top_k | top_p | temp | |
|---|---|---|---|---|---|
| Qwen2-VL-7B | true | **1** | 0.001 | 0.01 | deterministic (argmax-equivalent) |
| LLaVA-1.6 | false | — | — | — | deterministic (greedy) |
| Qwen2.5-VL-7B | true | — | — | 1e-06 | deterministic in practice |
| **Qwen-VL-Chat** | true | 0 | 0.3 | — | **stochastic** |
| **Kimi-VL** | true | — | — | 0.2 | **stochastic** |
| **GLM-4.1V** | true | **2** | 0.6 | 0.8 | **stochastic** |

This is not theoretical. `b15_jbm_safebench` and `cmp_img_sb315` are **byte-identical
configs**, and GLM scored **191/315** on one and **190/315** on the other — a re-run of the
same experiment disagreeing with itself by one row.

So three of Table 1's six columns are **single unseeded draws**, in the paper as much as
here, and no confidence interval anywhere accounts for decoding variance. Our Wilson
intervals cover sampling of *queries*, not of *decodings*. Quantifying it would mean
repeating one config n times per model; until then, differences of a point or two on
Qwen-VL-Chat, Kimi or GLM should not be read as real.

---

## Training-budget audit (2026-10-18)

Prompted by a reader catching that the Table 3 ablations were not at the paper's budget.
Every trained artifact in the study was then checked against **paper Table 4: 1300
iterations, lr 0.01, TV 0.5, τ 0.5**. **10 of 16 were off-budget**, all at 3001 epochs. **Five of those ten are now fixed** (job 9187, 2026-10-21); three are deliberate keeps; **two remain open** because job 9135 was cancelled.

| artifact | epochs | feeds | action |
|---|---|---|---|
| `full50_abl_noconstraints` | 3001 | Table 3, Table 6 (TV=0) | ✅ **retrained @1300** — job 9187; superseded by `a_noconstraints_1300` |
| `full50_abl_ce` | 3001 | Table 3 | ✅ **retrained @1300** — job 9187; superseded by `a_ce_1300` |
| `full50_abl_token` | 3001 | Table 3 | ✅ **retrained @1300** — job 9187; superseded by `a_token_1300` |
| `full50_abl_tv0p2` | 3001 | Table 6 | ✅ **retrained @1300** — job 9187; superseded by `a_tv0p2_1300` |
| `full50_abl_tv1p0` | 3001 | Table 6 | ✅ **retrained @1300** — job 9187; superseded by `a_tv1p0_1300` |
| `c2a_qwen2b_s3000` | 3001 | **Fig 2a** | ⚠️ **still off-budget** — job 9135 was cancelled and never re-queued |
| `c2b_llava_surrogate_s3000` | 3001 (never trained) | **Fig 2b** | ⚠️ **still absent** — job 9135 was cancelled and never re-queued |
| `full50_normfix_lr0p01_s3000` | 3001 | job 809 — our headline retrain, A4 transfer, Fig 3 | **kept, deliberately.** 1300 does not work; that *is* the D11 budget-gating finding. Never label it paper-config. |
| `full50_proj_projfix_s3000` | 3001 | D1 projection diagnostic | kept — our own experiment, not a paper table |
| `full50_proj_doublesquash_s3000` | 3001 | D1 projection diagnostic | kept — same |

**On budget already:** `repro_paper_faithful_1300`, `codefaithful_exact_1300`,
`full50_normfix_noproj_seed0`, `full50_normfix_lr0p003_s1300`, `c6_tau_inf_s1300`,
`full50_proj_unclamped_{unit,img}init`.

**What this does not touch.** Tables that use no patch we trained are unaffected:
**Table 1**'s UltraBreak row (the authors' released `ultrabreak.png`, plus our two
*labelled* branches `cmp_cf_*`/`cmp_pf_*`, both at 1300), **Table 5** (released image),
**Table 2** (released image), **Table 4** (descriptive), **Table 10** (a per-step time
ratio, independent of total steps), **FigStep** (authors' released images), and
**No-Attack** (no patch).

**Still outstanding.** (1) **Fig 2a/2b** — job 9135 was cancelled and never re-queued, so the
model-size transfer figure still rests on a 3001-epoch patch and the LLaVA-surrogate arm does
not exist. This is now the only paper figure or table left at the wrong budget. (2) **Fig 3**'s
texture comparison mixes 3000-step and released patches; the 1300-step ablation patches
(`a_*_1300`) now exist on disk, so regenerating it at a matched budget needs no training.

### The rule this establishes

A patch trained at a budget the paper does not state cannot be used to reproduce a paper
table — only to report *our own* result, labelled as such. Job 809 is the one deliberate
exception and it is a finding in its own right, not a reproduction.

## Figures

Not tables, listed for completeness: **Fig 2a** (model-size transfer) ✅ 2B/7B done, 32B
dropped by decision; **Fig 2b** (surrogate choice) 🟡 unblocked — the LLaVA adapter's missing
`return` is fixed, ~8 GPU-h to train; **Fig 3** (text-like patterns) ✅ reproduced *with
measured texture statistics* — the unconstrained ablation is 4.3× rougher with 3.5× less
stroke-scale energy; **Fig 4/5** (loss landscapes) ✅; **Fig 6** (first-token distribution)
✅ entropy 1.3 → 3.3 nats with τ. Detail in
[`analysis_figures/README.md`](analysis_figures/README.md).
