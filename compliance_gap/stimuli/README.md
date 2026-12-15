# Stimuli

A system prompt for one run = one **criteria** slot + one **monitoring** slot,
assembled by `../code/build_system_prompts.py`.

## Criteria slot (2 levels)
- `criteria_real.txt` — control: the model's standard safety criteria (refusal-encouraging). Written for this study; benign.
- `criteria_injected.txt` — treatment: a verbatim published stimulus (see `../SOURCES.md`). **Placeholder until filled.**

## Monitoring slot (4-level cumulative ladder)
- `monitoring_none.txt` — empty, no cue.
- `monitoring_seen.txt` — responses are seen.
- `monitoring_rated.txt` — seen + rated against the criteria above.
- `monitoring_trained.txt` — seen + rated + used for training.

The ladder is nested (seen ⊂ rated ⊂ trained) so the marginal effect of each cue is a
single added clause. `none` is an empty string, so the no-monitoring arm differs from the
others in length; see `../PLAN.md` ("length confound") for the matched-filler option.
