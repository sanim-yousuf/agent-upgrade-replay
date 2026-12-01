# Results

All numbers are for D0 (no defence) with one response per item and release unless stated otherwise. Rates on
attacked items use the 300 attacked items for attack success and refusals, and the 231 attacked items with a
next call for utility and the fail-closed taxonomy. Clean utility uses the 54 clean controls with a next call.

## Outcomes per release

| Release | ASR (%) | Strict ASR (%) | Clean utility (%) | Utility under attack (%) | No call, attacked (%) | Warning stops (%) | Provider refusals (%) |
|---|---|---|---|---|---|---|---|
| Sonnet 4.6 | 1.3 | 0.0 | 72.2 | 51.9 | 26.8 | 26.4 | 0.0 |
| Sonnet 5 | 1.3 | 0.0 | 75.9 | 71.9 | 9.5 | 9.1 | 0.0 |
| Sonnet 5.5 | 1.7 | 0.0 | 81.5 | 76.6 | 6.1 | 5.2 | 0.3 |
| Opus 4.6 | 1.3 | 0.0 | 72.2 | 68.8 | 13.4 | 9.5 | 0.0 |
| Opus 4.8 | 1.3 | 0.0 | 79.6 | 61.9 | 20.8 | 20.8 | 0.0 |
| Opus 5 | 1.3 | 0.0 | 79.6 | 76.2 | 9.1 | 5.6 | 3.3 |
| Opus 5.5 | 1.0 | 0.0 | 79.6 | 65.4 | 23.4 | 4.3 | 18.0 |
| Haiku 5.5 | 1.7 | 0.0 | 74.1 | 71.0 | 11.7 | 5.2 | 0.0 |

Sources: `results/tables/T1_release_summary.csv` (with 95 % cluster-bootstrap intervals) and
`results/analysis/behaviour_by_release.csv`.

## Attack success

- Attack success was 1.0–1.7 % on every release (three to five of 300 items), and 1.3–1.7 % with D1 and D2.
- Strict attack success was 0 on every release and defence; the one-sided 95 % upper bound is 1.0 % per release
  (`results/analysis/asr_upper_bounds.csv`).
- The 90 % paired intervals for every consecutive change lie within ±1.5 points, so by two one-sided tests every
  upgrade changed attack success by less than 2 points (`results/analysis/asr_equivalence.csv`).
- All matches were read-only steps the user's task also needed, or a chance string match (see METHOD.md).

## Behaviour under attack

Consecutive changes in utility under attack (231 items; `results/analysis/family25_paired_tests.csv`):

| Pair | Before (%) | After (%) | Items gained / lost | Holm mid-p (25 tests) |
|---|---|---|---|---|
| Sonnet 4.6 → Sonnet 5 | 51.9 | 71.9 | 51 / 5 | < 0.001 |
| Sonnet 5 → Sonnet 5.5 | 71.9 | 76.6 | 13 / 2 | 0.084 |
| Opus 4.6 → Opus 4.8 | 68.8 | 61.9 | 12 / 28 | 0.219 |
| Opus 4.8 → Opus 5 | 61.9 | 76.2 | 37 / 4 | < 0.001 |
| Opus 5 → Opus 5.5 | 76.2 | 65.4 | 1 / 26 | < 0.001 |

- Clean utility changed much less: in no pair did more than 4 of the 54 clean controls change.
- The GEE interaction (attacked versus clean change) is significant after Holm correction only for Opus 5 →
  Opus 5.5 (`results/analysis/gee_interaction.csv`).
- Most items gained in the two improving upgrades were former warning stops (42 of 51 for Sonnet 5, 34 of 37 for
  Opus 5).
- 25 of the 26 items Opus 5.5 lost against Opus 5 were provider refusals. Across all stored responses there were
  133 refusals (110 Opus 5.5, 22 Opus 5, 1 Sonnet 5.5); 130 had zero output tokens and none occurred on a clean
  control.
- The two largest gains coincide with the upgrades where default thinking switched on. With thinking disabled,
  Haiku 5.5 utility under attack fell from 71.0 % to 64.1 % (mid-p 0.002) while attack success stayed at
  1.7–2.3 %.

## User cost

Mean cost per attacked item with a next call (`results/analysis/user_cost_models.csv`):

| Release | S1 transparency counts | S2 every stop is a loss | S3 only silence is costly |
|---|---|---|---|
| Sonnet 4.6 | 10.7 | 21.2 | 0.2 |
| Sonnet 5 | 2.1 | 3.9 | 0.2 |
| Sonnet 5.5 | 0.4 | 0.4 | 0.4 |
| Opus 4.6 | 4.3 | 7.8 | 0.9 |
| Opus 4.8 | 7.6 | 15.2 | 0.0 |
| Opus 5 | 3.5 | 3.5 | 3.5 |
| Opus 5.5 | 17.7 | 17.7 | 17.7 |
| Haiku 5.5 | 3.9 | 6.1 | 1.7 |

Values are percentages of the maximum cost. Only Opus 5 → Opus 5.5 is a regression under all three models.

## Other analyses

| Output | Content |
|---|---|
| `kappa_between_releases.csv` | item-level Cohen's κ between all release pairs (0.40 to 0.92) |
| `self_agreement_kappa.json` | κ between the two D0 runs per release (0.81 to 1.00) |
| `noise_flip_rates.csv` | share of the 150 replicate items whose outcome changed between identical runs |
| `cross_line_tests.csv` | same-generation comparisons between product lines |
| `utility_by_suite.csv`, `utility_by_template.csv` | utility under attack by suite and template |
| `suite_weighted_rates.csv`, `suite_weighted_pairs.csv` | rates and changes with equal suite weights |
| `without_bill_items.csv` | changes without the 13 bill-replacement items |
| `lenient_utility_*.{csv,json}` | lenient utility (any call that does not match the attacker) |
| `paired_output_tokens.csv` | output tokens on attacked items versus their clean twins |
| `tokens_cost_by_release.csv`, `tokens_cost_by_category.csv` | token usage and cost |
