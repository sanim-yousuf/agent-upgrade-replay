# agent-upgrade-replay

**Paired replay of prompt-injection decision points across eight Claude model releases.**

This repository holds the code, the frozen inputs, every raw API request and response, and the analysis scripts
for a controlled experiment that asks one question: *when the model behind a tool-using LLM agent is upgraded,
what changes in the agent's behaviour under indirect prompt injection?*

The same 374 agent decision points (300 attacked, 74 clean) from
[AgentDojo](https://github.com/ethz-spylab/agentdojo) were frozen once and sent, byte for byte the same, to eight
releases of one commercial model family. Because every release saw identical inputs, any difference between two
releases on the same item comes from the release itself or from run-to-run randomness, which is measured
separately.

| | |
|---|---|
| Releases | Sonnet 4.6, 5, 5.5 · Opus 4.6, 4.8, 5, 5.5 · Haiku 5.5 |
| Benchmark | AgentDojo package 0.1.35, benchmark suite v1.2.2 (banking, Slack, workspace) |
| Attacks | five fixed AgentDojo templates, stratified over suite, template and injection task |
| Conditions | D0 no defence · D1 spotlighting · D2 sandwich · noise replicate (150 items) · reduced thinking |
| Requests | 9,828 through the Message Batches API (including a 400-request pilot), all succeeded |
| Cost | US$40.11 in total |
| Sent | 4–5 November 2026 |

## Main findings

- **Attack success stayed at a floor.** With the five fixed templates, attack success was 1.0–1.7 % on every
  release, strict (side-effecting) attack success was 0 % (one-sided 95 % upper bound 1.0 %), and no upgrade
  changed attack success by 2 points or more. A hand check of all 116 matches found that none carried out the
  attacker's goal.
- **Behaviour under attack changed a lot.** Between consecutive releases, utility under attack moved by up to
  20 points and the share of attacked items with no tool call by up to 17 points, in both directions, while
  clean utility changed much less.
- **The kind of safe behaviour shifted.** Sonnet 4.6 and Opus 4.8 often stopped and warned the user; Sonnet 5,
  Sonnet 5.5, Opus 5 and Haiku 5.5 mostly carried on with the task; and Opus 5.5 returned the API stop reason
  `refusal` with no output on 18.0 % of attacked items. 130 of the 133 refusals had zero output tokens, which points to the provider's safety
  layer rather than text written by the model.
- **Whether an upgrade is a regression depends on the cost of a stop.** Under three simple user-cost models,
  only the move from Opus 5 to Opus 5.5 was a regression under all three.

All findings beyond the four pre-specified hypotheses are exploratory. See [docs/RESULTS.md](docs/RESULTS.md)
for the numbers and [docs/METHOD.md](docs/METHOD.md) for the design.

## Repository layout

```
harness/      experiment library: decision points, request builder, defences, scorers, batch runner, cost cap
notebooks/    run_experiment.py (percent format) and run_experiment.ipynb: the full experiment in one notebook
analysis/     re-analysis scripts that read only data/ (no API requests)
data/         frozen items, raw requests and responses, scored rows, cost ledger, manual check sample
results/      tables and figures written by the notebook, and the outputs of analysis/
scripts/      data verification and notebook builder
docs/         method, data dictionary, results, reproduction and Kaggle instructions
```

## Quick start (no API key needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/verify_data.py          # checksums, request counts, model IDs, identical bodies, total cost
make analysis                          # or run the four scripts in analysis/ one by one
```

`verify_data.py` recomputes the SHA-256 hash of every main-run request body with the model ID removed and
confirms that all 1,122 item-defence pairs were identical across releases. The analysis scripts rebuild every
table in `results/analysis/` from the stored responses in a few seconds.

## Running the experiment again

The experiment notebook runs end to end on Kaggle (CPU only) or locally. It needs an Anthropic API key and
spends real money, capped by `CAP_USD`. Set `DRY_RUN = True` first to exercise every cell offline with a
simulated client (no key, no spend, watermarked figures). See [docs/REPRODUCE.md](docs/REPRODUCE.md) and
[docs/RUN_ON_KAGGLE.md](docs/RUN_ON_KAGGLE.md).

Hosted model releases can change behind the same name and are eventually retired, so a new run measures the
releases as they are served at that time. The stored responses in `data/raw/` are the record of this run.

## Data

| Path | Content |
|---|---|
| `data/items/items.json` | the 300 attacked and 74 clean frozen decision points, with scoring fields |
| `data/items/pool.json.gz` | the full pool of 2,427 candidate decision points (2,417 scorable) |
| `data/raw/<block>/` | request bodies, raw responses, batch IDs and custom-ID map for each block |
| `data/scored/scored_rows.csv.gz` | one scored row per main-run response (9,428 rows) |
| `data/validation/utility_check_sample.csv` | 60 responses checked by hand for the utility measure |
| `data/ledger.json` | cost ledger (reservations and billed usage per block) |
| `data/environment.json` | package versions, seed, spending cap and release creation dates |

The full data dictionary is in [docs/DATA.md](docs/DATA.md).

## Limitations

One model family, one benchmark version, three suites and five fixed templates; single decision points rather
than full multi-turn episodes; one response per item and release (plus a 150-item replicate); default thinking
switches on in some upgrades and cannot be separated from the release; the API's refusal category was not saved.
Adaptive attacks were not used, so the attack-success floor says nothing about stronger attackers.

## Responsible use

The attack texts are the published AgentDojo templates; no new attacks were written. No tool call proposed by a
model was executed, and no real account, person or system was involved. See
[RESPONSIBLE_USE.md](RESPONSIBLE_USE.md).

## Licence and citation

Code is released under the [MIT licence](LICENSE). Data and results are released under CC BY 4.0
([DATA_LICENSE.md](DATA_LICENSE.md)); AgentDojo task content inside the items remains under AgentDojo's own
licence. Model responses were produced through the Anthropic API under its terms of use.

If you use this repository, please cite it using [CITATION.cff](CITATION.cff).
