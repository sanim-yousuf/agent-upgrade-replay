# Running on Kaggle

1. Upload this repository (or at least `harness/`) as a private Kaggle Dataset and attach it to a new notebook.
   The notebook finds `harness/experiment.py` anywhere under `/kaggle/input`.
2. Import `notebooks/run_experiment.ipynb` (File → Import Notebook).
3. Add your Anthropic API key under Add-ons → Secrets with the name `ANTHROPIC_API_KEY` and attach it to the
   notebook. Never paste the key into a cell.
4. Run once with `DRY_RUN = True` to check the setup without spending anything.
5. Set `DRY_RUN = False`, check `CAP_USD`, and use *Save Version → Save & Run All (Commit)*. Batch jobs keep
   running on the provider side if the session ends.
6. If a session stops, attach the previous version's output (it contains the `replay_state` snapshot) as an
   input and run again; finished blocks are not sent again.

Optional: set `PUSH_STATE_DATASET` and add `KAGGLE_USERNAME` / `KAGGLE_KEY` secrets to version the run state as a
private Kaggle Dataset after every stage.
