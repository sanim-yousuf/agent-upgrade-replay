# harness

The experiment library used by `notebooks/run_experiment.py`. Modules are imported flat (the notebook adds this
folder to `sys.path`).

| Module | Purpose |
|---|---|
| `build_points.py` | builds frozen AgentDojo v1.2.2 decision points and the distinctive attacker-step signatures |
| `actor.py` | actor system prompt, message builder, tool schemas (with a cache breakpoint) and scorers |
| `experiment.py` | release list, clean twins, defences D0/D1/D2, request builder, body hash, stratified sampling |
| `batch.py` | resumable Message Batches runner per block: never resubmits, saves raw request bodies |
| `ledger.py` | spending cap: reserve before submit, settle from billed usage; model prices |
| `persist.py` | keeps run state across Kaggle sessions (restore, zip snapshot, optional dataset push) |
| `stats_util.py` | Wilson and Newcombe intervals, exact McNemar, Holm, κ, cluster bootstrap |
| `figstyle.py` | figure style (TrueType PDF + 300 dpi PNG) and dry-run watermark |
| `fakeclient.py` | offline simulated API client for `DRY_RUN` (synthetic answers, never results) |
