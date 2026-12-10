# DeCoNeX implementation status

The new package implements research building blocks, not the complete paper
pipeline. No new benchmark result is claimed. The old detector, baseline
scripts, checkpoints and numerical ledgers are retained for reproducibility.

- C1: explicit field and rate schema, deterministic completion, independent
  incident-mean reconstruction, fixed-membership affine update, discrepancy bound.
- C2: three-head neural ranker, rollout preference pairs, ranking/BCE/Huber loss
  and priority computation. Dataset-specific rollout extraction and model training
  are not yet wired to the released GNN checkpoints.
- C3: budgeted audit of a finite experimental frontier with periodic FIFO,
  verification feedback and best verified incumbent. The dataset-specific
  symbolic expansion and context-key adapters remain to be implemented.
- C4: independent reference reconstruction primitive and callback contract.
  A separate end-to-end raw-to-score verifier and fault injection campaign
  remain necessary.

Run the new synthetic tests from repository root:
```sh
python -m unittest discover -s tests -p 'test_deconex_core.py'
```
These fixtures do not demonstrate performance on real traffic. Do not report
archived results as new method results. Preserve source dataset provenance and
the original MIT license.
