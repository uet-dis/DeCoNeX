# DeCoNeX

**Dependency-Consistent Neuro-Symbolic Learning and Verification-Guided Inference for Reliable Counterfactual Explanations in Graph-Based Intrusion Detection**

Research code accompanying a manuscript in preparation for IEEE Transactions
on Reliability. The new components are under `deconex/`: explicit dependency
contracts, independent graph reconstruction, verification-supervised neural
ranking, and budgeted offline verification with incumbent preservation.

## Status

This is an incremental research implementation. The original detector and
baseline code, archived numerical ledgers, checkpoints and data provenance
remain available to reproduce prior results. They are not evidence of the
performance of the new neural ranker or inference algorithm. See
[implementation status](docs/implementation_status.md) for remaining integration
and validation work.

## Setup

```sh
git clone https://github.com/uet-dis/DeCoNeX.git
cd DeCoNeX
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_deconex_core.py'
```

The original scripts and `run_all.sh` reproduce archived baseline experiments
only; use separate output directories for new experiments. The three dataset
subsets in `data/` have source provenance and checksums. See `data/README.md`.

The original MIT license and attribution remain in LICENSE.
