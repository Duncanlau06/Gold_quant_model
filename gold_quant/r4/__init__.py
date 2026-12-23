"""Round 4: one point-in-time data contract, many markets, one evaluation ledger.

    core.py       raw tables with availability dates, asset panel, targets, splits, leak tests
    store.py      feature store assembled from the source modules
    harness.py    fixed sizing rule, metrics, pre-registration and trial ledger
    ensemble.py   the final model (fixed before any round-4 result existed)

The protocol is in reports/round4/PROTOCOL.md.
"""
