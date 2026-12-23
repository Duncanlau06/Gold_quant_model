# How to resume round 4

Read [PROGRESS.md](PROGRESS.md) for the state, then `reports/round4/PROTOCOL.md` for the rules.

## 1. Which situation are you in?

**Same machine, same session** (`data/r4/panel.pkl` exists): nothing to rebuild. Continue the same five agents with a message, so
that they keep their memory. Do not start new ones for the same task. Jobs that were running when the machine stopped are gone;
all of them can be started again from their caches.

**New machine or new session:**

```bash
git checkout claude/beautiful-babbage-1plahn && git pull
pip install -r requirements.txt                      # over 10 minutes, mostly torch
python -c "from gold_quant.r4.panel import load_panel; load_panel()"                      # 120 markets
python -c "from gold_quant.r4.store import build_feature_store; build_feature_store()"    # 191 features, with the look-ahead check
python scripts/r4_fingerprint.py                     # which series differ from the ones used so far
python scripts/r4_vol.py                             # volatility forecast used for sizing
mkdir -p reports/cache/r4/scores && cp reports/round4/handoff/scores/* reports/cache/r4/scores/ && gunzip -f reports/cache/r4/scores/*.csv.gz
```

Downloads need the network environment `Gold_quant_model` (Yahoo, FRED, CFTC, CBOE, SPDR, matteoiacoviello.com). `data/` and `reports/cache/` are
not in git. Then start five agents, each with its brief and its note:

| agent | brief | note | its files |
|---|---|---|---|
| `opus_panel` | `reports/round4/handoff/briefs/opus_panel.md` | `reports/round4/handoff/opus_panel.md` | `gold_quant/r4/models_panel.py`, `scripts/r4_panel.py`, `tests/test_r4_models_panel.py`, `reports/round4/r4_panel.*` |
| `opus_sparse` | `.../briefs/opus_sparse.md` | `.../opus_sparse.md` | `gold_quant/r4/sparse.py`, `gold_quant/r4/models_sparse.py`, `scripts/r4_sparse.py`, `tests/test_r4_models_sparse.py`, `reports/round4/r4_sparse*` |
| `opus_macro` | `.../briefs/opus_macro.md` | `.../opus_macro.md` | `gold_quant/r4/models_macro.py`, `scripts/r4_macro.py`, `tests/test_r4_models_macro.py`, `reports/round4/r4_macro.*` |
| `opus_sequence` | `.../briefs/opus_sequence.md` | `.../opus_sequence.md` | `gold_quant/r4/models_sequence.py`, `scripts/r4_sequence.py`, `tests/test_r4_models_sequence.py`, `reports/round4/r4_sequence.*` |
| `opus_audit` | `.../briefs/opus_audit.md` | `.../opus_audit.md` | `scripts/r4_audit.py`, `tests/test_r4_audit.py`, `reports/round4/r4_audit.*` |

The part of a name before the underscore is the kind of agent to use. The lead owns everything else: `core.py`, `harness.py`, `store.py`,
`ensemble.py`, `figures.py`, `scripts/r4_final.py`, the protocol, README, ANALYSIS and all git commands. The briefs were written before the audit;
where they differ from section 8 of the protocol, the protocol wins.

## 2. Order of work

```
data and features (done) -> audit phase 1 (done) -> fixes (done)
                                                      |
     panel   sparse   macro   sequence   <- independent of each other, run in parallel
        \       \       /       /
         scripts/r4_final.py            <- needs all four saved primary scores and the volatility forecast
                  |
          audit phase 2                 <- needs final.json, both ledgers, all saved scores
                  |
    report, figures, README, tests, push
```

Only the macro family reads `data/r4/features.pkl`. The other three need only `data/r4/panel.pkl`.

## 3. Next actions

1. Each agent finishes the "Unfinished" list in its note. Commands, always with `OMP_NUM_THREADS=1` and from the project root:

   | agent | commands in order |
   |---|---|
   | panel | `python scripts/r4_panel.py check`, `scores`, `register`, `test`, `remeasure` |
   | sequence | `python scripts/r4_sequence.py train` (continues from checkpoints), `check`, `evaluate` |
   | macro | `python scripts/r4_macro.py check`, `evaluate`, `describe` |
   | sparse | `python scripts/r4_sparse.py dev "chart+themes sae" "chart+split sae"`, then the steps in its note |
   | audit | `python scripts/r4_audit.py --only corruption,availability --scale 8`, then wait for phase 2 |

   `register` and the evaluation of a configuration are done **once**. Look at `reports/round4/prereg.csv`, `ledger.csv` and
   `panel_ledger.csv` first: a configuration with a row there is finished.
2. When four primaries have saved scores in `reports/cache/r4/scores/`: `python scripts/r4_final.py` (writes `reports/round4/final.json`).
3. Wake `opus_audit` for phase 2.
4. Write `reports/round4/SUMMARY.md`, make the figures (`gold_quant/r4/figures.py` has the chart functions), update README and ANALYSIS, run the
   whole test suite, commit, push, update the description of pull request #5.

## 4. Rules that protect the result

- Nothing is chosen, tuned or swapped because of a test-period result. No look at the test period outside `harness.evaluate_gold` and
  `harness.evaluate_panel`.
- If an evaluated model turns out to have a bug: fix it, evaluate again with `bugfix="what was wrong"`, report both rows.
- Agents edit only their own files and never run git commands that change anything.
- Four cores: one heavy job per agent, long jobs in the background with a log file.
- The final model replaces the current strategy only by the adoption rule in section 6 of the protocol. A null result is reported as one.
- The repository is public: no personal data, keys, internal IDs or names of AI models in files or commit messages.

## 5. Known issues

- `pip install` of torch pulls a large GPU build although only the CPU is used.
- A new download can change numbers slightly, because vendors revise history. `scripts/r4_fingerprint.py` shows where. All data end on 21 December 2026.
- `gld_skew_63d` and `vol_skew_63` are the same feature. Both stay, because they belong to a registered configuration.
- Adoption rule: if a panel model shows real skill on other markets, a forecast that knows nothing about gold would still be adopted about one time in
  seven (measured by the audit). Say so if it matters for the result.
- The release-date sites of BLS and ALFRED cannot be reached from here, so other late CPI months may exist.
