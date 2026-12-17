## Pre-registration (written before any NN result was seen)

**Hypothesis.** Small, strongly regularised neural nets (MLP on the 27 standard features; LSTM / 1-D CNN on the last 40 days of
5 daily channels: GLD return, |GLD return|, DXY return, real-yield change, VIX log change) can extract non-linear structure that the
logit/XGBoost cannot, giving out-of-sample AUC > 0.5 for "GLD beats cash over 10 days".

**Success criterion (all required, for the 3-seed-mean NN ensemble `nn_ensemble`):** (a) block-bootstrap 95% AUC CI lower bound > 0.50;
(b) paired AUC diff vs baseline logit has CI excluding 0 on the positive side; (c) Sharpe minus buy & hold CI excludes 0 on the positive side.
Anything less = null. My prior: null (~85%).

**Configs (fixed before running; 5 NN + 1 ensemble = 6 trials; the DSR trial count is 6):** mlp16 (1x16, dropout .3, AdamW wd 1e-2);
mlp32x16 (2 layers, same regularisation); lstm8 (hidden 8, L=40); cnn8 (2 conv layers, 8 ch, L=40);
gkx_mlp8 (literature-inspired variant added after the literature review, pre-registered before results: 1x8, batch-norm, L1 1e-3, no dropout).
Early stopping on the last 20% of the purged training window (10-day gap), max 30 epochs, patience 5, lr 2e-3; 3 seeds averaged; scalers fit in-fold.
Refit every 63 days (not 21) for compute; the baseline logit is re-run with the same 63-day refit so comparisons are like-for-like.
