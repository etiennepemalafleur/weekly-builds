# Week of 2026-12-14 — Recommender: BPR ranking (depth)

**Theme:** data/ML — DEPTH, not a new project. Closes the open loop in week-23's
recommender.
**Type:** depth/extension (user asked me to pick; breadth complete; BUILD in
weekly-builds, no new public repo).

## The loop it closes
The recommender project's headline was that an RMSE-trained matrix factorization
model LOST to plain popularity on top-10 recall (0.026 vs 0.105) — "better ratings,
worse recommendations." The README promised a ranking-trained model (BPR) would close
the gap. This week builds that and checks the claim.

## What's new
- `ranking.py` — from-scratch **BPR** (Bayesian Personalized Ranking): implicit
  feedback (rating >= 4 = positive), pairwise loss maximizing log σ(score_i − score_j)
  over sampled (user, positive, negative) triples, SGD with L2, item biases + latent
  factors. ~6s fit. `user_scores`, `recommend`.
- Ranking evaluation: shared top-K recall; `compare()` trains BPR + the RMSE MF and
  scores both plus popularity across K ∈ {1,5,10,20}. Own entry
  `python -m recommender.ranking`.
- Plots: `plot_ranking_models` (bar: BPR vs MF vs popularity at K=10) and
  `plot_recall_curve` (recall@K curve).
- 5 new tests (14 total): BPR ranks positives above negatives (synthetic), repro,
  cold-user fallback, recommend excludes/length, and a real-data check (BPR >> MF,
  >= popularity).

## Findings (MovieLens, recall@10)
- **BPR 0.143 vs popularity 0.105 vs RMSE-MF 0.026.** The model trained to RANK finally
  beats popularity and crushes the rating-trained one. BPR leads at every K (at K=1
  it's ~tied with popularity, pulling ahead as the list grows).

## The honest core
- The fix for "better ratings, worse recommendations" wasn't a fancier model — it was
  training for the objective we actually score. Train AND evaluate on what you care
  about.
- BPR's lead over popularity is real but modest; popularity stays a stubborn baseline
  (personalization helps, doesn't dominate).

## Why this matters for the portfolio story
Deepens the recsys project with a second, objective-correct algorithm (pairwise
ranking / implicit feedback), from scratch, and resolves the project's cliffhanger —
a clean, honest, memorable arc ("train for the right objective"). Reuses the committed
MovieLens snapshot; pure numpy/pandas/matplotlib, no new deps.

## Deliberately deferred / next
- NDCG / implicit-ALS; a graduation run (recommender now a strong two-study project).

## Status
Built and shipped 2026-12-14. 14 tests pass; verified end-to-end (BPR beats
popularity on real data). Two ranking charts.
