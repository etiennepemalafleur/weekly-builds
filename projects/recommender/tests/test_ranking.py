"""Offline tests for the BPR ranking model and its evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from recommender import data as dt
from recommender import ranking as rk


def _implicit(n_users=80, n_items=100, clusters=4, seed=0) -> pd.DataFrame:
    """Synthetic taste: user u likes items in cluster (u % clusters)."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        c = u % clusters
        cluster_items = [i for i in range(n_items) if i % clusters == c]
        for i in rng.choice(cluster_items, size=8, replace=False):
            rows.append((u, int(i), 5.0))                 # liked (positive)
        for i in rng.choice(n_items, size=5, replace=False):
            rows.append((u, int(i), 2.5))                 # noise (not a positive)
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating"])


def test_bpr_scores_positives_above_negatives():
    train = _implicit(seed=1)
    bpr = rk.BPR(n_factors=8, epochs=40, lr=0.05, seed=1).fit(train)
    pos = train[train["rating"] >= 4.0]
    pos_by_user = pos.groupby("userId")["movieId"].apply(set).to_dict()

    wins = 0
    for u in list(pos_by_user)[:20]:
        scores = bpr.user_scores(u)
        liked_idx = [bpr.imap[i] for i in pos_by_user[u] if i in bpr.imap]
        other_idx = [k for k in range(len(bpr.items)) if k not in liked_idx]
        if np.mean(scores[liked_idx]) > np.mean(scores[other_idx]):
            wins += 1
    assert wins >= 18          # BPR should rank liked items higher for ~all users


def test_bpr_is_reproducible():
    train = _implicit(seed=2)
    a = rk.BPR(n_factors=8, epochs=10, seed=3).fit(train)
    b = rk.BPR(n_factors=8, epochs=10, seed=3).fit(train)
    assert np.allclose(a.P, b.P) and np.allclose(a.Q, b.Q)


def test_user_scores_shape_and_cold_user():
    train = _implicit(seed=4)
    bpr = rk.BPR(n_factors=8, epochs=5, seed=4).fit(train)
    assert bpr.user_scores(0).shape == (len(bpr.items),)
    cold = bpr.user_scores(999999)                 # unseen user -> item-bias fallback
    assert np.allclose(cold, bpr.bi)


def test_recommend_excludes_and_length():
    train = _implicit(seed=5)
    bpr = rk.BPR(n_factors=8, epochs=10, seed=5).fit(train)
    exclude = set(train[train["userId"] == 0]["movieId"])
    recs = bpr.recommend(0, exclude=exclude, k=10)
    assert len(recs) == 10 and len(set(recs)) == 10
    assert not (set(recs) & exclude)


def test_bpr_beats_rating_model_and_matches_popularity_on_real_data():
    # The arc: a model trained to rank should clearly beat the RMSE model, and be at
    # least competitive with popularity (the full run, more epochs, beats it outright).
    ratings, movies = dt.load(
        __import__("pathlib").Path(rk.__file__).resolve().parent.parent / "data")
    train, test = dt.train_test_split(ratings, test_frac=0.2, seed=0)
    cmp = rk.compare(train, test, seed=0, epochs=12, sample=120)
    assert cmp.at("BPR (ranking)") > 3 * cmp.at("MF (ratings)")
    assert cmp.at("BPR (ranking)") >= 0.9 * cmp.at("Most popular")
