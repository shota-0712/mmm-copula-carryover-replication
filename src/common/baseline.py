"""ベースライン用の基底と、FWL（Frisch–Waugh–Lovell）による残差化。"""
import numpy as np
import pandas as pd


def fourier(t_week: np.ndarray, order: int, period: float = 52.18) -> np.ndarray:
    k = np.arange(1, order + 1)
    a = 2 * np.pi * np.outer(t_week, k) / period
    return np.hstack([np.sin(a), np.cos(a)])


def spline(t: np.ndarray, knot_every: int) -> np.ndarray:
    """切断べき（3次）基底のスプライン。knot_every 週ごとに節点を置く。"""
    t = (t - t.min()).astype(float)
    knots = np.arange(knot_every, t.max(), knot_every)
    B = [t, t**2, t**3] + [np.clip(t - k, 0, None) ** 3 for k in knots]
    B = np.column_stack(B) if B else np.empty((len(t), 0))
    return (B - B.mean(0)) / (B.std(0) + 1e-12)


def residualize(Z: np.ndarray, sid: np.ndarray, week: np.ndarray, basis_fn=None, week_fe=True, iters=30):
    """Z（n×k）から、系列固定効果・（任意で）暦週固定効果・（任意で）系列ごとの基底を取り除く。"""
    Z = Z.astype(float).copy()
    gi = pd.factorize(sid)[0]; ti = pd.factorize(week)[0]
    groups = [np.where(gi == g)[0] for g in range(gi.max() + 1)]
    bases = [basis_fn(i) for i in groups] if basis_fn else None
    for _ in range(iters if (week_fe and basis_fn) else 1 if not week_fe else iters):
        for k in range(Z.shape[1]):
            Z[:, k] -= (np.bincount(gi, Z[:, k]) / np.bincount(gi))[gi]
        if bases:
            for idx, B in zip(groups, bases):
                if B.shape[1]:
                    Z[idx] -= B @ np.linalg.lstsq(B, Z[idx], rcond=None)[0]
        if week_fe:
            for k in range(Z.shape[1]):
                Z[:, k] -= (np.bincount(ti, Z[:, k]) / np.bincount(ti))[ti]
    return Z
