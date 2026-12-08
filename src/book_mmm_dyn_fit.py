"""動的な土台の MMM（2026-12-01）：本の 7 章の MMM と同じ形で、土台の部分だけを変える。PyMC で直接書く（PyMC-Marketing 1.5 に無い形のため）。
共通（本のモデル・src/book_mmm15_fit.py の b0 と同じ）：売上は推定の週の最大値で割る、広告費は媒体ごとに推定の週の最大値で割る、
幾何の持ち越し（最大 8 週、重みの合計を 1）、ロジスティックの飽和、季節は年 2 次のフーリエ項（日の位置 ÷ 365.25）、祝日 2 つ、
事前分布：α ~ Beta(1, 3)、λ ~ Gamma(3, 1)、β ~ HalfNormal（尺度は支出のシェアに比例）、祝日の係数 ~ N(0, 2)、フーリエの係数 ~ Laplace(0, 1)、
誤差の尺度 σ ~ HalfNormal(2)。
種類（configs/base_improve.yaml の「動的」）：
  ll（局所水準）：切片と直線のトレンドの代わりに μ_t = μ_{t−1} + η_t、η_t ~ N(0, q²)、q ~ HalfNormal(尺度)、μ_1 ~ N(0, 2)。予測では最後の水準のまま
  ar1（AR(1) 誤差）：切片 ~ N(0, 2)・直線のトレンド ~ N(0, 2) あり、ε_t = ρ ε_{t−1} + η_t、ρ ~ 一様(−0.99, 0.99)。予測では ρ^h × 最後の外れを足す
variant：<種類>（全期間）、<種類>train（最後の 13 週を外して推定し、その 13 週を予測）、<種類>train_o2・_o3（起点を 13 週ずつ前にずらす：
  最後の 26・39 週を外して推定し、次の 13 週を予測。時系列の交差検証）
出力：results/book_mmm_dyn_<variant>/<sid>.npz（book_mmm_fit.py と同じ名前の項目）
使い方：.venv_mmm15/bin/python src/book_mmm_dyn_fit.py <variant> [並列数] [ブランド数]
"""
import os
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import yaml

MEDIA = ["paid_search", "shopping", "pmax", "facebook", "instagram"]
L_MAX = 8
HO = 13
OUT = "results/book_mmm_dyn_{}"
CFG = yaml.safe_load(open("configs/base_improve.yaml"))["動的"]


def parse(variant):
    """'lltrain_o2' → ('ll', True, 2)。起点 k：最後の 13k 週を外して推定し、次の 13 週を予測する"""
    m = re.fullmatch(r"([a-z0-9]+?)(train)?(?:_o(\d))?", variant)
    return m.group(1), bool(m.group(2)), int(m.group(3) or 1)


def lag_stack(x):
    """x: (T,) → (T, L_MAX)。列 l は l 週前の x（前は 0）"""
    T = len(x); out = np.zeros((T, L_MAX))
    for l in range(L_MAX):
        out[l:, l] = x[: T - l]
    return out


def fourier(dates, order=2):
    doy = dates.dt.dayofyear.to_numpy() / 365.25
    return np.column_stack([f(2 * np.pi * k * doy) for k in range(1, order + 1) for f in (np.sin, np.cos)])


def effect_np(xl, a, lam):
    """numpy 版：持ち越し → 飽和。xl: (T, L)、a, lam: (S,) → (S, T)"""
    w = a[:, None] ** np.arange(L_MAX)[None, :]; w = w / w.sum(1, keepdims=True)
    ad = np.einsum("tl,sl->st", xl, w)
    return (1 - np.exp(-lam[:, None] * ad)) / (1 + np.exp(-lam[:, None] * ad))


def fit_one(args):
    variant, sid = args
    path = f"{OUT.format(variant)}/{sid}.npz"
    if os.path.exists(path):
        return sid, "skip"
    import arviz as az
    import pymc as pm
    import pytensor.tensor as pt
    t0 = time.time()
    kind, train, k = parse(variant)
    cfg = CFG[kind]
    d = pd.read_csv("results/book_mmm_input.csv", parse_dates=["date_week"])
    full = d[d.sid == sid].reset_index(drop=True)
    n_tr = len(full) - HO * k if train else len(full)
    n_ev = n_tr + HO if train else len(full)               # 予測する週の終わり
    data = full.iloc[:n_tr]
    ch = [m for m in MEDIA if data[m].notna().all()]
    ymax = np.abs(data.y).max(); ys = data.y.to_numpy() / ymax
    xmax = np.abs(data[ch]).max().to_numpy()
    XL = np.stack([lag_stack(full[m].to_numpy() / xmax[j]) for j, m in enumerate(ch)])     # (M, T全, L)。持ち越しは全期間の広告費で計算
    EV = full[["event_bf", "event_xmas"]].to_numpy().astype(float); FO = fourier(full.date_week); TT = full.t.to_numpy().astype(float)
    share = (data[ch].sum(0) / data[ch].sum(0).sum()).to_numpy()
    prior_sigma = 1 / np.sqrt(1 - 2 / np.pi) * len(ch) * share
    M = len(ch); T = n_tr
    with pm.Model() as model:
        alpha = pm.Beta("alpha", 1, 3, shape=M); lam = pm.Gamma("lam", 3, 1, shape=M); beta = pm.HalfNormal("beta", sigma=prior_sigma, shape=M)
        g_ev = pm.Normal("gamma_event", 0, 2, shape=2); g_fo = pm.Laplace("gamma_fourier", 0, 1, shape=FO.shape[1])
        sigma = pm.HalfNormal("sigma", 2)
        w = alpha[:, None] ** pt.arange(L_MAX)[None, :]; w = w / w.sum(1, keepdims=True)
        ad = (pt.as_tensor(XL[:, :T]) * w[:, None, :]).sum(-1)                               # (M, T)
        media = (beta[:, None] * (1 - pt.exp(-lam[:, None] * ad)) / (1 + pt.exp(-lam[:, None] * ad))).sum(0)
        rest = media + pt.dot(EV[:T], g_ev) + pt.dot(FO[:T], g_fo)
        if kind.startswith("ll"):
            q = pm.HalfNormal("q", cfg["q の事前分布の尺度"]); l0 = pm.Normal("level0", 0, 2)
            z = pm.Normal("z", 0, 1, shape=T - 1)
            level = pm.Deterministic("level", pt.concatenate([l0[None], l0 + pt.cumsum(q * z)]))
            mu = pm.Deterministic("mu", level + rest)
            pm.Normal("y", mu, sigma, observed=ys)
        else:
            b0 = pm.Normal("intercept", 0, 2); g_t = pm.Normal("gamma_trend", 0, 2); rho = pm.Uniform("rho", -0.99, 0.99)
            mu = pm.Deterministic("mu", b0 + g_t * TT[:T] + rest)
            e = ys - mu
            pm.Potential("ar_first", pm.logp(pm.Normal.dist(0, sigma / pt.sqrt(1 - rho ** 2)), e[0]))
            pm.Potential("ar_innov", pm.logp(pm.Normal.dist(0, sigma), e[1:] - rho * e[:-1]).sum())
        idata = pm.sample(1000, tune=1000, chains=4, cores=1, target_accept=0.95, random_seed=1, progressbar=False)
    ds = lambda g: (idata[g].to_dataset() if hasattr(idata[g], "to_dataset") else idata[g])   # 新しい版では DataTree で返る
    PO = ds("posterior"); post = PO.stack(sample=("chain", "draw"))
    names = ["alpha", "lam", "beta", "sigma"] + (["q"] if kind.startswith("ll") else ["rho"])
    summ = az.summary(PO, var_names=names); div = int(ds("sample_stats")["diverging"].sum())
    a = post.alpha.to_numpy(); lm = post.lam.to_numpy(); b = post.beta.to_numpy(); S = a.shape[1]
    mu_tr = post.mu.to_numpy().T                                                             # (S, T)
    # 推定の週の当てはまり：局所水準は μ（水準込み）、AR(1) は 1 週先（μ + ρ × 先週の外れ）
    if kind.startswith("ll"):
        fit = mu_tr
    else:
        rho = post.rho.to_numpy(); e = ys[None, :] - mu_tr
        fit = mu_tr.copy(); fit[:, 1:] += rho[:, None] * e[:, :-1]
    # mROAS：期間 W の広告費を 1% 増やしたときの増分売上 ÷ 増分広告費（本のモデルと同じ定義。推定の週の範囲で）
    inW = data.inW.to_numpy().astype(bool)
    mr = np.zeros((M, S))
    for j, m in enumerate(ch):
        x = full[m].to_numpy()[:T] / xmax[j]; x1 = np.where(inW, x * 1.01, x)
        base = effect_np(lag_stack(x), a[j], lm[j]); new = effect_np(lag_stack(x1), a[j], lm[j])
        mr[j] = b[j] * (new - base).sum(1) * ymax / (0.01 * data.loc[inW, m].sum())
    extra = {}
    if train:
        h = np.arange(T, n_ev)
        rest_h = np.zeros((S, len(h)))
        for j in range(M):
            rest_h += b[j][:, None] * effect_np(XL[j][h], a[j], lm[j])
        rest_h += post.gamma_event.to_numpy().T @ EV[h].T                                     # 祝日の分（標本, 週）
        rest_h += post.gamma_fourier.to_numpy().T @ FO[h].T
        if kind.startswith("ll"):
            pred_h = post.level.to_numpy()[-1][:, None] + rest_h                              # 最後の水準のまま
        else:
            lin = post.intercept.to_numpy()[:, None] + post.gamma_trend.to_numpy()[:, None] * TT[h][None, :]
            e_last = ys[-1] - mu_tr[:, -1]; hh = np.arange(1, len(h) + 1)
            pred_h = lin + rest_h + (post.rho.to_numpy()[:, None] ** hh[None, :]) * e_last[:, None]
        extra = dict(pred_full=np.concatenate([fit.mean(0), pred_h.mean(0)]) * ymax, y_full=full.y.to_numpy()[:n_ev], n_train=T, origin=k)
    os.makedirs(OUT.format(variant), exist_ok=True)
    spend_W = data.loc[inW, ch].sum().to_numpy() * data.fx.iloc[0]
    n_par = M * 3 + 2 + FO.shape[1] + 1 + ((T - 1) + 2 if kind.startswith("ll") else 3)
    np.savez(path, ch=np.array(ch), mroas=mr, spend_W=spend_W, alpha=a, lam=lm, beta=b,
             q=post.q.to_numpy() if kind.startswith("ll") else np.zeros(0), rho=post.rho.to_numpy() if not kind.startswith("ll") else np.zeros(0),
             rhat=float(summ.r_hat.max()), ess=float(summ.ess_bulk.min()), div=div,
             fit_mean=fit.mean(0) * ymax, y_obs=data.y.to_numpy(), n_par=n_par, seconds=time.time() - t0, **extra)
    return sid, f"R̂ {summ.r_hat.max():.3f} 発散 {div} {time.time() - t0:.0f} 秒"


if __name__ == "__main__":
    variant = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    sids = sorted(pd.read_csv("results/book_mmm_input.csv", usecols=["sid"]).sid.unique())
    if len(sys.argv) > 3:
        sids = sids[: int(sys.argv[3])]
    from multiprocessing import get_context
    with get_context("spawn").Pool(nproc) as pool:
        for sid, msg in pool.imap_unordered(fit_one, [(variant, s) for s in sids]):
            print(variant, sid, msg, flush=True)
