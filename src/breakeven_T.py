"""損益分岐の週数 T*：何週あれば補正が補正なしに勝つか（2026-12-07）。事前の登録は docs/design/breakeven_T_prereg_20261207.md。
半人工データの比較（src/semisynth_compare.py、変えない）の部品を import し、広告費の系列を T = 129・260・520・1040 週に伸ばして、
補正の方法と補正なしの RMSE の比が T とともにどう動くかを見る。
- 広告費：実データの広告費（全媒体の行をまとめて）の定常のブロックブートストラップ（Politis & Romano 1994、平均の長さ LB 週、循環）。
  ブランドごとに 1040 週の系列を 1 本引き、短い T はその先頭を使う（入れ子。T の間で同じ広告費の前半を共有）。
- 局所水準：緩い減衰 μ_t − μ_1 = φ_μ(μ_{t−1} − μ_1) + q z_t、φ_μ = 1 − 1/129（分散の上限 q²/(1 − φ_μ²) ≈ 64.8 q²）。
- 暦：実データの最初の週から 7 日ごとの月曜。ブラックフライデー・クリスマスの週は、その日を含む週（実データの定義を test で再現）。
- 期間 W：最後の 8 週の前の 52 週（実データと同じ）。
使い方：
  .venv/bin/python src/breakeven_T.py test
  .venv/bin/python src/breakeven_T.py pairs                  （分析の組の選び方。結果を見る前に固定）
  OMP_NUM_THREADS=1 .venv/bin/python src/breakeven_T.py smoke  （時間と失敗の数だけ。誤差は出さない）
  OMP_NUM_THREADS=1 .venv/bin/python src/breakeven_T.py run [R] [並列]
  .venv/bin/python src/breakeven_T.py summarize
"""
import glob
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.signal import lfilter

sys.path.insert(0, os.path.dirname(__file__))
import semisynth_compare as SC  # noqa: E402
from book_mmm_dyn_fit import fourier, lag_stack  # noqa: E402

SEED = 20261208                  # 反復の乱数（半人工データの比較と同じ。[SEED, ブランドの番号, 反復]）
SEED_SPEND = 20261209            # 広告費のブートストラップ（[SEED_SPEND, ブランドの番号, 試行]）
SEED_PICK = 20261207             # 組の選び方
TS_GRID = [129, 260, 520, 1040]
TMAX = max(TS_GRID)
LB = 13                          # ブロックの平均の長さ（週）
PHI_MU = 1 - 1 / 129             # 局所水準の減衰
SCENS = ["C6_contemp", "C1_lvl_hi", "C0_none"]
METHODS = ["NONE", "PROD_SEL", "PG_PORT", "2SCOPE_PORT", "STK_OWN", "TS", "ORC_U"]
CORR = ["PROD_SEL", "PG_PORT", "2SCOPE_PORT", "STK_OWN", "TS"]
N_STRATA, PER_STRATUM = 6, 4
Q_WIN = 0.95                     # T* の閾値
SHIFT = 0.10                     # 予算の配り直し：期間 W の総額の 10% を動かす
OUT = os.environ.get("BKT_OUT", "results/breakeven_T_20261207")   # 試しの通しは別の置き場に（BKT_OUT）


def config_hash():
    cfg = dict(SEED=SEED, SEED_SPEND=SEED_SPEND, SEED_PICK=SEED_PICK, TS_GRID=TS_GRID, LB=LB, PHI_MU=PHI_MU, SCENS=SCENS,
               METHODS=METHODS, N_STRATA=N_STRATA, PER_STRATUM=PER_STRATUM, SHIFT=SHIFT, base=SC.config_hash())
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    h.update(open(__file__, "rb").read())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- 組の選び方（結果を見る前に固定）
def pick_pairs():
    """S（s6abs）の 6 分位の層ごとに 4 組、1 ブランド 1 組まで。層は S の低い順に処理し、層の中は SEED_PICK で並べ替えた順に、
    まだ選んでいないブランドの組を取る"""
    p = pd.read_csv("results/idinfo_stages_20261207/pairs.csv")[["sid", "media", "s6abs"]].dropna()
    p = p.sort_values(["s6abs", "sid", "media"]).reset_index(drop=True)
    p["stratum"] = pd.qcut(p.s6abs.rank(method="first"), N_STRATA, labels=False)
    rng = np.random.default_rng(SEED_PICK); used = set(); out = []
    for s in range(N_STRATA):
        g = p[p.stratum == s]; g = g.iloc[rng.permutation(len(g))]; k = 0
        for _, r in g.iterrows():
            if r.sid in used:
                continue
            out.append(r); used.add(r.sid); k += 1
            if k == PER_STRATUM:
                break
    return pd.DataFrame(out).reset_index(drop=True)


# ---------------------------------------------------------------- 伸ばしたデータ
def events_of(dates):
    """その日を含む週（月曜から 7 日）に 1。ブラックフライデー（11 月の第 4 木曜の翌日）とクリスマス（12 月 25 日）"""
    out = np.zeros((len(dates), 2))
    for i, d in enumerate(dates):
        for y in {d.year, (d + pd.Timedelta(days=6)).year}:
            nov1 = pd.Timestamp(y, 11, 1); th4 = nov1 + pd.Timedelta(days=(3 - nov1.dayofweek) % 7 + 21)
            for c, day in ((0, th4 + pd.Timedelta(days=1)), (1, pd.Timestamp(y, 12, 25))):
                if d <= day <= d + pd.Timedelta(days=6):
                    out[i, c] = 1.0
    return out


def boot_index(Tb, rng):
    idx = np.empty(TMAX, int); idx[0] = rng.integers(Tb)
    new = rng.random(TMAX) < 1 / LB; starts = rng.integers(Tb, size=TMAX)
    for t in range(1, TMAX):
        idx[t] = starts[t] if new[t] else (idx[t - 1] + 1) % Tb
    return idx


def inW_of(T):
    w = np.zeros(T, bool); w[T - 60:T - 8] = True
    return w


def spend_path(bd):
    """受け入れの条件：すべての T と媒体で、期間 W の広告費の合計が正、先頭 T 週の広告費の分散が正。満たすまで試行を増やす"""
    for att in range(100):
        idx = boot_index(bd["T"], np.random.default_rng([SEED_SPEND, bd["bi"], att]))
        X = bd["X"][idx]; raw = bd["raw"][idx]
        ok = all((raw[:T][inW_of(T)].sum(0) > 0).all() and (X[:T].std(0) > 0).all() for T in TS_GRID)
        if ok:
            return X, raw, att
    raise RuntimeError(bd["sid"])


_STEPS = None


def ident_gen(raw, sid, ch):
    """ガイドの手順 2 を伸ばした広告費で計算し直す（KS の p < 0.05）。手順 3b は実データの判定をそのまま使う（近似）"""
    global _STEPS
    if _STEPS is None:
        _STEPS = pd.read_csv("results/copula_guide_steps.csv").set_index(["sid", "media"])
    out = []
    for j, m in enumerate(ch):
        P = raw[:, j]; z = (P - P.mean()) / P.std(ddof=1)
        s3b = bool(_STEPS.loc[(sid, m), "step3b_W_ok"]) if (sid, m) in _STEPS.index else False
        out.append(bool(stats.kstest(z, "norm").pvalue < 0.05) or s3b)
    return np.array(out)


def brand_T(bd, Xf, rawf, T):
    """実データのブランド bd の真の母数で、伸ばした広告費の先頭 T 週のブランドの辞書（SC.precompute・conf_setup に渡せる形）"""
    M = bd["M"]; X = Xf[:T]; raw = rawf[:T]
    dates = pd.Series(pd.date_range(bd["date0"], periods=T, freq="7D"))
    EV = events_of(dates); FO = fourier(dates); t = np.arange(T)
    Wm = SC.W_of(dates, t, EV)
    XL = [lag_stack(X[:, j]) for j in range(M)]
    Cprod = np.column_stack([SC.first_stage(X[:, j], Wm, True) for j in range(M)])
    C2s = np.column_stack([SC.first_stage(X[:, j], Wm, False) for j in range(M)])
    Pst = np.column_stack([SC.tr_norm(X[:, j] - X[:, j].mean(), np.ones(T, bool)) for j in range(M)])
    b = dict(bd); b.update(T=T, raw=raw, X=X, XL=XL, inW=inW_of(T), FO=FO, EV=EV, Cprod=Cprod, C2s=C2s, Pst=Pst,
                          ident=ident_gen(raw, bd["sid"], bd["ch"]))
    # 予算の配り直し：期間 W で全媒体を 0.9 倍し、総額の SHIFT を媒体 k に（k の W の中の週の配分に比例して）足す。
    # D[k] = Σ_j β_j (h_j(新) − h_j(元))（真の母数）
    Bj = raw[b["inW"]].sum(0); Btot = Bj.sum(); D = []
    for k in range(M):
        tot = np.zeros(T)
        for j in range(M):
            fac = (1 - SHIFT) + (SHIFT * Btot / Bj[j] if j == k else 0.0)
            xn = np.where(b["inW"], X[:, j] * fac, X[:, j])
            tot += bd["beta"][j] * (SC.h_true(lag_stack(xn), bd["a"][j], bd["lam"][j]) - SC.h_true(XL[j], bd["a"][j], bd["lam"][j]))
        D.append(tot)
    b["Dbud"] = np.array(D); b["Delta"] = SHIFT * Btot
    return b


def load_all(sids=None):
    B = SC.load_brands()
    d = pd.read_csv("results/book_mmm_input.csv", parse_dates=["date_week"])
    d0 = d.groupby("sid").date_week.min()
    out = []
    for bd in B:
        if sids is not None and bd["sid"] not in sids:
            continue
        bd["date0"] = d0[bd["sid"]]
        Xf, rawf, att = spend_path(bd); bd["Xf"], bd["rawf"], bd["spend_attempt"] = Xf, rawf, att
        out.append(bd)
    return out


# ---------------------------------------------------------------- 1 回
def ci4(E, DH, den, per_m, g_m, rng, fixed, b=None, se=None):
    """SC.mroas_ci と同じ近似で、2.5・5・95・97.5% 点"""
    u = (E @ DH) / den
    if fixed:
        draws = (b + se * rng.standard_normal(SC.N_DRAW)) * u[g_m]
    else:
        cm, bm, vm = per_m
        w = np.exp(-(cm - cm.min()) / 2); w = np.where(np.isfinite(w) & np.isfinite(vm), w, 0); w /= w.sum()
        gi = rng.choice(SC.G, size=SC.N_DRAW, p=w)
        draws = (bm[gi] + np.sqrt(vm[gi]) * rng.standard_normal(SC.N_DRAW)) * u[gi]
    return np.quantile(draws, [0.025, 0.05, 0.95, 0.975])


def one_T(bd, pc, cs, r):
    T, M = bd["T"], bd["M"]
    rng = np.random.default_rng([SEED, bd["bi"], r])
    z_mu = rng.standard_normal(TMAX)[:T]; z_eps = rng.standard_normal(TMAX)[:T]; w = rng.standard_normal((M + 1, TMAX))[:, :T]
    rng_ci = np.random.default_rng([SEED, bd["bi"], r, 7])
    U, Um = SC.draw_U(cs, w)
    z_mu = z_mu.copy(); z_mu[0] = 0.0
    mu = bd["level0"] + lfilter([1.0], [1.0, -PHI_MU], bd["q"] * z_mu)
    s2 = bd["sigma"] ** 2
    eps = np.sqrt((1 - SC.PI_U) * s2) * z_eps
    hs = np.column_stack([SC.h_true(bd["XL"][j], bd["a"][j], bd["lam"][j]) for j in range(M)])
    o = mu + bd["FO"] @ bd["f"] + bd["EV"] @ bd["gev"] + hs @ bd["beta"] + U + eps
    y = bd["ymax"] * np.exp(o)
    E = bd["ymax"] * np.exp(o - eps + (1 - SC.PI_U) * s2 / 2)
    m_true = np.array([SC.mroas_point(E, pc["dh_true"][j], bd["beta"][j], pc["den"][j]) for j in range(M)])
    Zs = cs["Z"]
    cz = lambda a_, b_: np.corrcoef(a_, b_)[0, 1] if np.std(a_) > 0 and np.std(b_) > 0 else np.nan
    corr_own = [cz(Zs[:, j], Um[:, j]) if Um is not None else np.nan for j in range(M)]
    WY = [Wi @ np.diff(o) for Wi, _ in pc["Wl"]]
    g0 = np.full(M, int(np.argmin(np.abs(SC.AG - 0.2))) * SC.NL + int(np.argmin(np.abs(SC.LG - 2.0))))
    res = {}
    res["NONE"] = SC.fit_cd(pc, WY, None, g0)
    res["PG_PORT"] = SC.fit_cd(pc, WY, pc["ext"]["PG"], g0)
    res["2SCOPE_PORT"] = SC.fit_cd(pc, WY, pc["ext"]["2SCOPE"], g0)
    stk = [(SC.fit_cd(pc, WY, pc["ext"]["STK"][rr], g0), rr) for rr in SC.RG_STK]
    best = min(stk, key=lambda t: t[0]["crit"]); res["STK_OWN"] = best[0]; res["STK_OWN"]["rho"] = best[1]
    res["TS"] = SC.fit_cd(pc, WY, pc["ext"]["PROD"], res["NONE"]["g"], fixed=True)
    WU = [Wi @ np.diff(U)[:, None] for Wi, _ in pc["Wl"]]
    res["ORC_U"] = SC.fit_cd(pc, WY, WU, g0)
    # 本番の手順（SC.one と同じ）：識別できる媒体に C → 手順 4 と ICON（観測の y を土台にした区間の幅の比 ≤ 6）→ 推定し直す
    idn = np.where(bd["ident"])[0]; kept = np.zeros(M, bool); sel_flags = [False, False]
    if len(idn):
        ex = [Wx[:, idn] for Wx in pc["ext"]["PROD"]]
        f1 = SC.fit_cd(pc, WY, ex, g0); sel_flags = [f1["nonconv"], f1["rankdef"]]
        for i, m in enumerate(idn):
            sig = abs(f1["gamma"][i]) > 1.645 * f1["gamma_se"][i]
            rs = np.random.default_rng([SEED, bd["bi"], r, 11])
            lo1, hi1 = SC.mroas_ci(y, pc["DH"][m], pc["den"][m], f1["per"][m], f1["g"][m], rs, False)
            rs = np.random.default_rng([SEED, bd["bi"], r, 11])
            lo0, hi0 = SC.mroas_ci(y, pc["DH"][m], pc["den"][m], res["NONE"]["per"][m], res["NONE"]["g"][m], rs, False)
            kept[m] = sig and (hi1 - lo1) <= 6 * (hi0 - lo0)
        if kept[idn].all():
            res["PROD_SEL"] = f1
        elif kept.any():
            res["PROD_SEL"] = SC.fit_cd(pc, WY, [Wx[:, kept] for Wx in pc["ext"]["PROD"]], g0)
        else:
            res["PROD_SEL"] = res["NONE"]
    else:
        res["PROD_SEL"] = res["NONE"]
    # 予算：真の最良の媒体 k*（真の増分の売上が最大）
    gain = np.array([float((E * np.expm1(bd["Dbud"][k])).sum()) for k in range(M)])
    rows, brows = [], []
    for meth in METHODS:
        f = res[meth]; fixed = f["fixed"]; rd = f["rankdef"]; nonconv = f["nonconv"]
        if meth == "PROD_SEL":
            nonconv = nonconv or sel_flags[0]; rd = rd or sel_flags[1]
        b = np.array([f["per"][m][1][f["g"][m]] for m in range(M)])
        se = np.array([np.sqrt(f["per"][m][2][f["g"][m]]) for m in range(M)])
        mh_all = []
        for m in range(M):
            gm = f["g"][m]; dh = pc["DH"][m][:, gm]
            try:
                mh = SC.mroas_point(E, dh, b[m], pc["den"][m]); mo = SC.mroas_point(y, dh, b[m], pc["den"][m])
                q4 = ci4(E, pc["DH"][m], pc["den"][m], f["per"][m], gm, rng_ci, fixed, b[m], se[m])
                nonfin = not (np.isfinite([mh, mo]).all() and np.isfinite(q4).all())
            except Exception:
                mh = mo = np.nan; q4 = np.full(4, np.nan); nonfin = True
            mh_all.append(mh)
            gam = np.nan
            if meth in ("PG_PORT", "2SCOPE_PORT", "STK_OWN", "TS"):
                gam = f["gamma"][m]
            elif meth == "PROD_SEL" and kept[m]:
                gam = f["gamma"][int(np.cumsum(kept)[m] - 1)]
            a_h, l_h = SC.AG[gm // SC.NL], SC.LG[gm % SC.NL]
            rows.append(dict(sid=bd["sid"], media=bd["ch"][m], T=T, rep=r, method=meth, m_true=m_true[m], m_hat=mh, m_hat_obs=mo,
                             lo95=q4[0], lo90=q4[1], hi90=q4[2], hi95=q4[3], alpha=a_h, lam=l_h, beta=b[m], gamma=gam,
                             kept=bool(kept[m]) if meth == "PROD_SEL" else np.nan, ident=bool(bd["ident"][m]),
                             kappa_used=float(cs["kappa"][m]), corrZU_own=corr_own[m],
                             f_nonfinite=nonfin, f_nonconv=nonconv, f_rank=rd,
                             w_edge=bool(a_h == SC.AG[-1] or l_h in (SC.LG[0], SC.LG[-1])),
                             fail=bool(nonfin or nonconv or rd or not (m_true[m] > 0))))
        if M >= 2:
            mh_all = np.array(mh_all)
            kh = int(np.nanargmax(mh_all)) if np.isfinite(mh_all).any() else -1
            brows.append(dict(sid=bd["sid"], T=T, rep=r, method=meth, M=M, k_hat=kh, k_star=int(np.argmax(gain)),
                              k_true_mroas=int(np.argmax(m_true)), gain_star=gain.max() / bd["Delta"],
                              gain_hat=(gain[kh] / bd["Delta"]) if kh >= 0 else np.nan,
                              mroas_wavg_true=float((m_true * pc["den"]).sum() / pc["den"].sum())))
    return rows, brows


def run_task(args):
    bd, sc, T, R, outdir, h = args
    path = f"{outdir}/{sc}_T{T}_{bd['sid']}.csv.gz"; bpath = path.replace(".csv.gz", "_budget.csv.gz"); meta = path + ".json"
    if os.path.exists(path):
        mt = json.load(open(meta)) if os.path.exists(meta) else {}
        if mt.get("hash") == h and mt.get("R") == R:
            return path, 0.0
        raise RuntimeError(f"既存の結果の設定が違う：{path}")
    t0 = time.time(); b = brand_T(bd, bd["Xf"], bd["rawf"], T); pc = SC.precompute(b); cs = SC.conf_setup(b, sc)
    rows, brows = [], []
    for r in range(R):
        rr, bb = one_T(b, pc, cs, r)
        rows += rr; brows += bb
    for x in rows + brows:
        x["scen"] = sc
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")
    if brows:
        pd.DataFrame(brows).to_csv(bpath, index=False, float_format="%.6g")
    json.dump(dict(hash=h, R=R, sid=bd["sid"], scen=sc, T=T, seconds=time.time() - t0), open(meta, "w"))
    return path, time.time() - t0


def run(R, nproc):
    h = config_hash(); outdir = f"{OUT}/parts_{h}"; os.makedirs(outdir, exist_ok=True)
    pk = pick_pairs(); pk.to_csv(f"{OUT}/picked_pairs.csv", index=False)
    B = load_all(set(pk.sid))
    pd.DataFrame([dict(sid=b["sid"], M=b["M"], T_real=b["T"], spend_attempt=b["spend_attempt"]) for b in B]).to_csv(f"{OUT}/brands.csv", index=False)
    tasks = [(bd, sc, T, R, outdir, h) for T in sorted(TS_GRID, reverse=True) for sc in SCENS for bd in B]
    t0 = time.time()
    with Pool(nproc) as p:
        for i, (path, sec) in enumerate(p.imap_unordered(run_task, tasks)):
            print(f"[{i + 1}/{len(tasks)}] {os.path.basename(path)} {sec:.0f}s 経過 {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 集計（登録の 5・6 節）
def apply_failures(d):
    key = ["scen", "T", "sid", "media", "rep"]
    base = d[d.method == "NONE"][key + ["m_hat", "lo90", "hi90", "lo95", "hi95", "fail"]].rename(
        columns={"m_hat": "m0", "lo90": "a0", "hi90": "b0", "lo95": "c0", "hi95": "d0", "fail": "fail0"})
    x = d.merge(base, on=key, how="left"); n_common = int(x[x.method == "NONE"].fail0.sum())
    x = x[~x.fail0.astype(bool)].copy(); fb = x.fail.astype(bool) & (x.method != "NONE")
    for c, c0 in (("m_hat", "m0"), ("lo90", "a0"), ("hi90", "b0"), ("lo95", "c0"), ("hi95", "d0")):
        x.loc[fb, c] = x.loc[fb, c0]
    return x, n_common


def pair_metrics(x):
    x = x.assign(e=x.m_hat / x.m_true - 1,
                 c90=((x.lo90 <= x.m_true) & (x.m_true <= x.hi90)).astype(float),
                 c95=((x.lo95 <= x.m_true) & (x.m_true <= x.hi95)).astype(float),
                 w90=(x.hi90 - x.lo90) / x.m_true, w95=(x.hi95 - x.lo95) / x.m_true)
    return x.groupby(["scen", "T", "method", "sid", "media"]).agg(
        bias=("e", "mean"), sd=("e", "std"), rmse=("e", lambda s: np.sqrt((s ** 2).mean())), cov90=("c90", "mean"),
        cov95=("c95", "mean"), w90=("w90", "median"), w95=("w95", "median"), n=("e", "size"),
        fail=("fail", "mean"), edge=("w_edge", "mean")).reset_index()


def ratio_table(pm):
    b = pm[pm.method == "NONE"][["scen", "T", "sid", "media", "rmse", "bias", "sd"]].rename(
        columns={"rmse": "rmse0", "bias": "bias0", "sd": "sd0"})
    x = pm.merge(b, on=["scen", "T", "sid", "media"]); x["ratio"] = x.rmse / x.rmse0
    return x


def tstar_of(Ts, Qs, thr=Q_WIN):
    """格子の上の T*（Q ≤ thr になる最小の T）と、log Q を log T で線形に補間した点の値。届かなければ inf、基準で既に届けば 129 以下"""
    Ts = np.asarray(Ts, float); Qs = np.asarray(Qs, float)
    hit = np.where(Qs <= thr)[0]
    if len(hit) == 0:
        return np.inf, np.inf
    k = hit[0]
    if k == 0:
        return Ts[0], Ts[0]
    l0, l1 = np.log(Qs[k - 1]), np.log(Qs[k]); t0, t1 = np.log(Ts[k - 1]), np.log(Ts[k])
    return Ts[k], float(np.exp(t0 + (np.log(thr) - l0) * (t1 - t0) / (l1 - l0)))


def cat_of(Tg):
    """順序の区分：0 = 129 以下、1 = (129, 260]、2 = (260, 520]、3 = (520, 1040]、4 = 1040 を超える"""
    return 4 if not np.isfinite(Tg) else TS_GRID.index(int(Tg))


def ext_tstar(Ts, mse_m, mse_0, thr=Q_WIN):
    """補助（外挿）：MSE(T) = a + b/T を 4 点に当てはめ、MSE_m/MSE_0 = thr² を解く"""
    X = np.column_stack([np.ones(len(Ts)), 1 / np.asarray(Ts, float)])
    am, bm = np.linalg.lstsq(X, mse_m, rcond=None)[0]; a0, b0 = np.linalg.lstsq(X, mse_0, rcond=None)[0]
    num = bm - thr ** 2 * b0; den = thr ** 2 * a0 - am
    if den <= 0:
        return np.inf
    return max(num / den, 0.0)


def cens_reg(xv, cat):
    """区間打ち切りの正規の回帰：log T* = a + b x + e、e ~ N(0, τ²)。区分の境は log 129・260・520・1040"""
    edges = np.log([129, 260, 520, 1040]); lo = np.r_[-np.inf, edges][cat]; hi = np.r_[edges, np.inf][cat]

    def nll(p):
        a, b, lt = p; s = np.exp(lt); m = a + b * xv
        pr = stats.norm.cdf((hi - m) / s) - stats.norm.cdf((lo - m) / s)
        return -np.log(np.maximum(pr, 1e-300)).sum()
    best = None
    for b0 in (0.0, 0.5, 1.0):
        r = optimize.minimize(nll, [np.log(400) - b0 * np.mean(xv), b0, 0.0], method="Nelder-Mead",
                              options=dict(maxiter=4000, xatol=1e-6, fatol=1e-8))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def summarize(indir=None, show=True, nb=2000):
    indir = indir or f"{OUT}/parts_{config_hash()}"
    fs = sorted(f for f in glob.glob(f"{indir}/*.csv.gz") if not f.endswith("_budget.csv.gz"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    db = pd.concat([pd.read_csv(f) for f in glob.glob(f"{indir}/*_budget.csv.gz")], ignore_index=True)
    pk = pd.read_csv(f"{OUT}/picked_pairs.csv"); key = pk[["sid", "media"]]
    x_raw, n_common = apply_failures(d)
    pm_all = pair_metrics(x_raw); pm_all.to_csv(f"{OUT}/pairs_all.csv", index=False)
    pm = pm_all.merge(key, on=["sid", "media"])                    # 主：選んだ 24 組
    rt = ratio_table(pm); rt.to_csv(f"{OUT}/pairs_main.csv", index=False)
    g = rt.groupby(["scen", "method", "T"])
    tab = pd.DataFrame(dict(Q=g.ratio.median(), B=g.bias.apply(lambda s: s.abs().median()), SD=g.sd.median(),
                            RMSE=g.rmse.median(), w90=g.w90.median(), w95=g.w95.median())).reset_index()
    cov = x_raw.merge(key).assign(c90=lambda z: ((z.lo90 <= z.m_true) & (z.m_true <= z.hi90)).astype(float),
                                  c95=lambda z: ((z.lo95 <= z.m_true) & (z.m_true <= z.hi95)).astype(float))
    cv = cov.groupby(["scen", "method", "T"])[["c90", "c95", "fail", "w_edge"]].mean().reset_index()
    tab = tab.merge(cv, on=["scen", "method", "T"])
    # Q のブランドの復元抽出（主の組は 1 ブランド 1 組なので、組の復元抽出と同じ）の 90% 区間
    rng = np.random.default_rng(0); qb = []
    for (sc, m, T), gg in rt.groupby(["scen", "method", "T"]):
        v = gg.ratio.to_numpy(); bs = np.median(v[rng.integers(len(v), size=(nb, len(v)))], 1)
        qb.append(dict(scen=sc, method=m, T=T, Q_lo=np.quantile(bs, 0.05), Q_hi=np.quantile(bs, 0.95)))
    tab = tab.merge(pd.DataFrame(qb), on=["scen", "method", "T"])
    tab.to_csv(f"{OUT}/table_T.csv", index=False)
    # 集約の T*
    ts = []
    for (sc, m), gg in tab.groupby(["scen", "method"]):
        gg = gg.sort_values("T"); tg, ti = tstar_of(gg["T"], gg.Q)
        ts.append(dict(scen=sc, method=m, Tstar_grid=tg, Tstar_interp=ti, Q129=gg.Q.iloc[0], Q1040=gg.Q.iloc[-1]))
    TS_ = pd.DataFrame(ts); TS_.to_csv(f"{OUT}/tstar_agg.csv", index=False)
    # 組ごとの T* と予測
    S = pk.set_index(["sid", "media"]).s6abs
    rows = []
    for (sc, m, sid, md), gg in rt.groupby(["scen", "method", "sid", "media"]):
        gg = gg.sort_values("T")
        if len(gg) != len(TS_GRID):
            continue
        tg, ti = tstar_of(gg["T"], gg.ratio)
        b0 = gg[gg["T"] == 129].iloc[0]
        rows.append(dict(scen=sc, method=m, sid=sid, media=md, S=S[(sid, md)], Tstar_grid=tg, Tstar_interp=ti, cat=cat_of(tg),
                         v0=129 * b0.sd0 ** 2, B0=b0.bias0, Tstar_ext=ext_tstar(gg["T"].to_numpy(), gg.rmse.to_numpy() ** 2, gg.rmse0.to_numpy() ** 2)))
    pt = pd.DataFrame(rows); pt["pred"] = np.log(pt.v0 / (pt.S * pt.B0 ** 2)); pt.to_csv(f"{OUT}/tstar_pairs.csv", index=False)
    # 事前の検定（6 節）：主は TS の C6・C1、ほかは補助
    tests = []
    for (sc, m), gg in pt.groupby(["scen", "method"]):
        if m in ("NONE", "ORC_U") or sc == "C0_none":
            continue
        xv = gg.pred.to_numpy(); cat = gg.cat.to_numpy(); xs = -np.log(gg.S.to_numpy()); n = len(gg)
        rho = stats.spearmanr(xv, cat)[0]; rho_s = stats.spearmanr(xs, cat)[0]
        n_in = int(((cat >= 1) & (cat <= 3)).sum())
        a, bslope, lt = cens_reg(xv, cat) if n_in >= 1 else (np.nan, np.nan, np.nan)
        bs_r, bs_rs, bs_b = [], [], []
        for _ in range(nb):
            i = rng.integers(n, size=n)
            bs_r.append(stats.spearmanr(xv[i], cat[i])[0]); bs_rs.append(stats.spearmanr(xs[i], cat[i])[0])
            if n_in >= 8:
                bs_b.append(cens_reg(xv[i], cat[i])[1])
        q = lambda v, p: float(np.nanquantile(v, p)) if len(v) else np.nan
        tests.append(dict(scen=sc, method=m, primary=(m == "TS" and sc in ("C6_contemp", "C1_lvl_hi")), n=n, n_within=n_in,
                          n_le129=int((cat == 0).sum()), n_gt1040=int((cat == 4).sum()),
                          rho=rho, rho_lo=q(bs_r, 0.05), rho_hi=q(bs_r, 0.95), rho_S=rho_s, rho_S_lo=q(bs_rs, 0.05), rho_S_hi=q(bs_rs, 0.95),
                          slope=bslope, slope_lo=q(bs_b, 0.05), slope_hi=q(bs_b, 0.95), logc=a, tau=np.exp(lt) if np.isfinite(lt) else np.nan))
    tt = pd.DataFrame(tests)
    tt["predicts"] = (tt.n_within >= 8) & (tt.rho >= 0.4) & (tt.rho_lo > 0) & (tt.slope_lo > 0)
    tt["form_ok"] = tt.predicts & (tt.slope_lo <= 1) & (tt.slope_hi >= 1)
    tt["S_rank"] = (tt.rho_S >= 0.4) & (tt.rho_S_lo > 0)
    tt.to_csv(f"{OUT}/tests.csv", index=False)
    # 実装の確認（6.3 節）：PG_PORT の C6
    pg = tab[(tab.scen == "C6_contemp") & (tab.method == "PG_PORT")].sort_values("T")
    impl = dict(B1040=float(pg.B.iloc[-1]), B129=float(pg.B.iloc[0]), Q_nonincreasing=bool((np.diff(pg.Q) <= 0.02).all()),
                Q1040=float(pg.Q.iloc[-1]))
    impl["bias_ok"] = impl["B1040"] <= 0.05; impl["win_ok"] = impl["Q1040"] <= Q_WIN
    # 予算の損失（主：選んだ組のブランドのうち媒体 2 つ以上）
    xb = db.copy()
    xb["loss"] = xb.gain_star - xb.gain_hat; xb["loss_rel"] = xb.loss / xb.mroas_wavg_true; xb["hit"] = (xb.k_hat == xb.k_star).astype(float)
    bud = xb.groupby(["scen", "method", "T"]).agg(loss_rel_mean=("loss_rel", "mean"), hit=("hit", "mean"), n_brand=("sid", "nunique")).reset_index()
    lb = xb.groupby(["scen", "method", "T", "sid"]).loss_rel.mean().reset_index()
    l0 = lb[lb.method == "NONE"].rename(columns={"loss_rel": "l0"}).drop(columns="method")
    lr = lb.merge(l0, on=["scen", "T", "sid"]); lr["d"] = lr.loss_rel - lr.l0
    bud = bud.merge(lr.groupby(["scen", "method", "T"]).d.median().rename("dloss_vs_none_med").reset_index(), on=["scen", "method", "T"])
    bud.to_csv(f"{OUT}/budget.csv", index=False)
    meta = dict(hash=config_hash(), common_excluded=n_common, n_rows=len(d), impl=impl)
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1, ensure_ascii=False)
    if show:
        pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
        print(tab.pivot_table(index=["scen", "method"], columns="T", values="Q").round(3))
        print(TS_.round(3)); print(tt.round(3).to_string()); print(meta)
        print(bud.pivot_table(index=["scen", "method"], columns="T", values="loss_rel_mean").round(4))


# ---------------------------------------------------------------- 確認
def test():
    d = pd.read_csv("results/book_mmm_input.csv", parse_dates=["date_week"])
    bad = 0
    for sid, g in d.groupby("sid"):
        ev = events_of(list(g.date_week)); bad += int(np.abs(ev - g[["event_bf", "event_xmas"]].to_numpy()).sum())
        T = len(g); bad += int((inW_of(T) != g.inW.to_numpy().astype(bool)).sum())
    print("祝日の列と期間 W の再現（実データとの食い違いの数）：", bad)
    pk = pick_pairs(); print("選んだ組", len(pk), "ブランド", pk.sid.nunique(), "層ごと", pk.groupby("stratum").size().tolist())
    B = load_all(set(pk.sid))
    print("広告費の試行（受け入れまで）：", [b["spend_attempt"] for b in B])
    bd = B[0]; b1 = brand_T(bd, bd["Xf"], bd["rawf"], 1040); b2 = brand_T(bd, bd["Xf"], bd["rawf"], 129)
    print("入れ子（129 週が 1040 週の先頭）：", bool(np.allclose(b1["X"][:129], b2["X"])))
    print("期間 W の長さ", int(b1["inW"].sum()), int(b2["inW"].sum()), " 予算の Δ > 0：", b1["Delta"] > 0)
    # 局所水準の分散：z を多数引いた t = 1040 の分散 ÷ q²（理論 (1 − φ^{2·1039})/(1 − φ²)）
    z = np.random.default_rng(1).standard_normal((4000, 1040)); z[:, 0] = 0
    m = lfilter([1.0], [1.0, -PHI_MU], z, axis=1)
    print("局所水準の分散 / q²（t = 129・1040）：", round(m[:, 128].var(), 1), round(m[:, -1].var(), 1),
          " 理論の上限", round(1 / (1 - PHI_MU ** 2), 1), " 酔歩なら", 129, 1040)
    # 予算：k の新しい広告費の総額が元と同じ
    X = b1["X"]; raw = b1["rawf"][:1040]; Bj = raw[b1["inW"]].sum(0); Btot = Bj.sum()
    tot = sum(((1 - SHIFT) + (SHIFT * Btot / Bj[j] if j == 0 else 0)) * Bj[j] for j in range(bd["M"]))
    print("予算の総額が同じ：", bool(np.isclose(tot, Btot)))
    idg = np.concatenate([brand_T(b, b["Xf"], b["rawf"], T)["ident"] for b in B for T in (129, 1040)])
    print("識別できる（手順 2 を伸ばした広告費で計算）の割合：", round(idg.mean(), 3))
    print("設定のハッシュ", config_hash())


def smoke():
    """時間と失敗の印だけ（誤差・偏りは計算しても表示しない）。媒体が一番多いブランドと 1 つのブランドで、各 T を 1 回"""
    pk = pick_pairs(); B = load_all(set(pk.sid))
    pick = [max(B, key=lambda b: (b["M"], b["T"])), min(B, key=lambda b: b["M"])]
    for bd in pick:
        for T in TS_GRID:
            t0 = time.time(); b = brand_T(bd, bd["Xf"], bd["rawf"], T); pc = SC.precompute(b); cs = SC.conf_setup(b, "C1_lvl_hi"); tp = time.time() - t0
            t1 = time.time(); rr, bb = one_T(b, pc, cs, 0); t2 = time.time() - t1
            df = pd.DataFrame(rr)
            print(f"M={bd['M']} T={T}: 前計算 {tp:.1f}s、1 回 {t2:.2f}s、失敗の印 {int(df.fail.sum())}/{len(df)}、予算の行 {len(bb)}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "test":
        test()
    elif cmd == "pairs":
        pk = pick_pairs(); print(pk.to_string())
    elif cmd == "smoke":
        smoke()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 200, int(sys.argv[3]) if len(sys.argv) > 3 else 6)
    elif cmd == "summarize":
        summarize()
    elif cmd == "dry":                   # 通しの確認（R = 2、値は表示しない。BKT_OUT に別の置き場を指定して使う）
        assert "BKT_OUT" in os.environ
        run(2, 6); summarize(show=False, nb=20)
        print("通し OK：", sorted(os.listdir(OUT)))
