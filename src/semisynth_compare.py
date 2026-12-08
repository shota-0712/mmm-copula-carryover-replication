"""半人工データでの補正の方法の比較（v2.1、2026-12-07）。事前の登録は docs/design/semisynth_compare_prereg_20261207.md
（v1 の節と、末尾の「v2（点検による改訂、本番を回す前）」の節。v2 が優先）。
実データ（65 ブランド、112 組）の実際の広告費を固定し、本番 kflogcg の事後の中央値を真の母数にして、既知の交絡（場面 C0〜C7）を
「広告費に合わせて需要 U を作る」逆向きの作り方で埋め込む。全方法を同じ軽い推定量（局所水準の GLS ＋ 持ち越し × 飽和の格子、
複数の媒体は座標ごとの降下）で推定し、真の mROAS（本番と同じ介入：期間 W の広告費だけ 1.01 倍）と比べる。
方法：NONE, PROD_SEL, PROD_ALL, PG_PORT（Park & Gupta の MMM への移植版）, 2SCOPE_PORT（2sCOPE の MMM への移植版）,
      STK_OWN（独自の積み上げ）, ICA3_IVPOLY・ICA4_IVPOLY（多項式の IV による ICA の近似）, TS（2 段）, ORC_U（参考。厳密な下限ではない）。
使い方：
  .venv/bin/python src/semisynth_compare.py test                 （本番の C の作り直しと mROAS の定義の単体の確認）
  OMP_NUM_THREADS=1 .venv/bin/python src/semisynth_compare.py smoke  （3 ブランド × 8 場面 × 2 回。失敗の数・時間・操作の確認だけ。誤差は出さない。
                                                                     出力は隔離の場所に、ハッシュと閲覧の記録つきで置く）
  OMP_NUM_THREADS=1 .venv/bin/python src/semisynth_compare.py run [R=500] [並列=8]   （点検の後で）
  .venv/bin/python src/semisynth_compare.py summarize          （事前の基準の判定と S の記述）
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import lfilter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
from book_mmm_dyn_fit import L_MAX, fourier, lag_stack  # noqa: E402

SEED = 20261208
PI_U = 0.5                                     # σ² のうち需要の揺れ U に回す割合（順向きのモデルの定常の分散。実現の分散は var_ratio で記録）
AG = np.round(np.arange(0.0, 0.901, 0.05), 2)  # 持ち越し α の格子
LG = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0])   # 飽和 λ の格子（真値に依らない固定の値）
NA, NL = len(AG), len(LG)
G = NA * NL
RLL = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])  # 局所水準の雑音の比 q²/σ²
RG_STK = np.r_[np.round(np.arange(0.0, 0.901, 0.1), 1), 0.95]
HAC_L = 4
BURN_U = 100
N_DRAW = 1000
MAX_SWEEP = 8                                  # 座標の降下の上限。8 周目でも点が変われば「未収束」（失敗）
F_WEAK = 10.0                                  # ICA の第 1 段の F がこれ未満なら「弱い IV」（失敗）
RANK_TOL = 1e-10                               # 射影の階数の判定（特異値 ≤ 最大の特異値 × RANK_TOL × max(行, 列) を 0 とみなす）
IVPOS_SHIFT = 4                                # C7：操作変数の前後 4 週のずれまで標本で直交させる
SCEN = {
    "C0_none": dict(kind="none", rho=0.7, kappa=0.0, Z="pstar"),
    "C1_lvl_hi": dict(kind="lvl", rho=0.9, kappa=0.35, Z="pstar"),
    "C2_lvl_lo": dict(kind="lvl", rho=0.3, kappa=0.35, Z="pstar"),
    "C3_inn": dict(kind="inn", rho=0.7, kappa=0.5, Z="pstar"),
    "C4_common": dict(kind="common", rho=0.7, kappa=0.35, Z="pstar"),
    "C5_linz": dict(kind="lvl", rho=0.7, kappa=0.35, Z="raw"),        # 線形の条件つき需要の場面
    "C6_contemp": dict(kind="contemp", rho=0.7, kappa=0.35, Z="pstar"),  # 陽性の対照（コピュラ型）：同時点の P* だけに依存
    "C7_ivpos": dict(kind="ivpos", rho=0.7, kappa=0.35, Z="pstar"),      # 陽性の対照（IV 型）：真の格子の多項式の操作変数と標本で直交
}
COP = ["C1_lvl_hi", "C2_lvl_lo", "C3_inn", "C4_common"]
MAIN = ["C0_none"] + COP
METHODS = ["NONE", "PROD_SEL", "PROD_ALL", "PG_PORT", "2SCOPE_PORT", "STK_OWN", "ICA3_IVPOLY", "ICA4_IVPOLY", "TS", "ORC_U"]
FIT = "results/book_mmm_kf_kflogcg"
OUT = "results/semisynth_compare"
QUAR = f"{OUT}/_quarantine_smoke"


def config_hash():
    """設定と、このファイルの中身のハッシュ。結果の置き場の名前に使い、既存の結果の再利用はハッシュと R が一致するときだけ"""
    cfg = dict(SEED=SEED, PI_U=PI_U, AG=AG.tolist(), LG=LG.tolist(), RLL=RLL.tolist(), RG_STK=RG_STK.tolist(), HAC_L=HAC_L,
               BURN_U=BURN_U, N_DRAW=N_DRAW, MAX_SWEEP=MAX_SWEEP, F_WEAK=F_WEAK, RANK_TOL=RANK_TOL, IVPOS_SHIFT=IVPOS_SHIFT,
               SCEN=SCEN, METHODS=METHODS, KAPPA_SHRINK=0.9)
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    h.update(open(__file__, "rb").read())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- 部品
def tr_norm(x, tr):
    """src/copula_C_lag.py の tr_norm の写し（あのファイルは import すると本番の C を書き出すので import しない）"""
    xt = np.sort(x[tr]); n = len(xt)
    r = np.searchsorted(xt, x, side="right") / n
    r = np.where(x >= xt.max(), n / (n + 1), r); r = np.where(r <= 0, 1 / (n + 1), r)
    return stats.norm.ppf(r)


def W_of(dates, t, ev):
    """src/copula_C_lag.py の W_of と同じ列（sin1, cos1, sin2, cos2, t, event_bf, event_xmas）"""
    doy = dates.dt.dayofyear.to_numpy(); cols = []
    for k in (1, 2):
        cols += [np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)]
    return np.column_stack(cols + [t.astype(float), ev[:, 0], ev[:, 1]])


def first_stage(P, Wm, lag):
    """本番の C（lag=True。src/copula_C_lag.py の build の全期間の版）と 2sCOPE の移植版（lag=False）の補正項"""
    n = len(P); tr = np.ones(n, bool)
    Wd = Wm - Wm.mean(0); Wd = Wd[:, Wd.std(0) > 0]
    Ws = np.column_stack([tr_norm(Wd[:, i], tr) for i in range(Wd.shape[1])])
    Ps = tr_norm(P - P.mean(), tr)
    cols = [np.ones(n), Ws]
    fit = tr.copy()
    if lag:
        cols.append(np.r_[Ps[0], Ps[:-1]]); fit[0] = False
    X1 = np.column_stack(cols)
    b = np.linalg.lstsq(X1[fit], Ps[fit], rcond=None)[0]
    return Ps - X1 @ b


def adstock_cols(xl):
    w = AG[:, None] ** np.arange(L_MAX)[None, :]; w = w / w.sum(1, keepdims=True)
    return xl @ w.T


def H_grid(xl):
    A = adstock_cols(xl)
    return np.tanh(LG[None, None, :] * A[:, :, None] / 2).reshape(len(xl), G)   # 列の順は α × λ


def h_true(xl, a, lam):
    w = a ** np.arange(L_MAX); w = w / w.sum()
    return np.tanh(lam * (xl @ w) / 2)


def stock(c, r):
    return lfilter([1.0], [1.0, -r], c, axis=0)


def ar_unit(w, rho):
    """分散 1 の定常の AR(1)：v_0 = w_0、v_t = ρv_{t−1} + √(1 − ρ²) w_t"""
    return np.r_[w[0], lfilter([np.sqrt(1 - rho ** 2)], [1.0, -rho], w[1:], zi=[rho * w[0]])[0]]


def basis(Z):
    """階数を判定する射影の基底（SVD）。返り値：直交の基底と、階数が落ちたか"""
    if Z is None or Z.shape[1] == 0:
        return np.zeros((0 if Z is None else Z.shape[0], 0)), False
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    k = s > s[0] * RANK_TOL * max(Z.shape)
    return U[:, k], bool(k.sum() < Z.shape[1])


_WH = {}


def whiteners(n):
    if n not in _WH:
        out = []
        for r in RLL:
            S = (r + 2) * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1); Lc = np.linalg.cholesky(S)
            out.append((np.linalg.inv(Lc), 2 * np.log(np.diag(Lc)).sum()))
        _WH[n] = out
    return _WH[n]


def hac_bartlett(u, L=HAC_L):
    S = u.T @ u
    for l in range(1, L + 1):
        g = u[l:].T @ u[:-l]; S += (1 - l / (L + 1)) * (g + g.T)
    return S


# ---------------------------------------------------------------- 実データの読み込みと真の母数
def load_brands():
    d = pd.read_csv("results/book_mmm_input.csv", parse_dates=["date_week"])
    steps = pd.read_csv("results/copula_guide_steps.csv").set_index(["sid", "media"])
    Cc = pd.read_csv("results/copula_guide_C_lag1.csv", parse_dates=["date_week"])
    Sdf = pd.read_csv("results/idinfo_stages_20261207/pairs.csv").set_index(["sid", "media"])
    out = []
    for bi, (sid, g) in enumerate(d.groupby("sid", sort=True)):
        g = g.reset_index(drop=True); T = len(g)
        z = np.load(f"{FIT}/{sid}.npz")
        ch = list(z["ch"]); M = len(ch); ymax = float(z["ymax"]); xmax = z["xmax"]
        raw = g[ch].to_numpy(float); X = raw / xmax[None, :]
        XL = [lag_stack(X[:, j]) for j in range(M)]
        inW = g.inW.to_numpy().astype(bool)
        FO = fourier(g.date_week); EV = g[["event_bf", "event_xmas"]].to_numpy(float)
        a = np.median(z["alpha"], 1); lam = np.median(z["lam"], 1); beta = np.median(z["beta"], 1)
        gev = np.median(z["gamma_event"][:2], 1); sigma = float(np.median(z["sigma"])); q = float(np.median(z["q"]))
        o = np.log(g.y.to_numpy() / ymax)
        media_eff = sum(beta[j] * h_true(XL[j], a[j], lam[j]) for j in range(M))
        cop = np.zeros(T)
        cm = list(z["cop_media"])
        if cm:
            Cg = g[["date_week"]].merge(Cc[Cc.sid == sid], on="date_week", how="left")
            gc = np.median(z["gamma_cop"], 1)
            cop = sum(gc[i] * Cg[f"C_{m}"].to_numpy() for i, m in enumerate(cm))
        r = o - z["level_smooth"] - media_eff - EV @ gev - cop
        f = np.linalg.lstsq(np.column_stack([np.ones(T), FO]), r, rcond=None)[0][1:]
        Wm = W_of(g.date_week, g.t.to_numpy(), EV)
        Cprod = np.column_stack([first_stage(X[:, j], Wm, True) for j in range(M)])
        C2s = np.column_stack([first_stage(X[:, j], Wm, False) for j in range(M)])
        Pst = np.column_stack([tr_norm(X[:, j] - X[:, j].mean(), np.ones(T, bool)) for j in range(M)])
        ident = np.array([bool(steps.loc[(sid, m), "identified"]) if (sid, m) in steps.index else False for m in ch])
        S = np.array([float(Sdf.loc[(sid, m), "s6abs"]) if (sid, m) in Sdf.index else np.nan for m in ch])
        out.append(dict(bi=bi, sid=sid, T=T, ch=ch, M=M, ymax=ymax, raw=raw, X=X, XL=XL, inW=inW, FO=FO, EV=EV,
                        a=a, lam=lam, beta=beta, gev=gev, f=f, sigma=sigma, q=q, level0=float(z["level_smooth"][0]),
                        Cprod=Cprod, C2s=C2s, Pst=Pst, ident=ident, S=S))
    return out


# ---------------------------------------------------------------- 交絡（逆向きの作り方）
def lowtri_ar(phi, N):
    i = np.arange(N); D = i[:, None] - i[None, :]
    return np.where(D >= 0, phi ** np.maximum(D, 0), 0.0)


KAPPA_SHRINK = 0.9                             # v2.1：狙いの κ を作れない組では、κ を作れる上限の 0.9 倍にする


def kappa_max(kind, phi, rho):
    """Var(Z) = 1 のまま作れる κ の上限。水準：c²varG < 1 から κ < 1/((1 − φρ)√varG)。革新：κ < 1"""
    if kind == "inn":
        return 1.0
    varG = (1 + phi * rho) / ((1 - phi ** 2) * (1 - phi * rho))
    return 1.0 / ((1 - phi * rho) * np.sqrt(varG))


def kappa_use(kind, phi, rho, kappa):
    km = kappa_max(kind, phi, rho)
    return (kappa, km, False) if kappa < km else (KAPPA_SHRINK * km, km, True)


def coef_cs(kind, phi, rho, kappa):
    if kind == "inn":
        c = kappa * np.sqrt(1 - phi ** 2); s2 = 1 - phi ** 2 - c ** 2
    else:
        c = kappa * (1 - phi * rho); varG = (1 + phi * rho) / ((1 - phi ** 2) * (1 - phi * rho))
        s2 = (1 - c ** 2 * varG) * (1 - phi ** 2)
    assert s2 > 0, (kind, phi, rho, kappa)
    return c, np.sqrt(s2)


def shift(v, s):
    out = np.zeros_like(v)
    if s > 0:
        out[s:] = v[:-s]
    elif s < 0:
        out[:s] = v[-s:]
    else:
        out[:] = v
    return out


def ivpos_dir(bd, j):
    """C7 の交絡の向き：真の格子の H を中心化し、[1, 季節・祝日, 多項式の操作変数（h = 3・4）とその前後 IVPOS_SHIFT 週のずれ] に
    回帰した残差を標準化したもの。真の格子の点の操作変数と、その近くのずれとは標本で直交する（白色化の後の直交は近似）"""
    Ht = h_true(bd["XL"][j], bd["a"][j], bd["lam"][j]); Hc = Ht - Ht.mean()
    z3 = Hc ** 2 - (Hc ** 2).mean(); z4 = Hc ** 3 - 3 * Hc.var() * Hc
    cols = [np.ones(bd["T"]), bd["FO"], bd["EV"]] + [shift(z, s) for z in (z3, z4) for s in range(-IVPOS_SHIFT, IVPOS_SHIFT + 1)]
    X = np.column_stack(cols); r = Hc - X @ np.linalg.lstsq(X, Hc, rcond=None)[0]
    return r / r.std() if r.std() > 0 else r


def conf_setup(bd, sc):
    """場面 sc の U の作り方。gp：ガウス過程の条件づけ（U｜Z の全系列。媒体ごと per か共通 common）、lin：決まった向き × κ ＋ 独立の AR(1)"""
    p = SCEN[sc]; T, M = bd["T"], bd["M"]; N = T + BURN_U; rho = p["rho"]; sl = slice(BURN_U, None)
    sU2 = PI_U * bd["sigma"] ** 2
    Zs = bd["Pst"] if p["Z"] == "pstar" else (bd["X"] - bd["X"].mean(0)) / bd["X"].std(0)
    Lr = lowtri_ar(rho, N)
    if p["kind"] == "none":
        return dict(kind="lin", det=np.zeros((T, M)), scale=np.sqrt(sU2), common=True, rho=rho, Z=Zs, kappa=np.zeros(M))
    if p["kind"] in ("contemp", "ivpos"):
        sUm = np.sqrt(sU2 / M)
        D = Zs / Zs.std(0) if p["kind"] == "contemp" else np.column_stack([ivpos_dir(bd, j) for j in range(M)])
        return dict(kind="lin", det=sUm * p["kappa"] * D, scale=sUm * np.sqrt(1 - p["kappa"] ** 2), common=False, rho=rho, Z=Zs,
                    kappa=np.full(M, p["kappa"]))
    phis = [float(np.clip(np.corrcoef(Zs[1:, j], Zs[:-1, j])[0, 1], 0.0, 0.95)) for j in range(M)]
    if p["kind"] == "common":
        s_eta2 = sU2 * (1 - rho ** 2); CUU = s_eta2 * Lr @ Lr.T; CGG = CUU / sU2
        kus = [kappa_use("lvl", ph, rho, p["kappa"])[0] for ph in phis]
        Ls = [lowtri_ar(ph, N) for ph in phis]; cs = [coef_cs("lvl", ph, rho, ku) for ph, ku in zip(phis, kus)]
        CZZ = np.zeros((M * T, M * T)); CUZ = np.zeros((T, M * T))
        for m in range(M):
            for k in range(M):
                blk = cs[m][0] * cs[k][0] * Ls[m] @ CGG @ Ls[k].T
                if m == k:
                    blk = blk + cs[m][1] ** 2 * Ls[m] @ Ls[m].T
                CZZ[m * T:(m + 1) * T, k * T:(k + 1) * T] = blk[sl, sl]
            CUZ[:, m * T:(m + 1) * T] = (cs[m][0] / np.sqrt(sU2) * CUU @ Ls[m].T)[sl, sl]
        CUU = CUU[sl, sl]
        A = np.linalg.solve(CZZ + 1e-10 * np.eye(M * T), CUZ.T).T
        Cc = CUU - A @ CUZ.T; Cc = (Cc + Cc.T) / 2
        return dict(kind="gp_common", A=A, L=np.linalg.cholesky(Cc + 1e-10 * np.eye(T)), Zv=Zs.T.reshape(-1), Z=Zs, kappa=np.array(kus))
    sUm2 = sU2 / M; s_eta = np.sqrt(sUm2 * (1 - rho ** 2))
    CUU = s_eta ** 2 * Lr @ Lr.T
    As, Lcs, kus = [], [], []
    for m in range(M):
        ku = kappa_use(p["kind"], phis[m], rho, p["kappa"])[0]; kus.append(ku)
        Lp = lowtri_ar(phis[m], N); c, s = coef_cs(p["kind"], phis[m], rho, ku)
        if p["kind"] == "inn":
            CZZ = (c ** 2 + s ** 2) * Lp @ Lp.T; CUZ = c * s_eta * Lr @ Lp.T
        else:
            CGG = CUU / sUm2; CZZ = Lp @ (c ** 2 * CGG + s ** 2 * np.eye(N)) @ Lp.T; CUZ = c / np.sqrt(sUm2) * CUU @ Lp.T
        CZZ, CUZ, Cu = CZZ[sl, sl], CUZ[sl, sl], CUU[sl, sl]
        A = np.linalg.solve(CZZ + 1e-10 * np.eye(T), CUZ.T).T
        Cc = Cu - A @ CUZ.T; Cc = (Cc + Cc.T) / 2
        As.append(A); Lcs.append(np.linalg.cholesky(Cc + 1e-10 * np.eye(T)))
    return dict(kind="gp_per", A=As, L=Lcs, Z=Zs, kappa=np.array(kus))


def draw_U(cs, w):
    """w: (M + 1, T) の標準正規（媒体ごと M 行 ＋ 共通 1 行。場面に依らない）。返り値：U (T,) と媒体ごとの U_m（無ければ None）"""
    if cs["kind"] == "gp_common":
        return cs["A"] @ cs["Zv"] + cs["L"] @ w[-1], None
    if cs["kind"] == "gp_per":
        Um = np.column_stack([cs["A"][m] @ cs["Z"][:, m] + cs["L"][m] @ w[m] for m in range(len(cs["A"]))])
        return Um.sum(1), Um
    if cs["common"]:
        return cs["scale"] * ar_unit(w[-1], cs["rho"]), None
    M = cs["det"].shape[1]
    Um = cs["det"] + cs["scale"] * np.column_stack([ar_unit(w[m], cs["rho"]) for m in range(M)])
    return Um.sum(1), Um


# ---------------------------------------------------------------- ブランドごとの前計算
def precompute(bd):
    T, M = bd["T"], bd["M"]; n = T - 1; Wl = whiteners(n)
    Hg = [H_grid(bd["XL"][j]) for j in range(M)]
    DH, den, dh_true = [], [], []
    for j in range(M):
        x = bd["X"][:, j]; x1 = np.where(bd["inW"], x * 1.01, x); xl1 = lag_stack(x1)
        DH.append(H_grid(xl1) - Hg[j]); den.append(0.01 * bd["raw"][bd["inW"], j].sum())
        dh_true.append(h_true(xl1, bd["a"][j], bd["lam"][j]) - h_true(bd["XL"][j], bd["a"][j], bd["lam"][j]))
    d = lambda v: np.diff(v, axis=0)
    F = np.column_stack([bd["FO"], bd["EV"]])
    WF = [Wi @ d(F) for Wi, _ in Wl]; LD = [ld for _, ld in Wl]
    WH = [[Wi @ d(Hg[j]) for Wi, _ in Wl] for j in range(M)]
    ext = {}
    for nm, Cm in (("PROD", bd["Cprod"]), ("2SCOPE", bd["C2s"]), ("PG", bd["Pst"])):
        ext[nm] = [Wi @ d(Cm) for Wi, _ in Wl]
    ext["STK"] = {r: [Wi @ d(stock(bd["Cprod"], r)) for Wi, _ in Wl] for r in RG_STK}
    return dict(n=n, Wl=Wl, Hg=Hg, DH=DH, den=np.array(den), dh_true=dh_true, WF=WF, LD=LD, WH=WH, ext=ext)


# ---------------------------------------------------------------- 推定
def _profile(wy, WHm, Z):
    Q, _ = basis(Z); ry = wy - Q @ (Q.T @ wy); RH = WHm - Q @ (Q.T @ WHm)
    sxx = np.einsum("ij,ij->j", RH, RH); sxx = np.where(sxx > 1e-14, sxx, np.nan)
    sxy = RH.T @ ry; b = sxy / sxx; ssr = ry @ ry - b * sxy
    return ssr, b, ry, RH, sxx


def _crit(n, ssr, ld):
    c = n * np.log(np.where(ssr > 0, ssr, np.nan)) + ld
    return np.where(np.isnan(c), np.inf, c)


def _zmat(pc, j, m_ex, g, ext):
    cols = [pc["WF"][j]] + [pc["WH"][k][j][:, [g[k]]] for k in range(len(g)) if k != m_ex]
    if ext is not None:
        cols.append(ext[j])
    return np.column_stack(cols)


def fit_cd(pc, WY, ext, g0, fixed=False):
    """座標ごとの降下（最大 MAX_SWEEP 周）。ext：補正の列（j ごとの白色化済みの行列）か None。fixed=True なら格子の点 g0 に固定して r だけ選ぶ。
    返り値：g, j*, 基準, 媒体ごとの列の (基準, β, 分散)、選んだ点の全体の回帰の係数と HAC の SE、未収束・階数落ちの印"""
    M = len(g0); g = np.array(g0, int); n = pc["n"]; J = len(RLL); nonconv = False
    if not fixed:
        for sweep in range(MAX_SWEEP):
            changed = False
            for m in range(M):
                cm = np.full(G, np.inf)
                for j in range(J):
                    cm = np.minimum(cm, _crit(n, _profile(WY[j], pc["WH"][m][j], _zmat(pc, j, m, g, ext))[0], pc["LD"][j]))
                gm = int(np.argmin(cm))
                if gm != g[m]:
                    g[m] = gm; changed = True
            if not changed:
                break
        else:
            nonconv = True
    per = []
    for m in range(M):
        cm = np.full(G, np.inf); bm = np.zeros(G); vm = np.full(G, np.nan)
        for j in range(J):
            ssr, b, ry, RH, sxx = _profile(WY[j], pc["WH"][m][j], _zmat(pc, j, m, g, ext))
            c = _crit(n, ssr, pc["LD"][j]); up = c < cm
            if up.any():
                e = ry[:, None] - RH * b[None, :]; u = RH * e
                lrv = (u * u).sum(0)
                for l in range(1, HAC_L + 1):
                    lrv += 2 * (1 - l / (HAC_L + 1)) * (u[l:] * u[:-l]).sum(0)
                v = np.maximum(lrv, 1e-300) / sxx ** 2
                cm[up] = c[up]; bm[up] = b[up]; vm[up] = v[up]
        per.append((cm, bm, vm))
    cj = [_crit(n, _profile(WY[j], pc["WH"][0][j][:, [g[0]]], _zmat(pc, j, 0, g, ext))[0], pc["LD"][j])[0] for j in range(J)]
    js = int(np.argmin(cj))
    X = np.column_stack([pc["WF"][js]] + [pc["WH"][k][js][:, [g[k]]] for k in range(M)] + ([ext[js]] if ext is not None else []))
    _, rankdef = basis(X)
    coef, *_ = np.linalg.lstsq(X, WY[js], rcond=None); e = WY[js] - X @ coef
    XtXi = np.linalg.pinv(X.T @ X); V = XtXi @ hac_bartlett(X * e[:, None]) @ XtXi
    k0 = pc["WF"][js].shape[1]
    return dict(g=g, j=js, crit=per[0][0][g[0]], per=per, gamma=coef[k0 + M:], gamma_se=np.sqrt(np.maximum(np.diag(V)[k0 + M:], 0)),
                fixed=fixed, nonconv=nonconv, rankdef=rankdef)


def fit_iv(pc, WY, g, js, h):
    """多項式の IV による ICA の近似（h = 3・4）：格子の点 g と r（js）を NONE の点に固定し、各媒体の H を内生、H の多項式を操作変数にした
    2 段の最小二乗（白色化した空間で）。弱い IV：各内生変数について、除外した操作変数の結合の第 1 段の F（簡易）の最小 < F_WEAK"""
    M = len(g); Wi = pc["Wl"][js][0]; n = pc["n"]
    Xe = np.column_stack([pc["WH"][k][js][:, g[k]] for k in range(M)])
    inst = []
    for k in range(M):
        Hc = pc["Hg"][k][:, g[k]]; Hc = Hc - Hc.mean()
        zk = Hc ** 2 - (Hc ** 2).mean() if h == 3 else Hc ** 3 - 3 * Hc.var() * Hc
        inst.append(Wi @ np.diff(zk))
    W = pc["WF"][js]; Zi = np.column_stack([W] + inst); X = np.column_stack([W, Xe])
    Qz, rdz = basis(Zi); Qw, _ = basis(W)
    Fs = []
    for k in range(M):
        x = Xe[:, k]; ssr_u = ((x - Qz @ (Qz.T @ x)) ** 2).sum(); ssr_r = ((x - Qw @ (Qw.T @ x)) ** 2).sum()
        q = Qz.shape[1] - Qw.shape[1]; p_ = Qz.shape[1]
        Fs.append(((ssr_r - ssr_u) / max(q, 1)) / (ssr_u / max(n - p_, 1)) if ssr_u > 0 and q > 0 else 0.0)
    Xh = Qz @ (Qz.T @ X); _, rdx = basis(Xh)
    coef = np.linalg.lstsq(Xh, WY[js], rcond=None)[0]; e = WY[js] - X @ coef
    XtXi = np.linalg.pinv(Xh.T @ Xh); V = XtXi @ hac_bartlett(Xh * e[:, None]) @ XtXi
    k0 = W.shape[1]
    return coef[k0:], np.sqrt(np.maximum(np.diag(V)[k0:], 0)), np.array(Fs), bool(rdz or rdx)


# ---------------------------------------------------------------- mROAS
def mroas_point(E, dh, b, den):
    return float((E * np.expm1(b * dh)).sum() / den)


def mroas_ci(E, DH, den, per_m, g_m, rng, fixed, b=None, se=None):
    """区間（近似、N_DRAW 本）：格子の重み × β̂ の正規の混合。fixed（M6〜M8）は β̂ の正規だけ（格子の不確かさを含まない）。
    mROAS は β について 1 次で近似（exp(bΔh) − 1 ≈ bΔh）。M1 の選択と STK_OWN の ρ の選択の不確かさは、どの区間にも入らない"""
    u = (E @ DH) / den
    if fixed:
        draws = (b + se * rng.standard_normal(N_DRAW)) * u[g_m]
    else:
        cm, bm, vm = per_m
        w = np.exp(-(cm - cm.min()) / 2); w = np.where(np.isfinite(w) & np.isfinite(vm), w, 0); w /= w.sum()
        gi = rng.choice(G, size=N_DRAW, p=w)
        draws = (bm[gi] + np.sqrt(vm[gi]) * rng.standard_normal(N_DRAW)) * u[gi]
    return np.quantile(draws, [0.05, 0.95])


# ---------------------------------------------------------------- 1 回
def one(bd, pc, cs, sc, r):
    T, M = bd["T"], bd["M"]
    rng = np.random.default_rng([SEED, bd["bi"], r])
    z_mu = rng.standard_normal(T); z_eps = rng.standard_normal(T); w = rng.standard_normal((M + 1, T))
    rng_ci = np.random.default_rng([SEED, bd["bi"], r, 7])
    U, Um = draw_U(cs, w)
    mu = bd["level0"] + bd["q"] * np.cumsum(np.r_[0.0, z_mu[1:]])
    eps = np.sqrt((1 - PI_U) * bd["sigma"] ** 2) * z_eps
    hs = np.column_stack([h_true(bd["XL"][j], bd["a"][j], bd["lam"][j]) for j in range(M)])
    o = mu + bd["FO"] @ bd["f"] + bd["EV"] @ bd["gev"] + hs @ bd["beta"] + U + eps
    y = bd["ymax"] * np.exp(o)
    E = bd["ymax"] * np.exp(o - eps + (1 - PI_U) * bd["sigma"] ** 2 / 2)     # 真の土台（主の物差しだけに使う。推定の手順には渡さない）
    m_true = np.array([mroas_point(E, pc["dh_true"][j], bd["beta"][j], pc["den"][j]) for j in range(M)])
    Zs = cs["Z"]
    cz = lambda a_, b_: np.corrcoef(a_, b_)[0, 1] if np.std(a_) > 0 and np.std(b_) > 0 else np.nan
    corr_tot = [cz(Zs[:, j], U) for j in range(M)]
    corr_own = [cz(Zs[:, j], Um[:, j]) if Um is not None else np.nan for j in range(M)]
    var_ratio = float(np.var(U) / (PI_U * bd["sigma"] ** 2))
    WY = [Wi @ np.diff(o) for Wi, _ in pc["Wl"]]
    g0 = np.full(M, int(np.argmin(np.abs(AG - 0.2))) * NL + int(np.argmin(np.abs(LG - 2.0))))
    res = {}
    res["NONE"] = fit_cd(pc, WY, None, g0)
    res["PROD_ALL"] = fit_cd(pc, WY, pc["ext"]["PROD"], g0)
    res["PG_PORT"] = fit_cd(pc, WY, pc["ext"]["PG"], g0)
    res["2SCOPE_PORT"] = fit_cd(pc, WY, pc["ext"]["2SCOPE"], g0)
    stk = [(fit_cd(pc, WY, pc["ext"]["STK"][rr], g0), rr) for rr in RG_STK]
    best = min(stk, key=lambda t: t[0]["crit"]); res["STK_OWN"] = best[0]; res["STK_OWN"]["rho"] = best[1]
    res["TS"] = fit_cd(pc, WY, pc["ext"]["PROD"], res["NONE"]["g"], fixed=True)
    WU = [Wi @ np.diff(U)[:, None] for Wi, _ in pc["Wl"]]
    res["ORC_U"] = fit_cd(pc, WY, WU, g0)
    # 本番の選び方：識別できる媒体に C → 手順 4（|γ̂| > 1.645·SE）と ICON（区間の幅の比 ≤ 6）で残す → 推定し直す。
    # ICON の区間は観測の売上 y を土台にする（真の土台 E は使わない。v2 の 1）
    idn = np.where(bd["ident"])[0]; kept = np.zeros(M, bool); sel_flags = [False, False]
    if len(idn):
        ex = [Wx[:, idn] for Wx in pc["ext"]["PROD"]]
        f1 = fit_cd(pc, WY, ex, g0); sel_flags = [f1["nonconv"], f1["rankdef"]]
        for i, m in enumerate(idn):
            sig = abs(f1["gamma"][i]) > 1.645 * f1["gamma_se"][i]
            rs = np.random.default_rng([SEED, bd["bi"], r, 11])
            lo1, hi1 = mroas_ci(y, pc["DH"][m], pc["den"][m], f1["per"][m], f1["g"][m], rs, False)
            rs = np.random.default_rng([SEED, bd["bi"], r, 11])
            lo0, hi0 = mroas_ci(y, pc["DH"][m], pc["den"][m], res["NONE"]["per"][m], res["NONE"]["g"][m], rs, False)
            kept[m] = sig and (hi1 - lo1) <= 6 * (hi0 - lo0)
        if kept[idn].all():
            res["PROD_SEL"] = f1
        elif kept.any():
            res["PROD_SEL"] = fit_cd(pc, WY, [Wx[:, kept] for Wx in pc["ext"]["PROD"]], g0)
        else:
            res["PROD_SEL"] = res["NONE"]
    else:
        res["PROD_SEL"] = res["NONE"]
    rows = []
    for meth in METHODS:
        weak = False; Fmin = np.nan
        if meth.startswith("ICA"):
            b, se, Fs, rd = fit_iv(pc, WY, res["NONE"]["g"], res["NONE"]["j"], 3 if meth.startswith("ICA3") else 4)
            f = res["NONE"]; fixed = True; nonconv = False; Fmin = float(Fs.min()); weak = Fmin < F_WEAK
        else:
            f = res[meth]; fixed = f["fixed"]; rd = f["rankdef"]; nonconv = f["nonconv"]
            if meth == "PROD_SEL":
                nonconv = nonconv or sel_flags[0]; rd = rd or sel_flags[1]
            b = np.array([f["per"][m][1][f["g"][m]] for m in range(M)])
            se = np.array([np.sqrt(f["per"][m][2][f["g"][m]]) for m in range(M)])
        for m in range(M):
            gm = f["g"][m]; dh = pc["DH"][m][:, gm]
            try:
                mh = mroas_point(E, dh, b[m], pc["den"][m]); mo = mroas_point(y, dh, b[m], pc["den"][m])
                lo, hi = mroas_ci(E, pc["DH"][m], pc["den"][m], f["per"][m], gm, rng_ci, fixed, b[m], se[m])
                nonfin = not np.isfinite([mh, mo, lo, hi]).all()
            except Exception:
                mh = mo = lo = hi = np.nan; nonfin = True
            gam = np.nan
            if meth in ("PROD_ALL", "PG_PORT", "2SCOPE_PORT", "STK_OWN", "TS"):
                gam = f["gamma"][m]
            elif meth == "PROD_SEL" and kept[m]:
                gam = f["gamma"][int(np.cumsum(kept)[m] - 1)]
            a_h, l_h = AG[gm // NL], LG[gm % NL]
            rows.append(dict(sid=bd["sid"], media=bd["ch"][m], rep=r, method=meth, m_true=m_true[m], m_hat=mh, m_hat_obs=mo,
                             lo=lo, hi=hi, alpha=a_h, lam=l_h, beta=b[m], gamma=gam,
                             kept=bool(kept[m]) if meth == "PROD_SEL" else np.nan, rho_stk=f.get("rho", np.nan), F_min=Fmin,
                             kappa_used=float(cs["kappa"][m]), corrZU_own=corr_own[m], corrZU_tot=corr_tot[m], var_ratio=var_ratio,
                             f_nonfinite=nonfin, f_nonconv=nonconv, f_rank=rd, f_weakiv=weak,
                             w_edge=bool(a_h == AG[-1] or l_h in (LG[0], LG[-1])),
                             fail=bool(nonfin or nonconv or rd or weak or not (m_true[m] > 0))))
    return rows


def run_task(args):
    bd, sc, R, outdir, h = args
    path = f"{outdir}/{sc}_{bd['sid']}.csv.gz"; meta = path + ".json"
    if os.path.exists(path):
        mt = json.load(open(meta)) if os.path.exists(meta) else {}
        if mt.get("hash") == h and mt.get("R") == R:
            return path, 0.0
        raise RuntimeError(f"既存の結果の設定が違う（ハッシュ・R）：{path}。消してから回し直す")
    t0 = time.time(); pc = precompute(bd); cs = conf_setup(bd, sc); rows = []
    for r in range(R):
        for row in one(bd, pc, cs, sc, r):
            row["scen"] = sc; rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")
    json.dump(dict(hash=h, R=R, sid=bd["sid"], scen=sc, seconds=time.time() - t0), open(meta, "w"))
    return path, time.time() - t0


def feasibility(B=None, path=f"{OUT}/feasibility.csv"):
    """推定の前の点検（v2.1）：全場面・全組で、狙いの κ を作れるか。作れない組は κ を上限の 0.9 倍にする（その値を記録）"""
    B = B or load_brands(); rows = []
    for sc, p in SCEN.items():
        for bd in B:
            Zs = bd["Pst"] if p["Z"] == "pstar" else (bd["X"] - bd["X"].mean(0)) / bd["X"].std(0)
            for j, m in enumerate(bd["ch"]):
                phi = float(np.clip(np.corrcoef(Zs[1:, j], Zs[:-1, j])[0, 1], 0.0, 0.95))
                if p["kind"] in ("lvl", "inn", "common"):
                    ku, km, red = kappa_use("inn" if p["kind"] == "inn" else "lvl", phi, p["rho"], p["kappa"])
                    coef_cs("inn" if p["kind"] == "inn" else "lvl", phi, p["rho"], ku)       # 作れることの確認（作れなければ止まる）
                else:
                    ku, km, red = p["kappa"], np.nan, False
                rows.append(dict(scen=sc, sid=bd["sid"], media=m, phi=phi, kappa_target=p["kappa"], kappa_max=km, kappa_used=ku, reduced=red))
    f = pd.DataFrame(rows); os.makedirs(os.path.dirname(path), exist_ok=True); f.to_csv(path, index=False)
    print("κ を下げた組：", f.reduced.sum(), f[f.reduced][["scen", "sid", "media", "phi", "kappa_max", "kappa_used"]].round(3).to_string(), sep="\n")
    return f


def run(R, nproc):
    h = config_hash(); outdir = f"{OUT}/parts_{h}"
    os.makedirs(outdir, exist_ok=True)
    B = load_brands(); feasibility(B, f"{outdir}/feasibility.csv")
    tasks = [(bd, sc, R, outdir, h) for bd in B for sc in SCEN]
    with Pool(nproc) as p:
        for path, sec in p.imap_unordered(run_task, tasks):
            print(path, f"{sec:.0f}s", flush=True)


# ---------------------------------------------------------------- 集計と事前の判定（登録の v2 の節）
def apply_failures(d):
    """失敗の扱い（v2）：NONE が失敗した反復は全方法で除く（共通の除外、数を報告）。ほかの方法が失敗した反復は、
    その反復の NONE の推定値と区間で置き換える（「失敗したら補正なしに戻す」手順として数える。除かない）"""
    key = ["scen", "sid", "media", "rep"]
    base = d[d.method == "NONE"][key + ["m_hat", "lo", "hi", "fail"]].rename(columns={"m_hat": "m0", "lo": "lo0", "hi": "hi0", "fail": "fail0"})
    x = d.merge(base, on=key, how="left")
    n_common = int(x[x.method == "NONE"].fail0.sum())
    x = x[~x.fail0.astype(bool)].copy()
    fb = x.fail.astype(bool) & (x.method != "NONE")
    x.loc[fb, "m_hat"] = x.loc[fb, "m0"]; x.loc[fb, "lo"] = x.loc[fb, "lo0"]; x.loc[fb, "hi"] = x.loc[fb, "hi0"]
    return x, n_common


def pair_metrics(x):
    x = x.assign(e=x.m_hat / x.m_true - 1, cov=((x.lo <= x.m_true) & (x.m_true <= x.hi)).astype(float))
    return x.groupby(["scen", "method", "sid", "media"]).agg(
        bias=("e", "mean"), rmse=("e", lambda s: np.sqrt((s ** 2).mean())), cov=("cov", "mean"), n=("e", "size"),
        fail=("fail", "mean"), edge=("w_edge", "mean")).reset_index()


def Q_table(pm, base="NONE"):
    b = pm[pm.method == base][["scen", "sid", "media", "rmse"]].rename(columns={"rmse": "rmse0"})
    x = pm.merge(b, on=["scen", "sid", "media"]); x["ratio"] = x.rmse / x.rmse0
    return x


def aggregates(x):
    """固定した報告の量：Q（組の比の中央値）、ブランド均等（ブランドの平均の log 比の中央値を exp）、上位の尾（組の比の 90% 点）、悪化した組の割合（比 > 1.10）"""
    g = x.groupby(["method", "scen"])
    Q = g.ratio.median().unstack()
    Qb = x.assign(l=np.log(x.ratio)).groupby(["method", "scen", "sid"]).l.mean().groupby(["method", "scen"]).median().pipe(np.exp).unstack()
    Q90 = g.ratio.quantile(0.9).unstack()
    Wr = g.ratio.apply(lambda s: (s > 1.10).mean()).unstack()
    return Q, Qb, Q90, Wr


def judge(pm, x_raw):
    x = Q_table(pm); xp = Q_table(pm, "PROD_SEL")
    Q, Qb, Q90, Wr = aggregates(x)
    B = pm.assign(ab=pm.bias.abs()).groupby(["method", "scen"]).ab.median().unstack()
    QP = xp.groupby(["method", "scen"]).ratio.median().unstack()
    COV = x_raw.assign(cov=((x_raw.lo <= x_raw.m_true) & (x_raw.m_true <= x_raw.hi)).astype(float)).groupby(["method", "scen"])["cov"].mean().unstack()
    FR = x_raw.groupby(["method", "scen"]).fail.mean().unstack()
    out = []
    for m in METHODS:
        if m in ("NONE", "ORC_U"):
            continue
        R0 = bool((FR.loc[m, MAIN + ["C5_linz"]] <= 0.05).all())
        R1 = bool(Q.loc[m, "C0_none"] <= 1.10)
        n90 = int((Q.loc[m, COP] <= 0.90).sum()); allok = bool((Q.loc[m, COP] <= 1.00).all())
        R2 = n90 >= 3 and allok; R2w = n90 >= 2 and allok
        R3 = int((B.loc[m, COP] <= 0.75 * B.loc["NONE", COP]).sum()) >= 3
        R4 = True if m == "PROD_SEL" else bool((QP.loc[m, MAIN] <= 1.00).all())
        R6 = bool(Q.loc[m, "C5_linz"] <= 1.20)
        verdict = "推奨" if all([R0, R1, R2, R3, R4, R6]) else ("条件つきの候補" if (R0 and R1 and R6 and R2w) else "不採用")
        ctrl = "C7_ivpos" if m.startswith("ICA") else "C6_contemp"
        out.append(dict(method=m, R0=R0, R1=R1, R2=R2, R3=R3, R4=R4, R6=R6, verdict=verdict,
                        mean_logQ_cop=float(np.log(Q.loc[m, COP]).mean()), ctrl=ctrl, ctrl_ok=bool(Q.loc[m, ctrl] <= 0.90)))
    return dict(Q=Q, Qb=Qb, Q90=Q90, worse=Wr, B=B, QP=QP, COV=COV, FR=FR, judge=pd.DataFrame(out))


def boot_Q(x, B=2000, seed=0):
    rng = np.random.default_rng(seed); out = []
    for (m, sc), g in x.groupby(["method", "scen"]):
        sids = g.sid.unique(); by = {s: g.ratio[g.sid == s].to_numpy() for s in sids}
        qs = [np.median(np.concatenate([by[s] for s in rng.choice(sids, len(sids))])) for _ in range(B)]
        out.append(dict(method=m, scen=sc, lo=np.quantile(qs, 0.05), hi=np.quantile(qs, 0.95)))
    return pd.DataFrame(out)


def s_describe(pm, S, B=2000, seed=0):
    """副の問い（v2）：設計の中での記述の関連だけ。Spearman(S, G) と、ブランドを単位にした復元抽出の 90% 区間。p 値・Holm は出さない"""
    x = Q_table(pm); x["G"] = -np.log(x.ratio); x = x.merge(S, on=["sid", "media"])
    rng = np.random.default_rng(seed); rows = []
    for m in ("PROD_ALL", "TS"):
        for sc in COP + ["C6_contemp", "C0_none"]:
            g = x[(x.method == m) & (x.scen == sc)]
            rho = stats.spearmanr(g.S, g.G)[0]; sids = g.sid.unique(); by = {s: g[g.sid == s] for s in sids}
            bs = [stats.spearmanr(*pd.concat([by[s] for s in rng.choice(sids, len(sids))])[["S", "G"]].to_numpy().T)[0] for _ in range(B)]
            rows.append(dict(method=m, scen=sc, rho=rho, lo90=np.nanquantile(bs, 0.05), hi90=np.nanquantile(bs, 0.95)))
    return pd.DataFrame(rows)


def summarize(indir=None, outdir=OUT, show=True):
    import glob
    indir = indir or f"{OUT}/parts_{config_hash()}"
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{indir}/*.csv.gz"))], ignore_index=True)
    x_raw, n_common = apply_failures(d)
    pm = pair_metrics(x_raw)
    J = judge(pm, x_raw); bq = boot_Q(Q_table(pm))
    S = pd.read_csv("results/idinfo_stages_20261207/pairs.csv")[["sid", "media", "s6abs"]].rename(columns={"s6abs": "S"})
    st = s_describe(pm, S)
    os.makedirs(outdir, exist_ok=True)
    pm.to_csv(f"{outdir}/pairs.csv", index=False)
    for k, v in J.items():
        v.to_csv(f"{outdir}/{k}.csv", index=(k != "judge"))
    bq.to_csv(f"{outdir}/Q_boot.csv", index=False); st.to_csv(f"{outdir}/s_describe.csv", index=False)
    # 補助（v2）：NONE が格子の端に張り付かなかった反復だけでの Q（端は失敗にしない。感度として報告）
    key = ["scen", "sid", "media", "rep"]
    ne = x_raw[(x_raw.method == "NONE") & ~x_raw.w_edge.astype(bool)][key]
    Q_ne = aggregates(Q_table(pair_metrics(x_raw.merge(ne, on=key))))[0]; Q_ne.to_csv(f"{outdir}/Q_noedge.csv")
    x_raw.groupby(["method", "scen"])[["f_nonfinite", "f_nonconv", "f_rank", "f_weakiv", "w_edge", "fail"]].mean().to_csv(f"{outdir}/fail_rates.csv")
    json.dump(dict(common_excluded=n_common, hash=config_hash()), open(f"{outdir}/meta.json", "w"))
    if show:
        pd.set_option("display.width", 250)
        print(J["Q"].round(3)); print(J["judge"]); print(st.round(3)); print("共通の除外", n_common)


# ---------------------------------------------------------------- 確認
def test():
    B = load_brands()
    Cc = pd.read_csv("results/copula_guide_C_lag1.csv", parse_dates=["date_week"])
    d = pd.read_csv("results/book_mmm_input.csv", parse_dates=["date_week"])
    mx = 0.0
    for bd in B:
        g = d[d.sid == bd["sid"]].reset_index(drop=True)
        Cg = g[["date_week"]].merge(Cc[Cc.sid == bd["sid"]], on="date_week", how="left")
        for j, m in enumerate(bd["ch"]):
            mx = max(mx, float(np.nanmax(np.abs(Cg[f"C_{m}"].to_numpy() - bd["Cprod"][:, j]))))
    print("本番の C の作り直し：最大の差", mx)
    bd = B[0]; pc = precompute(bd)
    x = bd["X"][:, 0]; x1 = np.where(bd["inW"], x * 1.01, x)
    print("W の外の広告費が同じ：", bool(np.all(x1[~bd["inW"]] == x[~bd["inW"]])), " W の前の週の Δh が 0：",
          bool(np.allclose(pc["dh_true"][0][:np.argmax(bd["inW"])], 0)))
    x0 = np.where(np.zeros_like(bd["inW"]), x * 1.01, x)
    print("W が空なら Δh = 0：", bool(np.allclose(h_true(lag_stack(x0), bd["a"][0], bd["lam"][0]) - h_true(bd["XL"][0], bd["a"][0], bd["lam"][0]), 0)))
    print("期間 W の広告費の合計が正の組：", sum(int((b["raw"][b["inW"]].sum(0) > 0).sum()) for b in B), "/", sum(b["M"] for b in B))
    v = ar_unit(np.random.default_rng(0).standard_normal(200000), 0.7); print("ar_unit の分散・1 次の自己相関", round(v.var(), 3), round(np.corrcoef(v[1:], v[:-1])[0, 1], 3))
    # C6 の E[U｜Z] が同時点の Z だけに依ることの確認（決まった部分 det が Z の同時点の 1 次式）
    cs = conf_setup(B[0], "C6_contemp"); Zs = cs["Z"]
    print("C6 の det が同時点の Z の 1 次式：", bool(np.allclose(cs["det"][:, 0], cs["det"][:, 0] @ Zs[:, 0] / (Zs[:, 0] @ Zs[:, 0]) * Zs[:, 0])))
    print("組の数", sum(b["M"] for b in B), "ブランド", len(B), "識別できる", int(sum(b["ident"].sum() for b in B)), "設定のハッシュ", config_hash())


def smoke():
    """3 ブランド（媒体 1・2・4 以上）× 8 場面 × 2 回。失敗の数・時間・操作の確認だけを出す。推定の誤差は表示しない。
    出力は隔離の場所に置き、sha256 と閲覧の記録（access_log.txt）を残す"""
    B = load_brands()
    pick = [next(b for b in B if c(b)) for c in (lambda b: b["M"] == 1, lambda b: b["M"] == 2, lambda b: b["M"] >= 4)]
    rows = []; tim = []
    for bd in pick:
        pc = precompute(bd)
        for sc in SCEN:
            cs = conf_setup(bd, sc)
            for r in range(2):
                t2 = time.time(); rr = one(bd, pc, cs, sc, r); tim.append(dict(M=bd["M"], T=bd["T"], scen=sc, sec=time.time() - t2))
                for x in rr:
                    x["scen"] = sc; rows.append(x)
    d = pd.DataFrame(rows); tm = pd.DataFrame(tim)
    os.makedirs(QUAR, exist_ok=True)
    path = f"{QUAR}/reps_smoke_v2_{config_hash()}.csv.gz"; d.to_csv(path, index=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    with open(f"{QUAR}/access_log.txt", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} 書き出し {os.path.basename(path)} sha256={sha}。表示したのは失敗の数・時間・操作の確認だけ（誤差の列は表示していない）\n")
    flags = ["f_nonfinite", "f_nonconv", "f_rank", "f_weakiv", "w_edge", "fail"]
    print("失敗の印の数：方法ごと（行は媒体 × 反復）"); print(d.groupby("method")[flags].sum().to_string())
    print("1 回の秒：媒体の数ごと"); print(tm.groupby(["M", "T"]).sec.agg(["mean", "max"]).round(2).to_string())
    print("操作の確認（NONE の行、場面ごとの平均）"); print(d[d.method == "NONE"].groupby("scen")[["corrZU_own", "corrZU_tot", "var_ratio"]].mean().round(3).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "test":
        test()
    elif cmd == "feasibility":
        feasibility()
    elif cmd == "smoke":
        smoke()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 500, int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif cmd == "summarize":
        summarize()
