"""本番のベイズ MMM（K2）で、半人工データの陽性の対照 C6 と需要の持続 C1 を推定し直す（2026-12-07）。査読の反論 OBJ-03 への計算。
事前の登録は docs/design/mcmc_posctrl_prereg_20261207.md（v1.1 は 13 節。結果を見る前の修正）。既存のファイルは変えずに import する。
- データ：src/breakeven_T.py の DGP（伸ばした広告費の先頭 T 週・緩い減衰の局所水準・C6/C1 の交絡）を、同じ乱数の種
  [20261208, ブランドの番号, 反復] でそのまま作る。よって反復 r のデータは、格子の実験（results/breakeven_T_20261207/parts_1c7cb7ed8fdf/）の
  反復 r のデータと同じで、格子の推定と MCMC の推定を同じデータの上で対にして比べられる（test で m_true の一致を確かめる）。
- 推定：src/book_mmm_kf_fit.py の fit_one と同じモデル（局所水準のカルマンフィルタ・対数の形・α ~ Beta(1,3)・λ ~ Gamma(3,1)・β ~ HalfNormal・
  祝日 N(0,0.5)・季節 Laplace(0,0.3)・σ ~ HalfNormal(2)・q ~ HalfNormal(0.03)・補正項 γᶜ ~ N(0,0.5)）、同じサンプラーの設定
  （4 鎖 × 調整 1000 ＋ 標本 1000、target_accept 0.95、random_seed 1）。fit_one は実データの CSV を読むので、モデルの部分を写した
  fit_k2 を使い、test で実データ 1 社の本番の事後の標本と一致することを確かめる。
- 方法：NONE（kflog）、CALL（識別できる媒体の本番の C を全部。PROD_SEL の途中）、PROD_SEL（本番の手順 4・ICON で残した C で推定し直す＝kflogcg）、
  PG（今週の P* を全媒体の補正項に入れる。PG_PORT を本番の枠に入れた版）、ORC_U（参考。真の U を標準化して入れる）。
v1.1：損益分岐の主の 24 組すべて × T = 129、C6 は 12 回・C1 は 8 回。T = 520 は別の登録に分ける。
使い方（リポジトリの根で）：
  .venv_mmm15/bin/python src/mcmc_posctrl.py pairs
  OMP_NUM_THREADS=1 .venv_mmm15/bin/python src/mcmc_posctrl.py test     （データの一致・本番の実装との一致。推定の誤差は出さない）
  OMP_NUM_THREADS=1 .venv_mmm15/bin/python src/mcmc_posctrl.py smoke    （時間と収束の印の数だけ。誤差は出さない。出力は書かない）
  OMP_NUM_THREADS=1 .venv_mmm15/bin/python src/mcmc_posctrl.py run [C6 の反復 12] [C1 の反復 8] [並列 6]
  .venv_mmm15/bin/python src/mcmc_posctrl.py summarize
"""
import glob
import hashlib
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.signal import lfilter

sys.path.insert(0, os.path.dirname(__file__))
import breakeven_T as BK  # noqa: E402
import semisynth_compare as SC  # noqa: E402
from book_mmm_dyn_fit import L_MAX, effect_np, lag_stack  # noqa: E402
from book_mmm_kf_fit import CFG as KCFG, kalman_np  # noqa: E402

# v1.1（2026-12-07、結果を見る前の修正。登録 13 節）：損益分岐の主の 24 組すべて × T = 129 だけ。T = 520 は別の登録に分ける
SCENS = ["C6_contemp", "C1_lvl_hi"]
T_LIST = [129]
R_DEFAULT = {"C6_contemp": 12, "C1_lvl_hi": 8}   # 場面ごとの反復の数（登録 13 節：6 並列で約 4 時間）
ORC_T = [129]                                    # ORC_U は区間の較正の確認用
EVAL = ["NONE", "PROD_SEL", "PG"]                 # 判定に使う方法（収束の共通の除外もこの 3 つで見る）
JUDGE = [("C6_contemp", "PG"), ("C6_contemp", "PROD_SEL"), ("C1_lvl_hi", "PG"), ("C1_lvl_hi", "PROD_SEL")]
NONCONV_MAX = 0.20                               # 収束の基準を満たさない推定の割合がこれを超えたら「収束で判定できない」
VARIANT_NONE, VARIANT_COP = "kflog", "kflogcg"   # 事前分布の設定（configs/base_improve.yaml の「カルマン」）
SAMPLER = dict(draws=1000, tune=1000, chains=4, cores=1, target_accept=0.95, random_seed=1)   # 本番と同じ
KEEP_EVERY = 10                                  # 本番と同じ：観測の土台の mROAS は標本を 10 個おきに
ICON_MAX = 6.0                                   # 本番の境界条件 1
CONV = dict(rhat=1.05, ess=400, div=40)          # 収束の基準（登録 6 節）
GRID_PARTS = "results/breakeven_T_20261207/parts_1c7cb7ed8fdf"
OUT = os.environ.get("MPC_OUT", "results/mcmc_posctrl_20261207")
OUTLIER_SID = "ee22438999b2971f51724267f9db53e1"   # 格子の実験で d_r を支配した組（点検者の指摘）。感度の分析で除く


def config_hash():
    cfg = dict(version="1.1", SCENS=SCENS, T_LIST=T_LIST, ORC_T=ORC_T, EVAL=EVAL, JUDGE=JUDGE, NONCONV_MAX=NONCONV_MAX, VARIANT_NONE=VARIANT_NONE, VARIANT_COP=VARIANT_COP,
               SAMPLER=SAMPLER, KEEP_EVERY=KEEP_EVERY, ICON_MAX=ICON_MAX, CONV=CONV, base=BK.config_hash(),
               kcfg={k: KCFG[k] for k in (VARIANT_NONE, VARIANT_COP)})
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode())
    h.update(open(__file__, "rb").read())
    h.update(open(os.path.join(os.path.dirname(__file__), "book_mmm_kf_fit.py"), "rb").read())
    return h.hexdigest()[:12]


def pick():
    """損益分岐の登録の主の 24 組（BK.pick_pairs、結果を見る前に固定）。v1 の「層ごとに先頭 2 組」は v1.1 で 24 組すべてに変えた"""
    return BK.pick_pairs().reset_index(drop=True)


# ---------------------------------------------------------------- データ（BK.one_T の生成の部分と同じ式・同じ乱数）
def gen(b, cs, r):
    T, M = b["T"], b["M"]
    rng = np.random.default_rng([BK.SEED, b["bi"], r])
    z_mu = rng.standard_normal(BK.TMAX)[:T]; z_eps = rng.standard_normal(BK.TMAX)[:T]; w = rng.standard_normal((M + 1, BK.TMAX))[:, :T]
    U, Um = SC.draw_U(cs, w)
    z_mu = z_mu.copy(); z_mu[0] = 0.0
    mu = b["level0"] + lfilter([1.0], [1.0, -BK.PHI_MU], b["q"] * z_mu)
    s2 = b["sigma"] ** 2
    eps = np.sqrt((1 - SC.PI_U) * s2) * z_eps
    hs = np.column_stack([SC.h_true(b["XL"][j], b["a"][j], b["lam"][j]) for j in range(M)])
    o = mu + b["FO"] @ b["f"] + b["EV"] @ b["gev"] + hs @ b["beta"] + U + eps
    y = b["ymax"] * np.exp(o)
    E = b["ymax"] * np.exp(o - eps + (1 - SC.PI_U) * s2 / 2)          # 真の土台（物差しだけに使う）
    m_true = []
    for j in range(M):
        x = b["X"][:, j]; x1 = np.where(b["inW"], x * 1.01, x)
        dh = SC.h_true(lag_stack(x1), b["a"][j], b["lam"][j]) - SC.h_true(b["XL"][j], b["a"][j], b["lam"][j])
        m_true.append(SC.mroas_point(E, dh, b["beta"][j], 0.01 * b["raw"][b["inW"], j].sum()))
    return dict(y=y, E=E, U=U, m_true=np.array(m_true))


# ---------------------------------------------------------------- 本番の推定（src/book_mmm_kf_fit.py の fit_one のモデルの部分の写し）
def fit_k2(y, raw, inW, EV0, FO, C=None, variant=VARIANT_NONE, E=None, sampler=None):
    """y: (T,) 売上、raw: (T, M) 広告費、EV0: (T, 2) 祝日、FO: (T, 4) 季節、C: (T, k) 補正項（None なら補正なし）。
    本番どおり、売上は推定の週の最大値で、広告費は媒体ごとの最大値で割る。返り値：事後の標本と mROAS（真の土台 E と、本番の観測の土台）"""
    import arviz as az
    import pymc as pm
    import pytensor
    import pytensor.tensor as pt
    t0 = time.time(); cfg = KCFG[variant]
    T, M = raw.shape
    ymax = np.abs(y).max(); o = np.log(y / ymax)
    xmax = np.abs(raw).max(0); X = raw / xmax[None, :]
    XL = np.stack([lag_stack(X[:, j]) for j in range(M)])
    ncop = 0 if C is None else C.shape[1]
    EV = EV0 if C is None else np.column_stack([EV0, C])
    share = raw.sum(0) / raw.sum()
    prior_sigma = 1 / np.sqrt(1 - 2 / np.pi) * M * share
    NE = EV.shape[1]
    with pm.Model():
        alpha = pm.Beta("alpha", 1, 3, shape=M); lam = pm.Gamma("lam", 3, 1, shape=M); beta = pm.HalfNormal("beta", sigma=prior_sigma, shape=M)
        sc_ev = np.r_[np.full(NE - ncop, cfg.get("祝日の係数の事前分布の尺度", 2.0)), np.full(ncop, KCFG[VARIANT_COP].get("補正項の係数の事前分布の尺度", 0.5))]
        g_ev = pm.Normal("gamma_event", 0, sc_ev, shape=NE)
        g_fo = pm.Laplace("gamma_fourier", 0, cfg.get("季節の係数の事前分布の尺度", 1.0), shape=FO.shape[1])
        sigma = pm.HalfNormal("sigma", 2); q = pm.HalfNormal("q", cfg["q の事前分布の尺度"])
        w = alpha[:, None] ** pt.arange(L_MAX)[None, :]; w = w / w.sum(1, keepdims=True)
        ad = (pt.as_tensor(XL[:, :T]) * w[:, None, :]).sum(-1)
        media = (beta[:, None] * (1 - pt.exp(-lam[:, None] * ad)) / (1 + pt.exp(-lam[:, None] * ad))).sum(0)
        rest = media + pt.dot(EV[:T], g_ev) + pt.dot(FO[:T], g_fo)
        s2 = sigma ** 2; q2 = q ** 2

        def step(v_t, w_t, a, P, s2_, q2_):
            F = P + s2_; e = v_t - a; K = w_t * P / F
            ll = -0.5 * w_t * (pt.log(2 * np.pi * F) + e ** 2 / F)
            return a + K * e, P * (1 - K) + q2_, ll
        (_, _, lls), _ = pytensor.scan(step, sequences=[pt.as_tensor(o) - rest, pt.as_tensor(np.ones(T))], non_sequences=[s2, q2],
                                       outputs_info=[pt.as_tensor(np.float64(0.0)), pt.as_tensor(np.float64(4.0)), None])
        pm.Potential("kalman_loglik", lls.sum())
        idata = pm.sample(**(SAMPLER if sampler is None else sampler), progressbar=False)
    ds = lambda g: (idata[g].to_dataset() if hasattr(idata[g], "to_dataset") else idata[g])
    PO = ds("posterior"); post = PO.stack(sample=("chain", "draw"))
    # 収束の診断：本番の 5 つに、祝日・補正項の係数 γ（gamma_event）と季節の係数を足す（v1.1。補正項 γᶜ は共線で混合が壊れやすい）
    summ = az.summary(PO, var_names=["alpha", "lam", "beta", "sigma", "q", "gamma_event", "gamma_fourier"], round_to="none"); div = int(ds("sample_stats")["diverging"].sum())
    a = post.alpha.to_numpy(); lm = post.lam.to_numpy(); b = post.beta.to_numpy(); S = a.shape[1]
    sg = post.sigma.to_numpy(); qq = post.q.to_numpy(); gev = post.gamma_event.to_numpy(); gfo = post.gamma_fourier.to_numpy()
    den = 0.01 * raw[inW].sum(0)
    # mROAS：期間 W の広告費だけ 1.01 倍。(1) 真の土台 E（格子の実験の主の物差しと同じ）は全標本、(2) 本番の観測の土台は 10 個おき
    dH = []
    for j in range(M):
        x = X[:, j]; x1 = np.where(inW, x * 1.01, x)
        dH.append(effect_np(lag_stack(x1), a[j], lm[j]) - effect_np(XL[j], a[j], lm[j]))      # (S, T)
    mE = np.full((M, S), np.nan)
    if E is not None:
        for j in range(M):
            mE[j] = (E[None, :] * np.expm1(b[j][:, None] * dH[j])).sum(1) / den[j]
    keep = np.arange(0, S, KEEP_EVERY); mP = np.zeros((M, len(keep))); idx = np.arange(T)
    for i, s in enumerate(keep):
        rs = sum(b[j, s] * effect_np(XL[j], a[j, s:s + 1], lm[j, s:s + 1])[0] for j in range(M)) + EV @ gev[:, s] + FO @ gfo[:, s]
        af, ap, Pf, Pp, sm = kalman_np(o, rs, sg[s] ** 2, qq[s] ** 2)
        ey = np.exp(af + rs + (sg[s] ** 2 + Pf) / 2)
        for j in range(M):
            mP[j, i] = (ey * np.expm1(b[j, s] * dH[j][s])).sum() * ymax / den[j]
    return dict(alpha=a, lam=lm, beta=b, gcop=gev[NE - ncop:] if ncop else np.zeros((0, S)), mE=mE, mP=mP,
                rhat=float(summ.r_hat.max()), ess=float(summ.ess_bulk.min()), div=div, seconds=time.time() - t0, idx=idx)


def conv_ok(f):
    return bool(f["rhat"] <= CONV["rhat"] and f["ess"] >= CONV["ess"] and f["div"] <= CONV["div"])


# ---------------------------------------------------------------- 1 つの仕事（場面 × T × ブランド × 反復）
_CACHE = {}


def setup(bd, sc, T):
    k = (bd["sid"], sc, T)
    if k not in _CACHE:
        if len(_CACHE) > 6:
            _CACHE.clear()
        b = BK.brand_T(bd, bd["Xf"], bd["rawf"], T); _CACHE[k] = (b, SC.conf_setup(b, sc))
    return _CACHE[k]


def one(bd, sc, T, r):
    b, cs = setup(bd, sc, T); M = b["M"]
    g = gen(b, cs, r)
    common = dict(y=g["y"], raw=b["raw"], inW=b["inW"], EV0=b["EV"], FO=b["FO"], E=g["E"])
    fits = {"NONE": fit_k2(C=None, variant=VARIANT_NONE, **common)}
    idn = np.where(b["ident"])[0]; kept = np.zeros(M, bool); icon = np.full(M, np.nan); sig = np.zeros(M, bool)
    if len(idn):
        fits["CALL"] = fit_k2(C=b["Cprod"][:, idn], variant=VARIANT_COP, **common)
        for i, m in enumerate(idn):
            lo, hi = np.percentile(fits["CALL"]["gcop"][i], [5, 95]); sig[m] = bool(lo > 0 or hi < 0)
            icon[m] = float(fits["CALL"]["mP"][m].std() / fits["NONE"]["mP"][m].std())
            kept[m] = sig[m] and icon[m] <= ICON_MAX
        if kept[idn].all():
            fits["PROD_SEL"] = fits["CALL"]
        elif kept.any():
            fits["PROD_SEL"] = fit_k2(C=b["Cprod"][:, kept], variant=VARIANT_COP, **common)
        else:
            fits["PROD_SEL"] = fits["NONE"]
    else:
        fits["PROD_SEL"] = fits["NONE"]
    fits["PG"] = fit_k2(C=b["Pst"], variant=VARIANT_COP, **common)
    if T in ORC_T:
        fits["ORC_U"] = fit_k2(C=((g["U"] - g["U"].mean()) / g["U"].std())[:, None], variant=VARIANT_COP, **common)
    rows = []
    for meth, f in fits.items():
        cop_media = (list(idn) if meth == "CALL" else list(np.where(kept)[0]) if meth == "PROD_SEL" and f is not fits["NONE"]
                     else list(range(M)) if meth == "PG" else [])
        for j in range(M):
            e = f["mE"][j]; qs = np.percentile(e, [2.5, 5, 50, 95, 97.5])
            gq = (np.percentile(f["gcop"][cop_media.index(j)], [5, 50, 95]) if j in cop_media else [np.nan] * 3)
            rows.append(dict(scen=sc, T=T, sid=b["sid"], media=b["ch"][j], rep=r, method=meth, m_true=g["m_true"][j],
                             m_med=qs[2], m_mean=float(e.mean()), lo95=qs[0], lo90=qs[1], hi90=qs[3], hi95=qs[4],
                             mP_med=float(np.median(f["mP"][j])), mP_sd=float(f["mP"][j].std()),
                             alpha_med=float(np.median(f["alpha"][j])), lam_med=float(np.median(f["lam"][j])), beta_med=float(np.median(f["beta"][j])),
                             g_lo90=gq[0], g_med=gq[1], g_hi90=gq[2], ident=bool(b["ident"][j]), sig=bool(sig[j]), icon=icon[j],
                             kept=bool(kept[j]), rhat=f["rhat"], ess=f["ess"], div=f["div"], conv=conv_ok(f), seconds=f["seconds"],
                             same_as_none=bool(f is fits["NONE"] and meth != "NONE")))
    return rows


def job_path(outdir, sc, T, sid, r):
    return f"{outdir}/{sc}_T{T}_{sid[:8]}_r{r:03d}.csv.gz"


def write_json(obj, path):
    """原子の書き込み（一時のファイルに書いてから名前を替える。v1.1）"""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, ensure_ascii=False)
    os.replace(tmp, path)


def run_job(args):
    bd, sc, T, r, outdir, h = args
    path = job_path(outdir, sc, T, bd["sid"], r); meta = path + ".json"
    if os.path.exists(path) and os.path.exists(meta):
        if json.load(open(meta)).get("hash") == h:
            return path, 0.0, "skip"
        raise RuntimeError(f"既存の結果の設定が違う：{path}")
    t0 = time.time()
    try:
        rows = one(bd, sc, T, r); status = "ok"
    except Exception as ex:                       # 推定が例外で止まった仕事は「失敗」として記録し、ほかの仕事は続ける
        rows = [dict(scen=sc, T=T, sid=bd["sid"], rep=r, method="ERROR", error=repr(ex)[:300])]; status = "error"
    tmp = path + ".tmp.csv.gz"
    pd.DataFrame(rows).to_csv(tmp, index=False, float_format="%.6g"); os.replace(tmp, path)
    write_json(dict(hash=h, sid=bd["sid"], scen=sc, T=T, rep=r, status=status, seconds=time.time() - t0), meta)
    return path, time.time() - t0, status


def jobs(R, outdir, h, brands):
    """R: {場面: 反復の数}。反復が外側（反復 0 の全仕事 → 反復 1 …）。途中で止めても、終わった反復は全組でそろう"""
    out = []
    for r in range(max(R.values())):
        for T in T_LIST:
            for sc in SCENS:
                if r >= R[sc]:
                    continue
                for bd in brands:
                    out.append((bd, sc, T, r, outdir, h))
    return out


def run(R, nproc):
    from multiprocessing import get_context
    h = config_hash(); outdir = f"{OUT}/parts_{h}"; os.makedirs(outdir, exist_ok=True)
    pk = pick(); pk.to_csv(f"{OUT}/picked_pairs.csv", index=False)
    brands = BK.load_all(set(pk.sid))
    js = jobs(R, outdir, h, brands)
    write_json(dict(hash=h, R=R, nproc=nproc, start=time.strftime("%Y-%m-%d %H:%M:%S"), n_jobs=len(js)), f"{OUT}/run_meta_{h}.json")
    t0 = time.time(); n = 0
    print(f"ハッシュ {h}、仕事 {len(js)}、並列 {nproc}", flush=True)
    with get_context("spawn").Pool(nproc, maxtasksperchild=20) as pool:
        for path, sec, st in pool.imap_unordered(run_job, js, chunksize=1):
            n += 1
            print(f"{n}/{len(js)} {os.path.basename(path)} {st} {sec:.0f} 秒（経過 {time.time() - t0:.0f} 秒）", flush=True)


# ---------------------------------------------------------------- 集計（登録 5〜6 節、13 節の修正）
def load_parts(indir):
    fs = sorted(glob.glob(f"{indir}/*.csv.gz"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def complete_reps(d, sids):
    """場面 × T ごとに、全組の仕事が（例外で止まったものも含めて）終わった反復のうち、0 から連続したもの。返り値 {(場面, T): [0, 1, …]}。
    v1.1：例外の仕事は「終わった」に数える（v1 は例外 1 件で以降の反復を全部捨てていた）。例外の仕事は集計で、その（場面・T・ブランド・反復）だけ除く"""
    done = d.drop_duplicates(["scen", "T", "sid", "rep"])
    out = {}
    for sc in SCENS:
        for T in T_LIST:
            x = done[(done.scen == sc) & (done["T"] == T)]
            c = x.groupby("rep").sid.nunique()
            reps = sorted(c[c == len(sids)].index)
            out[(sc, T)] = [r for i, r in enumerate(reps) if r == i]
    return out


def pair_metrics(x, est="m_med"):
    e = x[est] / x.m_true - 1; n = len(e)
    has = "lo90" in x
    return pd.Series(dict(bias=e.mean(), sd=e.std(ddof=1) if n > 1 else np.nan, rmse=np.sqrt((e ** 2).mean()), mse=(e ** 2).mean(),
                          cov90=float(((x.lo90 <= x.m_true) & (x.m_true <= x.hi90)).mean()) if has else np.nan,
                          width90=float(np.median((x.hi90 - x.lo90) / x.m_true)) if has else np.nan, n=n))


def q_stats(pm_, meth, base="NONE", nb=2000, seed=0):
    a = pm_.xs(meth, level="method"); b0 = pm_.xs(base, level="method")
    ratio = (a.rmse / b0.rmse).dropna(); n = len(ratio)
    d = (a.mse - b0.mse).reindex(ratio.index); lr = np.log(ratio); v = ratio.to_numpy()
    rng = np.random.default_rng(seed)
    bs = np.array([np.median(v[rng.integers(n, size=n)]) for _ in range(nb)]) if n else np.array([np.nan])
    se = lambda s: float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else np.nan
    return dict(Q=float(np.median(v)) if n else np.nan, Q_lo=float(np.quantile(bs, 0.05)), Q_hi=float(np.quantile(bs, 0.95)), n_pairs=n,
                d_mean=float(d.mean()), d_se_between=se(d), logratio_mean=float(lr.mean()), logratio_se_between=se(lr),
                win_pairs=int((v < 1).sum()),
                loo_min=float(min(np.median(np.delete(v, i)) for i in range(n))) if n > 1 else np.nan,
                loo_max=float(max(np.median(np.delete(v, i)) for i in range(n))) if n > 1 else np.nan)


def verdict(Q, lo, hi):
    """登録 6.1 節：勝つ（格子の結論が覆る）／勝たない（成り立つ）／不確か"""
    if not np.isfinite(Q):
        return "不確か"
    if Q <= BK.Q_WIN and hi < 1.0:
        return "勝つ"
    if Q > BK.Q_WIN and lo > 0.90:
        return "勝たない"
    return "不確か"


def overall(v):
    """登録 13 節（6.2 節の v1.1）：v は {(場面, 方法): 判定}。「収束で判定できない」は「不確か」として数える"""
    vv = {k: ("不確か" if x == "収束で判定できない" else x) for k, x in v.items()}
    if any(x == "勝つ" for x in vv.values()):
        return "格子の結論が覆る"
    if vv[("C6_contemp", "PG")] == "勝たない" and vv[("C6_contemp", "PROD_SEL")] == "勝たない":
        return "格子の結論が本番の推定でも成り立つ"
    return "判定できない"


def cov_of(x):
    return float(((x.lo90 <= x.m_true) & (x.m_true <= x.hi90)).mean()) if len(x) else np.nan


def summarize(indir=None, outdir=OUT, show=True):
    h = config_hash(); indir = indir or f"{outdir}/parts_{h}"
    pk = pick(); main = set(zip(pk.sid, pk.media))
    d0 = load_parts(indir)
    reps = complete_reps(d0, set(pk.sid))
    d0 = d0[[r in reps.get((sc, T), []) for sc, T, r in zip(d0.scen, d0["T"], d0.rep)]]
    err = d0[d0.method == "ERROR"]
    err_key = set(zip(err.scen, err["T"], err.sid, err.rep))
    d = d0[(d0.method != "ERROR")].copy()
    d = d[[k not in err_key for k in zip(d.scen, d["T"], d.sid, d.rep)]]
    d["main"] = [(s, m) in main for s, m in zip(d.sid, d.media)]
    d["conv"] = d.conv.astype(bool)
    lines = [f"ハッシュ {h}、そろった反復 {({f'{k[0]}_T{k[1]}': len(v) for k, v in reps.items()})}、例外の仕事 {len(err_key)}"]
    # 収束：方法 × 場面 × T の、収束の基準を満たさない推定の割合（ブランド × 反復で数える）
    fit_rows = d.drop_duplicates(["scen", "T", "sid", "rep", "method"])
    convt = fit_rows.groupby(["scen", "T", "method"]).agg(n=("conv", "size"), fail=("conv", lambda s: float((~s).mean())),
                                                           rhat_max=("rhat", "max"), div_sum=("div", "sum")).reset_index()
    convt.to_csv(f"{outdir}/convergence.csv", index=False)
    nonconv = {(r.scen, r.T, r.method): r.fail for r in convt.itertuples()}
    # 収束の共通の除外（感度 2）：判定に使う 3 方法（NONE・PROD_SEL・PG）のどれかが基準を満たさない反復
    ev = fit_rows[fit_rows.method.isin(EVAL)]
    bad_key = set(map(tuple, ev[~ev.conv][["scen", "T", "sid", "rep"]].drop_duplicates().to_numpy()))
    d["any_bad"] = [k in bad_key for k in zip(d.scen, d["T"], d.sid, d.rep)]
    METH = ["PROD_SEL", "PG", "ORC_U"]
    out, judge = [], []
    for variant, sub, est in (("主", d, "m_med"), ("収束の共通の除外", d[~d.any_bad], "m_med"),
                              ("外れ値の組を除く", d[d.sid != OUTLIER_SID], "m_med"), ("事後の平均", d, "m_mean")):
        sm = sub[sub.main]
        pm_ = sm.groupby(["scen", "T", "sid", "media", "method"]).apply(pair_metrics, est=est)
        pm_ = pm_.reset_index().set_index(["sid", "media", "scen", "T", "method"]).sort_index()
        if variant == "主":
            pm_.reset_index().to_csv(f"{outdir}/pairs_main.csv", index=False)
        vd = {}
        for sc in SCENS:
            for T in T_LIST:
                cell = pm_.xs((sc, T), level=("scen", "T"))
                for meth in ["NONE"] + METH:
                    if meth not in cell.index.get_level_values("method"):
                        continue
                    a = cell.xs(meth, level="method")
                    st = dict(Q=1.0) if meth == "NONE" else q_stats(cell, meth)
                    st.update(variant=variant, scen=sc, T=T, method=meth, B=float(a.bias.abs().median()), SD=float(a.sd.median()),
                              RMSE=float(a.rmse.median()), cov90=cov_of(sm[(sm.scen == sc) & (sm["T"] == T) & (sm.method == meth)]),
                              width90=float(a.width90.median()), nonconv=nonconv.get((sc, T, meth), np.nan))
                    if meth != "NONE":
                        v = verdict(st["Q"], st["Q_lo"], st["Q_hi"])
                        # 登録 6.6 節：その方法か NONE で、基準を満たさない推定が 20% を超えたら「収束で判定できない」（感度 2 では適用しない）
                        if variant != "収束の共通の除外" and max(nonconv.get((sc, T, meth), 0), nonconv.get((sc, T, "NONE"), 0)) > NONCONV_MAX:
                            v = "収束で判定できない"
                        st["verdict"] = v; vd[(sc, meth)] = v
                    out.append(st)
        judge.append(dict(variant=variant, overall=overall({k: vd.get(k, "不確か") for k in JUDGE}),
                          **{f"{sc}_{m}": vd.get((sc, m), "") for sc, m in JUDGE}))
    pd.DataFrame(out).to_csv(f"{outdir}/table_Q.csv", index=False)
    pd.DataFrame(judge).to_csv(f"{outdir}/judge.csv", index=False)
    # 格子との対比（登録 5.3 節）：同じ組・同じ反復（同じデータ）の格子の推定。格子の失敗の扱い（BK.apply_failures）を通す（v1.1）
    gmap = {"NONE": "NONE", "PROD_SEL": "PROD_SEL", "PG": "PG_PORT", "ORC_U": "ORC_U"}; comp = []
    for sc in SCENS:
        for T in T_LIST:
            gs = [pd.read_csv(f) for sid in pk.sid for f in [f"{GRID_PARTS}/{sc}_T{T}_{sid}.csv.gz"] if os.path.exists(f)]
            if not gs:
                continue
            gd = pd.concat(gs); gd = gd[gd.rep.isin(reps[(sc, T)]) & gd.method.isin(gmap.values())]
            gd, _ = BK.apply_failures(gd)
            gd = gd[[(s, m) in main for s, m in zip(gd.sid, gd.media)]]
            gpm = gd.rename(columns={"m_hat": "m_med"}).groupby(["sid", "media", "method"]).apply(pair_metrics)
            mc = d[d.main & (d.scen == sc) & (d["T"] == T)].groupby(["sid", "media", "method"]).apply(pair_metrics)
            for meth, gm in gmap.items():
                if meth == "NONE" or meth not in mc.index.get_level_values("method"):
                    continue
                rm = (mc.xs(meth, level="method").rmse / mc.xs("NONE", level="method").rmse)
                rg = (gpm.xs(gm, level="method").rmse / gpm.xs("NONE", level="method").rmse)
                dl = np.log(rm / rg).dropna().to_numpy(); n = len(dl)
                rng = np.random.default_rng(1); bs = [np.median(dl[rng.integers(n, size=n)]) for _ in range(2000)] if n else [np.nan]
                comp.append(dict(scen=sc, T=T, method=meth, Q_mcmc=float(np.median(rm.dropna())), Q_grid=float(np.median(rg.dropna())),
                                 dlogQ_med=float(np.median(dl)) if n else np.nan, dlogQ_lo=float(np.quantile(bs, 0.05)), dlogQ_hi=float(np.quantile(bs, 0.95)),
                                 sd_none_mcmc=float(mc.xs("NONE", level="method").sd.median()), sd_none_grid=float(gpm.xs("NONE", level="method").sd.median()),
                                 sd_meth_mcmc=float(mc.xs(meth, level="method").sd.median()), sd_meth_grid=float(gpm.xs(gm, level="method").sd.median()),
                                 n_pairs=n))
    pd.DataFrame(comp).to_csv(f"{outdir}/grid_vs_mcmc.csv", index=False)
    ks = d[(d.method == "PROD_SEL")].groupby(["scen", "T"]).agg(ident=("ident", "mean"), kept=("kept", "mean")).reset_index()
    ks.to_csv(f"{outdir}/kept.csv", index=False)
    json.dump(dict(hash=h, reps={f"{k[0]}_T{k[1]}": v for k, v in reps.items()}, n_err=len(err_key), lines=lines),
              open(f"{outdir}/meta.json", "w"), ensure_ascii=False, indent=1)
    if show:
        print("\n".join(lines))
        print("出力：convergence.csv, table_Q.csv, judge.csv, grid_vs_mcmc.csv, kept.csv, pairs_main.csv, meta.json")


# ---------------------------------------------------------------- 確認（登録 3 節、13 節で強めた）
def _real(sid_prefix):
    from book_mmm_dyn_fit import MEDIA, fourier
    d = pd.read_csv("results/book_mmm_input.csv", parse_dates=["date_week"])
    g = d[d.sid.str.startswith(sid_prefix)].reset_index(drop=True)
    ch = [m for m in MEDIA if g[m].notna().all()]
    return g, ch, fourier(g.date_week)


def test():
    """(1) 組の数、(2) データの一致：反復 0 の m_true が格子の実験と同じか（推定の値は読まない）、
    (3) 本番の実装との一致（標本の完全一致）：(a) 00ca95d8（媒体 1、補正項なし）を results/book_mmm_kf_kflogcg/ と、
    (b) 0e19be3d（媒体 2、補正項 2 本）を results/book_mmm_kf_kflogcallfull/ と比べる"""
    pk = pick(); print("組", len(pk), "ブランド", pk.sid.nunique(), "層ごと", pk.groupby("stratum").size().tolist())
    B = {b["sid"]: b for b in BK.load_all(set(pk.sid))}
    mx = 0.0
    for sc in SCENS:
        for T in T_LIST:
            for sid in pk.sid:
                b, cs = setup(B[sid], sc, T); g = gen(b, cs, 0)
                gd = pd.read_csv(f"{GRID_PARTS}/{sc}_T{T}_{sid}.csv.gz", usecols=["media", "rep", "method", "m_true"])
                gd = gd[(gd.rep == 0) & (gd.method == "NONE")].set_index("media").m_true
                mx = max(mx, float(np.max(np.abs(g["m_true"] / gd.loc[b["ch"]].to_numpy() - 1))))
    print(f"データの一致：反復 0 の m_true の相対の食い違いの最大 {mx:.2e}（基準 ≤ 1e-5：{'○' if mx <= 1e-5 else '×'}）")
    ok = mx <= 1e-5
    # (a) 媒体 1・補正項なし（kflogcg の 00ca95d8 は補正項が無いので kflog と同じモデル。v1 の照合先 kflog は古い版の出力だった）
    g, ch, FO = _real("00ca95d8"); z = np.load(glob.glob("results/book_mmm_kf_kflogcg/00ca95d8*.npz")[0]); assert len(z["cop_media"]) == 0
    f = fit_k2(g.y.to_numpy(float), g[ch].to_numpy(float), g.inW.to_numpy().astype(bool), g[["event_bf", "event_xmas"]].to_numpy(float),
               FO, C=None, variant=VARIANT_NONE, E=None)
    da = float(np.max(np.abs(f["alpha"] - z["alpha"]))); dm = float(np.max(np.abs(f["mP"] - z["mroas"])))
    print(f"本番との一致 (a) 00ca95d8 媒体 {ch} 補正項なし：max|Δα| {da:.2e}、max|ΔmROAS| {dm:.2e}（基準 0：{'○' if da == 0 and dm < 1e-9 else '×'}）")
    ok = ok and da == 0 and dm < 1e-9
    # (b) 媒体 2・補正項 2 本（kflogcallfull：識別できる媒体の本番の C を全部。事前分布は kflogcg と同じ）
    g, ch, FO = _real("0e19be3d"); z = np.load(glob.glob("results/book_mmm_kf_kflogcallfull/0e19be3d*.npz")[0]); cm = list(z["cop_media"])
    Cc = pd.read_csv("results/copula_guide_C_lag1.csv", parse_dates=["date_week"]).drop(columns=["ho"], errors="ignore")
    C = np.nan_to_num(g[["date_week"]].merge(Cc[Cc.sid == g.sid.iloc[0]], on="date_week", how="left")[[f"C_{m}" for m in cm]].to_numpy())
    f = fit_k2(g.y.to_numpy(float), g[ch].to_numpy(float), g.inW.to_numpy().astype(bool), g[["event_bf", "event_xmas"]].to_numpy(float),
               FO, C=C, variant=VARIANT_COP, E=None)
    da = max(float(np.max(np.abs(f[k] - z[k]))) for k in ("alpha", "lam", "beta"))
    dg = float(np.max(np.abs(f["gcop"] - z["gamma_cop"]))); dm = float(np.max(np.abs(f["mP"] - z["mroas"])))
    print(f"本番との一致 (b) 0e19be3d 媒体 {ch} 補正項 {cm}：max|Δα,λ,β| {da:.2e}、max|Δγᶜ| {dg:.2e}、max|ΔmROAS| {dm:.2e}"
          f"（基準 0：{'○' if da == 0 and dg == 0 and dm < 1e-9 else '×'}）")
    ok = ok and da == 0 and dg == 0 and dm < 1e-9
    print("test：", "すべて ○" if ok else "× あり（本番を回さない）")


def smoke():
    """時間と収束の印の数だけを表示（推定の誤差・偏り・mROAS は表示しない）。出力は書かない"""
    pk = pick(); B = {b["sid"]: b for b in BK.load_all(set(pk.sid))}
    for sid in (sys.argv[2:] or [pk.sid.iloc[0]]):
        for sc in SCENS:
            t0 = time.time(); x = pd.DataFrame(one(B[sid], sc, 129, 0)).drop_duplicates("method")
            print(f"{sid[:8]} 媒体 {B[sid]['M']} {sc} T=129：方法 {list(x.method)}、推定の時間 {x.seconds.round(0).tolist()} 秒、"
                  f"仕事の時間 {time.time() - t0:.0f} 秒、収束の基準を満たさない推定 {int((~x.conv.astype(bool)).sum())}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pairs":
        print(pick().to_string())
    elif cmd == "test":
        test()
    elif cmd == "smoke":
        smoke()
    elif cmd == "run":
        # run [C6 の反復 12] [C1 の反復 8] [並列 6]
        R = dict(R_DEFAULT)
        if len(sys.argv) > 3:
            R = {"C6_contemp": int(sys.argv[2]), "C1_lvl_hi": int(sys.argv[3])}
        run(R, int(sys.argv[4]) if len(sys.argv) > 4 else 6)
    elif cmd == "summarize":
        summarize()
