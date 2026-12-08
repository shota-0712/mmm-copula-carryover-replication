"""局所水準の MMM をカルマンフィルタで推定する（2026-12-01）。src/book_mmm_dyn_fit.py の ll と同じモデルで、水準を標本として引かず、
尤度の中でカルマンフィルタでまとめて計算する（水準を 1 週ずつ引くと、収束しない社が多かったため）。
モデル：o_t ＝ 水準 μ_t ＋ 広告の効果 ＋ 祝日 ＋ 季節 （＋ 値引き率）＋ ε_t、ε_t ~ N(0, σ²)、μ_t ＝ μ_{t−1} ＋ η_t、η_t ~ N(0, q²)、μ_1 ~ N(0, 2²)
  o_t は、形が identity なら 売上 ÷ 推定の週の最大値、log なら その対数。広告の効果などの形と事前分布は本のモデルと同じ
  （src/book_mmm_dyn_fit.py の説明を参照）。q ~ HalfNormal(尺度)。値引き率の係数 ~ N(0, 2)。
予測：期間の外では水準を、推定の最後の週までで絞り込んだ水準（フィルタの値）のまま置く。log の形では、売上の期待値 exp(o + σ²/2) に戻す。
mROAS：本のモデルと同じ定義（期間 W の広告費を 1% 増やしたときの増分売上 ÷ 増分広告費）。log の形では、増分売上 ＝ Σ_t 売上の期待値 ×（exp(β Δh_t) − 1）。
種類は configs/base_improve.yaml の「カルマン」。variant：<種類>、<種類>train、<種類>train_o2〜_o4（src/book_mmm_dyn_fit.py と同じ）
出力：results/book_mmm_kf_<variant>/<sid>.npz
使い方：.venv_mmm15/bin/python src/book_mmm_kf_fit.py <variant> [並列数] [ブランド数]
"""
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from book_mmm_dyn_fit import HO, L_MAX, MEDIA, effect_np, fourier, lag_stack, parse

OUT = "results/book_mmm_kf_{}"
CFG = yaml.safe_load(open("configs/base_improve.yaml"))["カルマン"]


def kalman_np(o, rest, s2, q2, a0=0.0, P0=4.0, obs=None, var=False):
    """numpy 版（標本ごと）。返り値：絞り込んだ水準 a_{t|t} とその分散 P_{t|t}、1 週先の水準 a_{t|t−1} とその分散 P_{t|t−1}、
    推定の週の全部を使って平滑化した水準 a_{t|T}（RTS の平滑化。BCF などに渡す土台の下駄に使う）。o, rest: (T,)、s2, q2: スカラー"""
    T = len(o); af = np.zeros(T); ap = np.zeros(T); Pf = np.zeros(T); Pp = np.zeros(T); a, P = a0, P0
    for t in range(T):
        ap[t] = a; Pp[t] = P; F = P + s2; v = o[t] - rest[t] - a; K = P / F
        if obs is not None and not obs[t]:          # まばらな検証で外した週：観測で更新しない（欠けた値）
            K = 0.0; v = 0.0
        a = a + K * v; P = P * (1 - K); af[t] = a; Pf[t] = P; P = P + q2
    sm = af.copy(); Ps = Pf.copy()
    for t in range(T - 2, -1, -1):
        J = Pf[t] / (Pf[t] + q2)
        sm[t] = af[t] + J * (sm[t + 1] - af[t]); Ps[t] = Pf[t] + J ** 2 * (Ps[t + 1] - (Pf[t] + q2))
    if var:
        return af, ap, Pf, Pp, sm, Ps
    return af, ap, Pf, Pp, sm


def fit_one(args):
    variant, sid = args
    path = f"{OUT.format(variant)}/{sid}.npz"
    if os.path.exists(path):
        return sid, "skip"
    import arviz as az
    import pymc as pm
    import pytensor
    import pytensor.tensor as pt
    t0 = time.time()
    kind, train, k = parse(variant)
    cfg = CFG[kind]; LOG = cfg["形"] == "log"
    d = pd.read_csv("results/book_mmm_input.csv", parse_dates=["date_week"])
    full = d[d.sid == sid].reset_index(drop=True)
    n_tr = len(full) - HO * k if train else len(full)
    n_ev = n_tr + HO if train else len(full)
    data = full.iloc[:n_tr]
    SP_ = cfg.get("まばら")                         # Meridian と同じ形の検証（src/common/sparse.py）：まばらに選んだ週の売上を使わない
    obs = np.ones(n_tr, bool)
    if SP_:
        from common import sparse as SPM
        assert not train
        obs = ~SPM.book_hold(sid, SP_); assert len(obs) == n_tr
    ch = [m for m in MEDIA if data[m].notna().all()]
    ymax = np.abs(data.y[obs]).max(); ys = np.where(obs, data.y.to_numpy() / ymax, 1.0)
    o = np.log(ys) if LOG else ys                  # 外した週の値は使わない（1 を入れておくだけ。尤度と水準の更新から外す）
    xmax = np.abs(data[ch]).max().to_numpy()
    XL = np.stack([lag_stack(full[m].to_numpy() / xmax[j]) for j, m in enumerate(ch)])
    EV = full[["event_bf", "event_xmas"]].to_numpy().astype(float); FO = fourier(full.date_week)
    if cfg["値引き率"]:
        dr = pd.read_csv("results/discount_weekly.csv", parse_dates=["date_week"])
        r = full[["date_week"]].merge(dr[dr.sid == sid], on="date_week", how="left").disc_rate.to_numpy()
        r = np.nan_to_num(r - np.nanmean(r[:n_tr]))                    # 推定の週の平均を引く
        EV = np.column_stack([EV, r])
    ncop = 0
    if cfg.get("コピュラ") in ("起点ごと・識別できる全部", "起点ごと・ガイド"):
        # 公平な評価（2026-12-02、src/fair_copula_origin.py・fair_copula_keep.py）：C と組の選び方を、起点 k の推定の週だけで作ったものにする
        assert train, "起点ごとの補正項は検証用（train）の推定だけ"
        Cc = pd.read_csv(f"results/fair/C_o{k}.csv", parse_dates=["date_week"]).drop(columns=["ho"], errors="ignore")
        kp = pd.read_csv(f"results/fair/steps_pre_o{k}.csv" if cfg["コピュラ"] == "起点ごと・識別できる全部" else f"results/fair/steps_o{k}.csv")
        col = "identified" if cfg["コピュラ"] == "起点ごと・識別できる全部" else "keep"
        cm = [m for m in MEDIA if data[m].notna().all() and ((kp.sid == sid) & (kp.media == m) & kp[col]).any()]
        if cm:
            Cg = full[["date_week"]].merge(Cc[Cc.sid == sid], on="date_week", how="left")[[f"C_{m}" for m in cm]].to_numpy()
            assert not np.isnan(Cg[:n_ev]).any()
            EV = np.column_stack([EV, np.nan_to_num(Cg)]); ncop = len(cm)
    elif cfg.get("コピュラ") in ("まばら・識別できる全部", "まばら・ガイド"):
        # まばらな検証（2026-12-02）：C と手順 1〜3 は売上を使わない（広告費と暦だけ）ので全期間のもの（results/copula_guide_C_lag1.csv、copula_guide_steps.csv の identified）。
        # 手順 4（γᶜ の区間）と ICON は売上を使うので、外した週を除いた推定で判定する（src/sparse_copula_keep.py → results/sparse/steps_{A,B}.csv の keep）
        Cc = pd.read_csv("results/copula_guide_C_lag1.csv", parse_dates=["date_week"]).drop(columns=["ho"], errors="ignore")
        if cfg["コピュラ"] == "まばら・識別できる全部":
            kp = pd.read_csv("results/copula_guide_steps.csv"); col = "identified"
        else:
            kp = pd.read_csv(f"results/sparse/steps_{SP_ or 'full'}.csv"); col = "keep"   # 全期間の推定（本番）は steps_full.csv
        cm = [m for m in MEDIA if data[m].notna().all() and ((kp.sid == sid) & (kp.media == m) & kp[col]).any()]
        if cm:
            Cg = full[["date_week"]].merge(Cc[Cc.sid == sid], on="date_week", how="left")[[f"C_{m}" for m in cm]].to_numpy()
            assert not np.isnan(Cg[:n_tr]).any()
            EV = np.column_stack([EV, np.nan_to_num(Cg)]); ncop = len(cm)
    elif cfg.get("コピュラ"):
        # ガイドの図 5 の手順どおりに残した補正項だけ（src/copula_guide_steps.py の keep）。検証用は最後の 13 週を外して作った C（起点 1 だけ）
        assert k == 1, "コピュラの補正項は起点 1（最後の 13 週）の分しか作っていない"
        Cc = pd.read_csv("results/copula_guide_C_lag1_train.csv" if train else "results/copula_guide_C_lag1.csv", parse_dates=["date_week"]).drop(columns=["ho"], errors="ignore")
        kp = pd.read_csv("results/copula_guide_steps.csv")
        cm = [m for m in MEDIA if data[m].notna().all() and ((kp.sid == sid) & (kp.media == m) & kp.keep).any()]
        if cm:
            Cg = full[["date_week"]].merge(Cc[Cc.sid == sid], on="date_week", how="left")[[f"C_{m}" for m in cm]].to_numpy()
            assert not np.isnan(Cg[:n_tr]).any()
            EV = np.column_stack([EV, np.nan_to_num(Cg)]); ncop = len(cm)
    share = (data[ch].sum(0) / data[ch].sum(0).sum()).to_numpy()   # 広告費は外した週も使う（Meridian と同じ）
    prior_sigma = 1 / np.sqrt(1 - 2 / np.pi) * len(ch) * share
    M = len(ch); T = n_tr; NE = EV.shape[1]
    with pm.Model():
        alpha = pm.Beta("alpha", 1, 3, shape=M); lam = pm.Gamma("lam", 3, 1, shape=M); beta = pm.HalfNormal("beta", sigma=prior_sigma, shape=M)
        # 祝日・季節の係数の事前分布の尺度（本のモデルは N(0, 2)・Laplace(0, 1)。対数の形では設定ファイルの値に狭める）
        sc_ev = np.r_[np.full(NE - ncop, cfg.get("祝日の係数の事前分布の尺度", 2.0)), np.full(ncop, cfg.get("補正項の係数の事前分布の尺度", 0.5))]
        g_ev = pm.Normal("gamma_event", 0, sc_ev, shape=NE)                 # 最後の ncop 列がコピュラの補正項の係数 γᶜ
        g_fo = pm.Laplace("gamma_fourier", 0, cfg.get("季節の係数の事前分布の尺度", 1.0), shape=FO.shape[1])
        sigma = pm.HalfNormal("sigma", 2); q = pm.HalfNormal("q", cfg["q の事前分布の尺度"])
        w = alpha[:, None] ** pt.arange(L_MAX)[None, :]; w = w / w.sum(1, keepdims=True)
        ad = (pt.as_tensor(XL[:, :T]) * w[:, None, :]).sum(-1)
        media = (beta[:, None] * (1 - pt.exp(-lam[:, None] * ad)) / (1 + pt.exp(-lam[:, None] * ad))).sum(0)
        rest = media + pt.dot(EV[:T], g_ev) + pt.dot(FO[:T], g_fo)
        s2 = sigma ** 2; q2 = q ** 2

        def step(v_t, w_t, a, P, s2_, q2_):        # カルマンフィルタの 1 週：v_t ＝ o_t − rest_t（σ²・q² は外から渡す。確率変数を中に閉じ込めると scan が通らない）
            F = P + s2_; e = v_t - a; K = w_t * P / F   # w_t ＝ 0 の週（まばらな検証で外した週）は更新せず、尤度にも入れない
            ll = -0.5 * w_t * (pt.log(2 * np.pi * F) + e ** 2 / F)
            return a + K * e, P * (1 - K) + q2_, ll
        (_, _, lls), _ = pytensor.scan(step, sequences=[pt.as_tensor(o) - rest, pt.as_tensor(obs.astype(np.float64))], non_sequences=[s2, q2],
                                       outputs_info=[pt.as_tensor(np.float64(0.0)), pt.as_tensor(np.float64(4.0)), None])
        pm.Potential("kalman_loglik", lls.sum())
        idata = pm.sample(1000, tune=1000, chains=4, cores=1, target_accept=0.95, random_seed=1, progressbar=False)
    ds = lambda g: (idata[g].to_dataset() if hasattr(idata[g], "to_dataset") else idata[g])
    PO = ds("posterior"); post = PO.stack(sample=("chain", "draw"))
    summ = az.summary(PO, var_names=["alpha", "lam", "beta", "sigma", "q"]); div = int(ds("sample_stats")["diverging"].sum())
    a = post.alpha.to_numpy(); lm = post.lam.to_numpy(); b = post.beta.to_numpy(); S = a.shape[1]
    sg = post.sigma.to_numpy(); qq = post.q.to_numpy(); gev = post.gamma_event.to_numpy(); gfo = post.gamma_fourier.to_numpy()

    def rest_np(idx, s, A=None):                  # 標本 s の、週 idx の「水準以外」の部分
        A = XL if A is None else A
        r = sum(b[j, s] * effect_np(A[j][idx], a[j, s:s + 1], lm[j, s:s + 1])[0] for j in range(M))
        return r + EV[idx] @ gev[:, s] + FO[idx] @ gfo[:, s]
    keep = np.arange(0, S, 10)                     # 標本を 10 個おきに使う（水準の計算を標本ごとに回すため）
    idx_tr = np.arange(T); fit = []; lev_f = []; lev_last = []; Pf_all = []; P_last = []; lev_s = []; sp_pred = []
    for s in keep:
        rs = rest_np(idx_tr, s); af, ap, Pf, Pp, sm, Ps = kalman_np(o, rs, sg[s] ** 2, qq[s] ** 2, obs=obs, var=True)
        if SP_:   # まばらな検証：全部の週の予測 ＝ 平滑化した水準（外した週の売上は使っていない）＋ 水準以外、期待値に戻す（分散は平滑化の分散 P_t|T）
            sp_pred.append(np.exp(sm + rs + (sg[s] ** 2 + Ps) / 2) if LOG else sm + rs)
        mu1 = ap + rs                              # 推定の週の 1 週先の予測（水準は前の週までで絞り込んだ値）
        # 対数の形では期待値に戻す：exp(平均 ＋（σ² ＋ 水準の分散）/ 2)（水準の不確かさも入れる。2026-12-02 に外部の指摘で直した）
        fit.append(np.exp(mu1 + (sg[s] ** 2 + Pp) / 2) if LOG else mu1); lev_f.append(af); lev_last.append(af[-1]); Pf_all.append(Pf); P_last.append(Pf[-1]); lev_s.append(sm)
    fit = np.array(fit); lev_f = np.array(lev_f); lev_last = np.array(lev_last); Pf_all = np.array(Pf_all); P_last = np.array(P_last); lev_s = np.array(lev_s)
    inW = data.inW.to_numpy().astype(bool)
    mr = np.zeros((M, len(keep)))
    for j, m in enumerate(ch):
        x = full[m].to_numpy()[:T] / xmax[j]; x1 = np.where(inW, x * 1.01, x)
        for i, s in enumerate(keep):
            base = effect_np(lag_stack(x), a[j, s:s + 1], lm[j, s:s + 1])[0]; new = effect_np(lag_stack(x1), a[j, s:s + 1], lm[j, s:s + 1])[0]
            dh = b[j, s] * (new - base)
            if LOG:   # 売上の期待値（絞り込んだ水準で）×（exp(β Δh) − 1）
                ey = np.exp(lev_f[i] + rest_np(idx_tr, s) + (sg[s] ** 2 + Pf_all[i]) / 2)
                inc = (ey * (np.exp(dh) - 1)).sum()
            else:
                inc = dh.sum()
            mr[j, i] = inc * ymax / (0.01 * data.loc[inW, m].sum())
    extra = {}
    if SP_:
        extra = dict(pred_full=np.array(sp_pred).mean(0) * ymax, y_full=full.y.to_numpy(), ho=~obs, n_train=T, sparse=SP_)
    if train:
        h = np.arange(T, n_ev); ph = []
        for i, s in enumerate(keep):
            mu = lev_last[i] + rest_np(h, s)
            hh = np.arange(1, len(h) + 1)                 # 何週先か。水準の予測の分散 ＝ P_{T|T} ＋ h q²
            ph.append(np.exp(mu + (sg[s] ** 2 + P_last[i] + hh * qq[s] ** 2) / 2) if LOG else mu)
        extra = dict(pred_full=np.concatenate([fit.mean(0), np.array(ph).mean(0)]) * ymax, y_full=full.y.to_numpy()[:n_ev], n_train=T, origin=k)
    os.makedirs(OUT.format(variant), exist_ok=True)
    spend_W = data.loc[inW, ch].sum().to_numpy() * data.fx.iloc[0]
    np.savez(path, ch=np.array(ch), mroas=mr, spend_W=spend_W, alpha=a, lam=lm, beta=b, q=qq, sigma=sg, gamma_event=gev,
             rhat=float(summ.r_hat.max()), ess=float(summ.ess_bulk.min()), div=div,
             fit_mean=fit.mean(0) * ymax, y_obs=data.y.to_numpy(), n_par=M * 3 + NE + FO.shape[1] + 2, seconds=time.time() - t0,
             level_smooth=lev_s.mean(0), level_filt=lev_f.mean(0), ymax=ymax, xmax=xmax, log_form=LOG,
             cop_media=np.array(cm if ncop else []), gamma_cop=gev[NE - ncop:] if ncop else np.zeros((0, S)), **extra)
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
