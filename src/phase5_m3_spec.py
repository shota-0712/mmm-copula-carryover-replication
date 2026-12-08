"""§13：仕様の比較（λ・Hill の形の仮定）と時系列の外部検証。使い方：PYTHONPATH=src python src/phase5_m3_spec.py <spec> <full|train> [warmup samples]
すべて M3-4 の系（β の階層、65 系列・5 媒体、AR(1)・Student-t）。spec：
  cf / nocf             λ 自由・S 自由（= M3-4cf / M3-4。full は既存の結果を使えるが、ここで回してもよい）
  cf_l0 / nocf_l0       λ = 0（全媒体）
  cf_sp05 / cf_sp10 / cf_sp20   paid_search の S を 0.5 / 1.0 / 2.0 に固定（他は自由）
  cf_l0_sp10            λ = 0 かつ paid_search の S = 1.0
  cf_sp10_dp            cf_sp10 で δ = +0.25（S ≈ 0.1 の尾根を除いたときに δ = +0.25 の発散が消えるかの確認）
cfB5 / cfB5m / cfB9 / cfB9m：総額（5 媒体か全 9 媒体）の制御関数だけ／それに媒体別の制御項を足す（§14 の D-2）
full：全期間で推定し、事後標本を results/phase5_spec_<spec>_full.npz に保存（発散の印とチェーン番号も）。
train：各系列の最後の HO = 13 週を除いて推定し（第1段も学習の週だけで作る）、除いた週の一歩先の予測の対数密度
  log p(y_t | y_{t-1}, θ) を事後標本で平均（log-mean-exp）して results/phase5_spec_<spec>_train.npz に保存。
  パラメータは 13 週の間で更新しない（固定の起点。Bürkner et al. 2020 の LFO の近似で、起点ごとの再推定はしていない）。
"""
import sys
import time

sys.path.insert(0, "src")
import numpyro

numpyro.set_host_device_count(4)
import jax
import numpy as np
from jax.scipy.special import logsumexp
from numpyro.infer import MCMC, NUTS, Predictive
from numpyro.infer.util import log_likelihood

import phase5_m3_multi as P3
from common.weekly import load_weekly
from mmm import model as mm

HO = 13
NAN = np.nan
SPECS = {
    "cf": dict(cf=True), "nocf": dict(),
    "cf_l0": dict(cf=True, lam0=True), "nocf_l0": dict(lam0=True),
    "cf_sp05": dict(cf=True, sp=0.5), "cf_sp10": dict(cf=True, sp=1.0), "cf_sp20": dict(cf=True, sp=2.0),
    "cf_l0_sp10": dict(cf=True, lam0=True, sp=1.0),
    "cf_sp10_dp": dict(cf=True, sp=1.0, delta=0.25),
    # §14 の D-2：総額の制御関数。tot = 5（対象の 5 媒体の総額）か 9（全 9 媒体の総額）。m 付きは媒体別の制御項も入れる
    # ガイド（Qian, Koschmann & Xie、Journal of Marketing）の表 7 のコピュラの補正項 C（src/copula_guide_check.py）を、
    # 式 10・14 のとおり平均に足す（革新項の条件付き平均 Σ γ_m C_m。尺度は掛けない＝cf_units "raw"、δ = 0）
    "cop": dict(cop=True),
    # 2026-12-01：補正項の第 1 段に先週の広告費の P* も入れた版（src/copula_C_lag.py。人工データで今の作り方は補正しすぎた）
    "cop1": dict(cop=True, cfile="lag1"), "L2c1": dict(stage="M0", base="book", nopool=True, cop=True, cfile="lag1"),
    "L3c1": dict(stage="M0", base="book", cop=True, cfile="lag1"),   # 4a の「異質性だけ」（本の形＋階層）に新しい補正を足した版
    # 段ごとの推定（docs/design/model_build_up.md）。L2 = 書籍のベースライン・Hill・階層なし・正規の誤差、L3 = L2 に階層、
    # L4 = L3 のベースラインを全部（暦週の効果・スプライン・フーリエ 3 次）に。c 付きはガイドの表 7 のコピュラの補正項を y の平均に足す。
    # 段 5 は nocf（= M3-4）と cop
    "L2": dict(stage="M0", base="book", nopool=True), "L2c": dict(stage="M0", base="book", nopool=True, cop=True),
    "L3": dict(stage="M0", base="book"), "L3c": dict(stage="M0", base="book", cop=True),
    "L4": dict(stage="M1"), "L4c": dict(stage="M1", cop=True),
    "cfB5": dict(tot=5), "cfB5m": dict(tot=5, cf=True), "cfB9": dict(tot=9), "cfB9m": dict(tot=9, cf=True),
}


def total_control(w, P, n_ho, tot):
    """総額 B_t（5 か 9 媒体）の第1段の Ĉ_B と ẑ_B（G, T, 1）。B > 0 の週が 9 割以上で 80 週以上の系列だけ（それ以外は 0）。"""
    cols = P3.MEDIA if tot == 5 else mm.MEDIA
    G, T, _ = P["u"].shape
    C = np.zeros((G, T, 1)); Z = np.zeros((G, T, 1)); ok = np.zeros(G, bool)
    for g, (_, d) in enumerate(w.groupby("mmm_timeseries_id", sort=True)):
        b = d[cols].sum(1).to_numpy().astype(float); n = len(d)
        if (b > 0).mean() >= 0.9 and n >= 80:
            ok[g] = True
            tc = ((d.week - P3.T0).dt.days // 7).to_numpy(); y = d.rev.to_numpy() / d.rev.mean()
            c, z = P3.first_stage(P3.norm_u(b), y, tc, n_train=(n - n_ho) if n_ho else None)
            C[g, P3.L0:n, 0] = c; Z[g, P3.L0:n, 0] = z
    return C, Z, ok


def build(n_ho=0):
    w = load_weekly().sort_values(["mmm_timeseries_id", "week"])
    keep = [sid for sid, d in w.groupby("mmm_timeseries_id") if P3.ok_media(d).any()]
    w = w[w.mmm_timeseries_id.isin(keep)]
    P = mm.to_panel(w, media=P3.MEDIA)
    G, T, M = P["u"].shape
    cf = np.zeros((G, T, M)); cfz = np.zeros((G, T, M))
    for g, (sid, d) in enumerate(w.groupby("mmm_timeseries_id", sort=True)):
        assert sid == P["ids"][g]
        n = len(d); tc = ((d.week - P3.T0).dt.days // 7).to_numpy(); y = d.rev.to_numpy() / d.rev.mean()
        for j, m in enumerate(P3.MEDIA):
            if P3.ok_media(d)[j]:
                C, z = P3.first_stage(P3.norm_u(d[m].to_numpy().astype(float)), y, tc, n_train=(n - n_ho) if n_ho else None)
                cf[g, P3.L0:n, j] = C; cfz[g, P3.L0:n, j] = z
    P["_w"] = w
    return P, cf, cfz


def kwargs_of(spec, cf, cfz):
    o = SPECS[spec]; M = cf.shape[-1]
    kw = {}
    if o.get("cf"):
        kw.update(cf=cf, cfz=cfz, cf_delta=o.get("delta", 0.0))
    if o.get("cop"):
        kw.update(cf=o["_C"], cfz=np.zeros_like(o["_C"]), cf_delta=0.0, cf_units="raw")
    if o.get("base"):
        kw["base_kind"] = o["base"]
    if o.get("nopool"):
        kw["no_pool"] = True
    if o.get("tot"):
        CB, ZB = o["_CB"]
        kw["cf"] = np.concatenate([CB, cf], -1) if o.get("cf") else CB          # 列 0 が総額、1〜5 が媒体別
        kw["cfz"] = np.concatenate([ZB, cfz], -1) if o.get("cf") else ZB
        kw.setdefault("cf_delta", 0.0)
    if o.get("lam0"):
        kw["lam_fixed"] = np.zeros(M)
    if "sp" in o:
        s = np.full(M, NAN); s[0] = o["sp"]; kw["s_fixed"] = s
    return kw


def main(spec, mode, warmup=1000, samples=1000):
    P, cf, cfz = build(HO if mode == "train" else 0)
    if SPECS[spec].get("tot"):
        CB, ZB, okB = total_control(P["_w"], P, HO if mode == "train" else 0, SPECS[spec]["tot"])
        SPECS[spec]["_CB"] = (CB, ZB)
        print(f"総額（{SPECS[spec]['tot']} 媒体）の制御項を作った系列 {int(okB.sum())}/{len(okB)}", flush=True)
    if SPECS[spec].get("cop"):
        import pandas as pd
        # train：学習の週だけで作った C（src/copula_C_train.py）。外す週の情報を使わない
        cfile = SPECS[spec].get("cfile")
        if cfile:
            fn = f"results/copula_guide_C_{cfile}.csv" if mode == "full" else f"results/copula_guide_C_{cfile}_train.csv"
        else:
            fn = "results/copula_guide_C.csv" if mode == "full" else "results/copula_guide_C_train.csv"
        Cc = pd.read_csv(fn, parse_dates=["date_week"])
        if mode == "full" and "ho" in Cc:
            Cc = Cc.drop(columns="ho")
        HOW = set()
        C = np.zeros_like(cf)
        for g, (sid, d) in enumerate(P["_w"].groupby("mmm_timeseries_id", sort=True)):
            c = Cc[Cc.sid == sid].set_index("date_week").reindex(d.week.iloc[P3.L0:])
            if mode == "train" and (Cc.sid == sid).any():
                HOW |= {(g, w) for w in c.index[c.ho.fillna(False).astype(bool)]}
            for j, m in enumerate(P3.SHORT):
                if f"C_{m}" in c and c[f"C_{m}"].notna().any():
                    assert c[f"C_{m}"].notna().all()
                    C[g, P3.L0:len(d), j] = c[f"C_{m}"].to_numpy()
        assert ((C != 0) == (cf != 0)).mean() > 0.99, "C と既存の Ĉ の媒体の範囲が違う"
        SPECS[spec]["_C"] = C
        SPECS[spec]["_HOW"] = HOW
    kw = kwargs_of(spec, cf, cfz)
    mask_full = P["mask"]
    n = mask_full.sum(1); tt = np.arange(mask_full.shape[1])[None, :]
    ho = mask_full & (tt >= (n - HO)[:, None])
    mask_fit = mask_full & ~ho if mode == "train" else mask_full
    if mode == "train" and SPECS[spec].get("cop"):                             # C の外す週と ho の週が同じか
        wk = {g: d.week.to_numpy() for g, (_, d) in enumerate(P["_w"].groupby("mmm_timeseries_id", sort=True))}
        HOm = {(g, wk[g][t]) for g, t in zip(*np.where(ho))}
        HOW = SPECS[spec]["_HOW"]; gs = {g for g, _ in HOW}
        assert HOW == {x for x in HOm if x[0] in gs}, "C の外す週と外部検証の週がずれている"
    y = np.where(mask_full, P["y"], 0.0)
    args = mm.model_args(P, SPECS[spec].get("stage", "M2"), **kw); args["mask"] = mask_fit
    t0 = time.time()
    mcmc = MCMC(NUTS(mm.model, target_accept_prob=0.95), num_warmup=warmup, num_samples=samples, num_chains=4, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(2), **args, y=y, extra_fields=("diverging",))
    post = jax.block_until_ready(mcmc.get_samples())
    div = np.asarray(mcmc.get_extra_fields()["diverging"])
    summ = numpyro.diagnostics.summary({k: v for k, v in mcmc.get_samples(group_by_chain=True).items()
                                        if k in ("lam", "K", "S", "a1", "eta", "rho", "nu", "gamma_cf", "beta", "sigma")})
    rhat = {k: float(np.nanmax(v["r_hat"])) for k, v in summ.items()}
    ess = {k: float(np.nanmin(v["n_eff"])) for k, v in summ.items()}
    out = {k: np.asarray(v) for k, v in post.items() if k not in ("tau_raw", "trend_raw", "delta_raw", "z")}
    out.update(diverging=div, chain=np.repeat(np.arange(4), samples), seconds=time.time() - t0)
    msg = f"{spec} {mode}：推定時間 {time.time() - t0:.0f} 秒。発散 {int(div.sum())}（チェーン別 {[int(x) for x in div.reshape(4, -1).sum(1)]}）、" \
          f"最大 R̂ {max(rhat.values()):.3f}（全体のパラメータ {max(v for k, v in rhat.items() if k not in ('beta', 'sigma')):.3f}）、最小 ESS {min(ess.values()):.0f}"
    if mode == "train":
        sub = {k: v[::4] for k, v in post.items()}                               # 1000 標本
        args_p = dict(args); args_p["mask"] = mask_full
        LL = log_likelihood(mm.model, sub, **args_p, y=y)
        # M0・M1（誤差が独立の正規）は site "y"（G, T）。週 t の予測の密度は p(y_t | θ) なので列 1 以降をそろえる
        ll = np.asarray(LL["y_innov"]) if "y_innov" in LL else np.asarray(LL["y"])[:, :, 1:]   # (S, G, T-1)、列 t-1 が週 t
        lpd = np.asarray(logsumexp(ll, axis=0) - np.log(ll.shape[0]))           # (G, T-1)
        cells = ho[:, 1:]
        out.update(lpd_ho=np.where(cells, lpd, np.nan), ho_mask=ho)
        # D-6 用：標準化した革新 η̂ の事後平均（学習の週・外部の週の両方。外部の週は学習の事後標本による予測残差）
        sub2 = {k: v[::20] for k, v in post.items()} if "y_innov" in LL else None  # 200 標本
        if sub2 is not None:
            eta = Predictive(mm.model, sub2, return_sites=["eta_std"])(jax.random.PRNGKey(5), **dict(args_p, keep_mu=True), y=y)["eta_std"]
            out["eta_std_mean"] = np.asarray(eta).mean(0)                       # (G, T-1)、列 t-1 が週 t
        msg += f"。外部 {int(cells.sum())} 週の一歩先の対数予測密度の和 {np.nansum(np.where(cells, lpd, np.nan)):.1f}"
    # 当てはめ・予測の値（事後平均）：R²・調整済み R²・外部の 13 週の誤差の計算用（2026-12-01、照井先生の指摘「精度の改善を示す」）
    sub3 = {k: v[::10] for k, v in post.items()}                                  # 400 標本
    args_q = dict(args); args_q["mask"] = mask_full
    pq = Predictive(mm.model, sub3, return_sites=["pred1", "mu"])(jax.random.PRNGKey(7), **dict(args_q, keep_mu=True), y=y)
    out.update(pred1_mean=np.asarray(pq["pred1"]).mean(0), mu_mean=np.asarray(pq["mu"]).mean(0), y_obs=np.asarray(y), mask_full=mask_full,
               ybar=np.asarray(P["ybar"]))
    np.savez_compressed(f"results/phase5_spec_{spec}_{mode}.npz", **out)
    print(msg, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], *(int(x) for x in a[2:4]))
