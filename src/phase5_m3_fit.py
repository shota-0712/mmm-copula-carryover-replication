"""M3-3・M3-4：Hill・Adstock・AR(1)・階層 β の NumPyro MMM に媒体別の制御項を足す。docs/design/design_dynamic_copula_step3f.md §12。
使い方：PYTHONPATH=src python src/phase5_m3_fit.py <variant> [warmup samples chains]
variant：
  M3-3      β は媒体ごとに全系列共通（common_beta）、補正なし
  M3-3cf    M3-3 + 制御項
  M3-4      β_{m,g} の対数正規の階層、補正なし
  M3-4cf    M3-4 + 制御項（主）
  M3-4cf-dm / M3-4cf-dp   M3-4cf で δ = −0.25 / +0.25（方法 A：δ を固定して再推定）
  M3-4cf-raw              M3-4cf で制御項を正規化した売上の単位で置く（既定は ξ の尺度で標準化した単位）
標本は M3-2 と同じ 65 系列、媒体は 5 つ（paid_search, shopping, pmax, facebook, instagram）。ベースライン・誤差は M2 と同じ
（AR(1) は構造誤差 ε = y − ベースライン − 媒体の項に掛かるので、ベースラインも正確に準差分される）。
制御項：I_im = 1（9 割以上の週で支出、80 週以上）の組だけ、phase5_m3_multi.first_stage の Ĉ と ẑ（初めの 9 週は 0）。
λ・K・S は媒体ごとに全系列共通。λ の事前分布は M2 と同じ Beta(1, 3)（P(λ < 0.05) = 0.143）で、事後と並べて出す。
"""
import sys
import time

sys.path.insert(0, "src")
import numpyro

numpyro.set_host_device_count(4)
import jax
import numpy as np
import pandas as pd
from numpyro.infer import MCMC, NUTS

import phase5_m3_multi as P3
from common.fx import FX
from common.weekly import RAW, load_weekly
from mmm import model as mm

VARIANTS = {
    "M3-3": dict(common_beta=True), "M3-3cf": dict(common_beta=True, cf=True),
    "M3-4": dict(), "M3-4cf": dict(cf=True),
    "M3-4cf-dm": dict(cf=True, delta=-0.25), "M3-4cf-dp": dict(cf=True, delta=0.25),
    "M3-4cf-raw": dict(cf=True, cf_units="raw"),
    "M3-4cf-dp-seed3": dict(cf=True, delta=0.25, seed=3),     # M3-4cf-dp が収束しなかった（発散 432、R̂ 1.41）ための再実行
    "M3-4cf-s05": dict(cf=True, s_min=0.5), "M3-4-s05": dict(s_min=0.5),   # Hill の S ≥ 0.5（paid_search の S ≈ 0.1 の確認）
}


def build():
    w = load_weekly().sort_values(["mmm_timeseries_id", "week"])
    keep = [sid for sid, d in w.groupby("mmm_timeseries_id") if P3.ok_media(d).any()]
    w = w[w.mmm_timeseries_id.isin(keep)]
    P = mm.to_panel(w, media=P3.MEDIA)
    G, T, M = P["u"].shape
    cf = np.zeros((G, T, M)); cfz = np.zeros((G, T, M)); I = np.zeros((G, M), bool)
    for g, (sid, d) in enumerate(w.groupby("mmm_timeseries_id", sort=True)):
        assert sid == P["ids"][g]
        I[g] = P3.ok_media(d); n = len(d)
        tc = ((d.week - P3.T0).dt.days // 7).to_numpy(); y = d.rev.to_numpy() / d.rev.mean()
        for j, m in enumerate(P3.MEDIA):
            if I[g, j]:
                C, z = P3.first_stage(P3.norm_u(d[m].to_numpy().astype(float)), y, tc)
                cf[g, P3.L0:n, j] = C; cfz[g, P3.L0:n, j] = z
    return w, P, cf, cfz, I


def main(variant, warmup=1000, samples=1000, chains=4):
    opt = dict(VARIANTS[variant])
    _, P, cf, cfz, I = build()
    G, T, M = P["u"].shape
    kw = dict(common_beta=opt.get("common_beta", False), s_min=opt.get("s_min", 0.0))
    if opt.get("cf"):
        kw.update(cf=cf, cfz=cfz, cf_delta=opt.get("delta", 0.0), cf_units=opt.get("cf_units", "std"))
    t0 = time.time()
    mcmc = MCMC(NUTS(mm.model, target_accept_prob=0.95), num_warmup=warmup, num_samples=samples, num_chains=chains, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(opt.get("seed", 2)), **mm.model_args(P, "M2", **kw), y=np.where(P["mask"], P["y"], 0.0), extra_fields=("diverging",))
    post = jax.block_until_ready(mcmc.get_samples())
    keys = [k for k in ("lam", "K", "S", "a1", "eta", "rho", "nu", "gamma_cf") if k in post]
    summ = numpyro.diagnostics.summary({k: v for k, v in mcmc.get_samples(group_by_chain=True).items() if k in keys + ["beta", "sigma"]})
    div = int(mcmc.get_extra_fields()["diverging"].sum())
    rhat = max(float(np.nanmax(v["r_hat"])) for v in summ.values())
    ess = min(float(np.nanmin(v["n_eff"])) for v in summ.values())
    print(f"{variant}：系列 {G}、推定時間 {time.time() - t0:.0f} 秒。発散 {div}, 最大 R̂ {rhat:.3f}, 最小 ESS {ess:.0f}", flush=True)
    sub = {k: np.asarray(v)[:: max(len(post["lam"]) // 400, 1)] for k, v in post.items()}
    mr = mm.mroas(sub, P)                                                       # (S, G, M)
    cur = pd.read_csv(RAW, usecols=["MMM_TIMESERIES_ID", "CURRENCY_CODE"]).drop_duplicates("MMM_TIMESERIES_ID") \
        .set_index("MMM_TIMESERIES_ID").CURRENCY_CODE.reindex(P["ids"])
    fx = cur.map(FX).to_numpy()
    n = P["mask"].sum(1); tt = np.arange(T)[None, :]
    inW = (tt >= (n - mm.L - 52)[:, None]) & (tt < (n - mm.L)[:, None]) & P["mask"]
    spend_usd = (P["A"] * inW[..., None]).sum(1) * fx[:, None]
    rows = []
    for m in range(M):
        ok = P["has"][:, m] & (spend_usd[:, m] > 0)
        wgt = spend_usd[ok, m] / spend_usd[ok, m].sum()
        r = dict(variant=variant, media=P3.SHORT[m], n_series=int(ok.sum()), n_series_I=int(I[:, m].sum()))
        for k in ("lam", "K", "S", "a1", "eta", "gamma_cf"):
            if k in post:
                q = np.quantile(np.asarray(post[k][:, m]), [0.05, 0.5, 0.95]); r.update({f"{k}_q05": q[0], f"{k}_q50": q[1], f"{k}_q95": q[2]})
        r["lam_post_lt005"] = float((np.asarray(post["lam"][:, m]) < 0.05).mean()); r["lam_prior_lt005"] = 1 - 0.95**3
        for name, v in [("mROAS_spendw", (mr[:, ok, m] * wgt).sum(1)), ("mROAS_mean", np.nanmean(mr[:, ok, m], 1)),
                        ("mROAS_I1_mean", np.nanmean(mr[:, ok & I[:, m], m], 1)), ("mROAS_I0_mean", np.nanmean(mr[:, ok & ~I[:, m], m], 1))]:
            q = np.nanquantile(v, [0.05, 0.5, 0.95]); r.update({f"{name}_q05": q[0], f"{name}_q50": q[1], f"{name}_q95": q[2]})
        rows.append(r)
    res = pd.DataFrame(rows).assign(rho_q50=float(np.median(post["rho"])), rho_q05=float(np.quantile(post["rho"], 0.05)),
                                    rho_q95=float(np.quantile(post["rho"], 0.95)), div=div, rhat=rhat, ess=ess, seconds=time.time() - t0,
                                    warmup=warmup, samples=samples, chains=chains)
    res.to_csv(f"results/phase5_{variant.lower()}_fit.csv", index=False)
    np.savez_compressed(f"results/phase5_{variant.lower()}_post.npz",
                        **{k: np.asarray(v) for k, v in post.items() if k not in ("z", "tau_raw", "trend_raw", "delta_raw")})
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(res.round(3).T.to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], *(int(x) for x in a[1:4]))
