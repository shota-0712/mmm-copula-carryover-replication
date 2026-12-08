# [replication package] Only file paths were changed in this file (no computation was changed):
#   SOURCE: the E2 run directory (originally results/e2_rho_sweep_20261207/run_664b12f3e8b4) is taken from $E2_SOURCE_DIR,
#           else the run_* directory under results/e2_rho_sweep_20261207/ that contains per_fit.csv (the hash differs by machine).
#   PREREG: docs/design/e2_ladder_prereg_20261208.md -> preregistration/e2_ladder_prereg_20261208.md.
"""E2L：事前登録 docs/design/e2_ladder_prereg_20261208.md の段階比較。
実行例: .venv_mmm15/bin/python src/e2_ladder_run.py run --jobs 4
smoke/test は比・差を計算・表示しない。本番は O1 の対照確認を先に行う。
"""
import argparse
import inspect
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import e1e2_common as CM  # numpy より前：BLAS を 1 スレッドに固定
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy import stats
import e2_rho_sweep_run as E2
import mcmc_posctrl as MP
from mcmc_posctrl import (KCFG, VARIANT_NONE, VARIANT_COP, L_MAX,
                          SAMPLER, KEEP_EVERY, lag_stack, effect_np, kalman_np)
from e1_bsens_run import first_stage_grid

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ["E2_SOURCE_DIR"]) if os.environ.get("E2_SOURCE_DIR") else (  # [replication] path only
    sorted((ROOT / "results/e2_rho_sweep_20261207").glob("run_*/per_fit.csv"))[-1].parent
    if list((ROOT / "results/e2_rho_sweep_20261207").glob("run_*/per_fit.csv"))
    else ROOT / "results/e2_rho_sweep_20261207/run_664b12f3e8b4")
PREREG = ROOT / "preregistration/e2_ladder_prereg_20261208.md"  # [replication] path only
STAGES = ("O1", "O2", "O2w", "O3", "O4a", "O4p", "M1", "M2", "M3")
CONTRASTS = (("O2", "O1"), ("O3", "O2"), ("O4a", "O3"), ("O4p", "O4a"),
             ("M2", "M1"), ("M2", "M3"), ("M2", "O4p"))
ARMS = ("NONE", "C", "U0")


def fit_k2_fixed(y, raw, inW, EV0, FO, C=None, variant=VARIANT_NONE, E=None, sampler=None):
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
        # M3 の唯一のモデル差分：alpha・lam を登録の真値の定数にする。
        # Deterministic は既存の事後配列・診断・mROAS の処理をそのまま保つため。
        alpha = pm.Deterministic("alpha", pt.as_tensor(np.full(M, float(CM.load_cfg()[0]["E2"]["alpha"])))); lam = pm.Deterministic("lam", pt.as_tensor(np.full(M, float(CM.load_cfg()[0]["E2"]["lam"])))); beta = pm.HalfNormal("beta", sigma=prior_sigma, shape=M)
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
    # v1.1 のもう1つの差分：定数 alpha・lam を収束の診断から除く。
    summ = az.summary(PO, var_names=["beta", "sigma", "q", "gamma_event", "gamma_fourier"], round_to="none"); div = int(ds("sample_stats")["diverging"].sum())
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


def data_for(r, arm, cfg, g=None):
    """E2 と同じデータをそのまま返す。補正項だけは各段で指定する。"""
    g = E2.gen(r, cfg) if g is None else g
    method = "U0_NONE" if arm == "U0" else "NONE"
    data, _, m = E2.arm_data(r, 0.8, method, cfg, g)
    return data, m


def covariance(n, q, sigma):
    return (np.eye(n) * (q*q + 2*sigma*sigma)
            - (np.eye(n, k=1) + np.eye(n, k=-1)) * sigma*sigma)


def ols_design(g, stage, arm, cfg):
    columns = [np.ones(g["T"]), g["h"], g["FO"], g["EV"]]
    if arm == "C":
        columns.append(g["Z"] if stage == "O1" else E2.C_arm(g, "TRUEZ_C0", cfg))
    # W_of の列順：季節4・トレンド1・EV2。末尾の EV2 は追加しない。
    if stage == "O2w":
        fs = first_stage_grid(g["P"], g["Wm"], [0.0])
        if not fs["ok"] or fs["X"].shape[1] != 8:
            raise RuntimeError("O2w の第 1 段の列が登録と違う")
        columns.append(fs["X"][:, 1:6])
    return np.column_stack(columns)


def oracle_fit(r, stage, arm, cfg, g=None, raw_z_test=False):
    g = E2.gen(r, cfg) if g is None else g
    e = cfg["E2"]
    data, m = data_for(r, arm, cfg, g)
    o = np.log(data["y"] / e["sales_scale"])
    alpha, lam = e["alpha"], e["lam"]
    if stage in ("O1", "O2", "O2w"):
        design = ols_design(g, stage, arm, cfg)
        coef = np.linalg.lstsq(design, o - g["mu"], rcond=None)[0]
        beta = coef[1]
        gamma = coef[2 + g["FO"].shape[1] + g["EV"].shape[1]] if arm == "C" else np.nan
    else:
        L = cholesky(covariance(g["T"] - 1, e["q"], e["sigma"]), lower=True)
        whiten = lambda x: solve_triangular(L, np.diff(x, axis=0), lower=True)
        nuisance = np.column_stack([g["FO"], g["EV"]])
        if arm == "C":
            nuisance = np.column_stack([nuisance, g["Z"] if raw_z_test else E2.C_arm(g, "TRUEZ_C0", cfg)])
        w = whiten(nuisance)
        target = whiten(o)
        if stage in ("O4a", "O4p"):
            # FWL で同じ GLS RSS を評価。全格子を alpha, lam の昇順で固定する。
            grid = [(a / 100, e["lam"]) for a in range(96)] if stage == "O4a" else [
                (a / 100, l / 10) for a in range(96) for l in range(1, 101)]
            aa, ll = np.asarray(grid).T
            hs = effect_np(lag_stack(g["X"]), aa, ll).T
            hw = whiten(hs)
            hr = hw - w @ np.linalg.lstsq(w, hw, rcond=None)[0]
            yr = target - w @ np.linalg.lstsq(w, target, rcond=None)[0]
            norm = np.sum(hr * hr, axis=0)
            score = np.full(len(grid), np.inf)
            valid = norm > np.finfo(float).eps
            score[valid] = yr @ yr - (yr @ hr[:, valid])**2 / norm[valid]
            if stage == "O4p":
                # 登録 v1.2 の 3 節：RSS_Σ − 2 log p(a) − 2 log p(l)。白色化は真の Σ（q²・σ² を含む）なので、RSS_Σ はすでに −2 log 尤度 ＋ 定数（σ² で割らない）。
                score = score - 2 * stats.beta.logpdf(aa, 1, 3) - 2 * stats.gamma.logpdf(ll, 3, scale=1)
            k = int(np.argmin(score))
            alpha, lam = grid[k]
            h = hw[:, k]
        else:
            h = whiten(g["h"])
        coef = np.linalg.lstsq(np.column_stack([h, w]), target, rcond=None)[0]
        beta = coef[0]
        gamma = coef[-1] if arm == "C" else np.nan
    return dict(r=r, stage=stage, arm=arm, beta=float(beta), conv=True,
                gamma=float(gamma), alpha=alpha, lam=lam, mroas_P=np.nan, mroas_E=np.nan, m_true=m)


def reuse_inputs():
    paths = [SOURCE / "per_fit.csv", SOURCE / "provenance.json", PREREG]
    for r in range(200):
        for cell in ("NONE_0.8", "U0_NONE", "TRUEZ_C0_0.8"):
            p = SOURCE / "fits" / f"r{r:03d}_{cell}.json"
            paths.extend([p, Path(str(p) + ".meta.json")])
    return [str(p) for p in paths]


def reused_rows():
    """CSV を主の再利用元にする。CSV に無い gamma だけ JSON から取得する。"""
    d = pd.read_csv(SOURCE / "per_fit.csv")
    source_hash = SOURCE.name.removeprefix("run_")
    if json.loads((SOURCE / "provenance.json").read_text())["hash"] != source_hash:
        raise RuntimeError("E2 の元フォルダと来歴のハッシュが不一致")
    cfg, _ = CM.load_cfg()
    truth = {}
    for r in range(200):
        g = E2.gen(r, cfg)
        for arm in ("NONE", "U0"):
            truth[r, arm] = data_for(r, arm, cfg, g)[1]
    rows = []
    for stage in ("M1", "M2"):
        cells = {"NONE": "NONE@0.8", "U0": "U0_NONE"}
        if stage == "M2":
            cells["C"] = "TRUEZ_C0@0.8"
        for arm, cell in cells.items():
            sub = d[d.cell == cell].sort_values("r")
            if sub.r.tolist() != list(range(200)):
                raise RuntimeError(f"E2 の {cell} の反復が不完全")
            for x in sub.itertuples():
                p = SOURCE / "fits" / f"r{x.r:03d}_{cell.replace('@', '_')}.json"
                meta = json.loads(Path(str(p) + ".meta.json").read_text())
                if meta["hash"] != source_hash or CM.sha_file(p) != meta["sha256"]:
                    raise RuntimeError("E2 の再利用元が破損")
                rec = json.loads(p.read_text())
                m = truth[x.r, "U0" if arm == "U0" else "NONE"]
                np.testing.assert_allclose([x.m_true, rec["m_true"]], m, rtol=1e-12, atol=0)
                if rec["r"] != x.r or rec["cell"] != cell or rec["conv"] != x.conv:
                    raise RuntimeError("E2 の CSV と保存した当てはめが不一致")
                if rec["attempts"][0]["sampler"]["random_seed"] != 10000 + x.r:
                    raise RuntimeError("E2 の seed が登録と不一致")
                if x.conv:
                    md = rec["media"][0]
                    for col, key in (("beta", "beta_med"), ("alpha", "alpha_med"),
                                     ("lam", "lam_med"), ("mP", "mP_med"), ("mE", "mE_med")):
                        np.testing.assert_allclose(getattr(x, col), md[key], rtol=1e-12)
                rows.append(dict(r=x.r, stage=stage, arm=arm, beta=x.beta, conv=bool(x.conv),
                                 gamma=rec["gcop"][0] if x.conv and rec["gcop"] else np.nan,
                                 alpha=x.alpha, lam=x.lam, mroas_P=x.mP, mroas_E=x.mE, m_true=x.m_true,
                                 seconds=x.seconds, reused=True))
    return rows


def fit_job(args):
    r, stage, arm, cfg, outdir, h, smoke = args
    t0 = time.monotonic()
    g = E2.gen(r, cfg)
    data, m = data_for(r, arm, cfg, g)
    C = None
    if arm == "C":
        C = g["Z"][:, None] if stage == "M1" else E2.C_arm(g, "TRUEZ_C0", cfg)
    seeds = (10000 + r, 20000 + r) if stage == "M1" else (30000 + r, 40000 + r)
    path = str(Path(outdir) / "fits" / f"r{r:03d}_{stage}_{arm}.json")
    key = CM.sha_bytes(h, stage, arm, r, seeds, CM.sha_array(*data.values()), CM.sha_array(C))
    done = CM.job_done(path, key, h)
    if done is not None:
        return done
    fn = MP.fit_k2 if stage == "M1" else fit_k2_fixed
    f, attempts = CM.fit_with_retry(fn, dict(data, C=C, variant="kflogcg"),
                                   cfg, seeds, smoke, path + ".state.json")
    rec = dict(r=r, stage=stage, arm=arm, conv=bool(attempts[-1]["ok"]),
               beta=np.nan, gamma=np.nan, alpha=np.nan, lam=np.nan, mroas_P=np.nan, mroas_E=np.nan,
               m_true=m, seconds=time.monotonic() - t0, attempts=attempts, reused=False)
    if f is not None and (rec["conv"] or smoke):   # 不収束は E2 の再利用分と同じく NaN のまま
        for name in ("beta", "alpha", "lam"):
            rec[name] = float(np.median(f[name][0]))
        rec["mroas_P"] = float(np.median(f["mP"][0]))
        rec["mroas_E"] = float(np.median(f["mE"][0]))
        rec["gamma"] = float(np.median(f["gcop"][0])) if C is not None else np.nan
    CM.save_job(path, rec, key, h)
    Path(path + ".state.json").unlink(missing_ok=True)
    return rec


def paired(d, stage):
    x = d[(d.stage == stage) & d.conv & np.isfinite(d.beta)]
    return x.pivot(index="r", columns="arm", values="beta").reindex(columns=ARMS).dropna().sort_index()


def components(x):
    a = x.to_numpy()
    return a[:, 1] - a[:, 2], a[:, 0] - a[:, 2]


def denominator_control(x, stage):
    num, den = components(x)
    n = len(x)
    mean = den.mean() if n else np.nan
    half = stats.t.ppf(1 - .05 / 50, n - 1) * stats.sem(den) if n >= 2 else np.nan
    lo, hi = mean - half, mean + half
    ok = bool(n >= 160 and np.isfinite(lo) and lo > 0)
    return dict(quantity=f"positive_{stage}", kind="positive_control", n=n,
                estimate=mean, lo=lo, hi=hi, mean_d=num.mean() if n else np.nan,
                mean_d_N=mean, judgment="正の対照 PASS" if ok else "判定不能",
                reason="" if ok else "分母のt区間下端が正でない、または160反復未満",
                reference="既知（参照）" if stage == "M2" else ""), ok


def contrast_judgment(point, lo, hi):
    if lo <= 0 <= hi:
        return "この変更の寄与は示されない"
    if lo > 0 and point >= .2:
        return "この変更が偏りを増やす"
    if hi < 0 and point <= -.2:
        return "この変更が偏りを減らす"
    if abs(point) < .2:
        return "動かすが小さい（増やす向き）" if lo > 0 else "動かすが小さい（減らす向き）"
    return "判定不能"


def inference(d):
    """各差は両段共通の収束反復で再計算し、同じ抽出添字を使う。"""
    rows = []
    xs = {s: paired(d, s) for s in STAGES}
    controls = {s: denominator_control(xs[s], s) for s in STAGES}
    specs = [(s, None) for s in STAGES] + list(CONTRASTS)
    for i, (a, b) in enumerate(specs):
        x = xs[a]
        if b:
            common = x.index.intersection(xs[b].index).sort_values()
            x, y = x.loc[common], xs[b].loc[common]
        n = len(x)
        num, den = components(x)
        row = dict(quantity=f"{a}-{b}" if b else a, kind="difference" if b else "ratio",
                   n=n, estimate=np.nan, lo=np.nan, hi=np.nan, judgment="判定不能",
                   mean_d=num.mean() if n else np.nan, mean_d_N=den.mean() if n else np.nan,
                   mean_d_b=np.nan, mean_d_N_b=np.nan, seed=20261222 + i,
                   reference="既知（参照）" if a == "M2" or b == "M2" else "", reason="")
        if b:
            num_b, den_b = components(y)
            row.update(mean_d_b=num_b.mean() if n else np.nan, mean_d_N_b=den_b.mean() if n else np.nan)
        if n < 160:
            row["reason"] = "共通反復が160未満"
        elif not controls[a][1] or (b and not controls[b][1]):
            row["reason"] = "関係する段の正の対照が不成立"
        else:
            indices = np.random.default_rng(20261222 + i).integers(0, n, size=(20000, n))
            dn = den[indices].mean(axis=1)
            invalid = (dn <= 0).any() or den.mean() <= 0
            if b:
                dn_b = den_b[indices].mean(axis=1)
                invalid = invalid or (dn_b <= 0).any() or den_b.mean() <= 0
            if invalid:
                row["reason"] = "分母が0以下の再抽出または点推定"
                rows.append(row)
                continue
            point = num.mean() / den.mean()
            boot = num[indices].mean(axis=1) / dn
            if b:
                point -= num_b.mean() / den_b.mean()
                boot -= num_b[indices].mean(axis=1) / dn_b
            if np.isfinite(point) and np.isfinite(boot).all():
                lo, hi = np.percentile(boot, [100 * .05 / 50, 100 * (1 - .05 / 50)], method="linear")
                verdict = contrast_judgment(point, lo, hi) if b else "区間を報告"
                row.update(estimate=point, lo=lo, hi=hi, judgment=verdict)
            else:
                row["reason"] = "非有限の推定値"
        rows.append(row)
    return pd.DataFrame(rows + [controls[s][0] for s in STAGES])


def positive_control(table):
    x = table.set_index("quantity").loc["O1"]
    return bool(x.n >= 160 and -.1 <= x.lo <= 0 <= x.hi <= .1)


def interpretations(table):
    """登録5節4(a)〜(d) は独立に判定し、(e) の累積は自動化しない。"""
    t = table.set_index("quantity")
    moved = lambda name: name in t.index and t.loc[name, "judgment"] == "この変更が偏りを増やす"
    unavailable = lambda name: name not in t.index or t.loc[name, "judgment"] == "判定不能"
    inside = lambda name, bound: name in t.index and t.loc[name, "lo"] >= -bound and t.loc[name, "hi"] <= bound
    messages = []
    if moved("O2-O1") and moved("M2-M1"):
        messages.append("(a) 残差化が原因の1つ（最小二乗と本番の両方）")
    elif moved("O2-O1") or moved("M2-M1"):
        hit = "O2-O1" if moved("O2-O1") else "M2-M1"
        other = "M2-M1" if hit == "O2-O1" else "O2-O1"
        messages.append(f"(a) 残差化：{hit} で増加、他方は判定不能" if unavailable(other) else
                        f"(a) 残差化の影響は推定量によって違う（相互作用、{hit} で増加）")
    if moved("O3-O2"):
        messages.append("(b) 未知の局所水準を差分で扱うことと残差化の相互作用が原因の1つ（生のZ・真のα・λでは未知の水準だけでは偏らない）")
    hits = [name for name in ("O4a-O3", "O4p-O4a", "M2-M3") if moved(name)]
    if hits:
        messages.append("(c) 非線形の母数の推定が原因の1つ：" + ", ".join(hits))
    if moved("M2-O4p"):
        messages.append("(d) 罰則つき最小二乗から本番MCMCへの移行に残りがある（q・σの推定、事後中央値とMAP、初期値の事前分布、β≥0、標本の少なさを切り分けない）")
    for a, b in CONTRASTS:
        name = f"{a}-{b}"
        if name in t.index and t.loc[name, "judgment"] == "この変更が偏りを減らす":
            messages.append(f"相殺する向きの要因：{name}")
    if any(unavailable(s) for s in ("M1", "M2", "M3", "M2-M1", "M2-M3", "M2-O4p")):
        messages.append("本番での確認は判定不能の段がある：Oの段の(a)〜(c)と区別する")
    if inside("O2w", .2) and "O2" in t.index and np.isfinite(t.loc["O2", "lo"]) and not inside("O2", .2):
        messages.append("残差化の偏りは、第1段の列を第2段に入れると消える")
    return dict(conclusions=messages,
                limitation="段の順番で寄与は変わりうる（相互作用）。登録の順番を固定した。",
                branch_e="累積の分岐(e)は自動判定しない。")


def save_csv(rows, path):
    d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    tmp = str(path) + ".tmp"
    d.to_csv(tmp, index=False)
    os.replace(tmp, path)


def summarize(outdir, h):
    pv = json.loads((Path(outdir) / "provenance.json").read_text())
    if pv["mode"] != "production":
        raise RuntimeError("smoke は比を計算しない")
    recs = CM.load_done(str(outdir), h)
    rows = reused_rows() + [row for rec in recs for row in (rec["rows"] if "rows" in rec else [rec])]
    d = pd.DataFrame(rows)
    save_csv(d.drop(columns=["attempts"], errors="ignore"), Path(outdir) / "per_fit.csv")
    # O1 が通らなければほかの判定を出さない。
    first = inference(d[d.stage == "O1"])
    if first.empty or not positive_control(first):
        save_csv(first, Path(outdir) / "ratios.csv")
        CM.write_json(dict(reason="O1 の検算（登録 5 節 1）が不成立"), str(Path(outdir) / "stopped.json"))
        return False
    table = inference(d)
    table.loc[table.quantity == "O1", "judgment"] = "O1 検算 PASS"
    save_csv(table, Path(outdir) / "ratios.csv")
    CM.write_json(interpretations(table), str(Path(outdir) / "judgments.json"))
    desc = []
    for stage in STAGES:
        ids = paired(d, stage).index
        x = d[(d.stage == stage) & (d.arm == "C") & d.r.isin(ids)]
        row = dict(stage=stage, n=len(x), beta_error=(x.beta - .5).mean())
        if stage in ("O4a", "O4p"):   # 登録 4 節：α̂・λ̂ の分布と格子の端に張り付いた割合
            for name in ("alpha", "lam"):
                for q, label in ((.05, "p05"), (.5, "median"), (.95, "p95")):
                    row[f"{name}_{label}"] = x[name].quantile(q)
            row["edge_share"] = float(((x.alpha <= 0) | (x.alpha >= .95) | (x.lam <= .1) | (x.lam >= 10)).mean())
        if stage.startswith("M"):
            row["mroasP_error"] = (x.mroas_P - x.m_true).mean()
            row["mroasE_error"] = (x.mroas_E - x.m_true).mean()
            for name in ("gamma", "alpha", "lam"):
                for q, label in ((.05, "p05"), (.5, "median"), (.95, "p95")):
                    row[f"{name}_{label}"] = x[name].quantile(q)
        desc.append(row)
    save_csv(desc, Path(outdir) / "descriptive.csv")
    return True


def setup(smoke, explicit=None):
    cfg, raw = CM.load_cfg()
    mode = "smoke" if smoke else "production"
    inputs = reuse_inputs()
    h = CM.run_hash(__file__, inputs, mode, extra={
        f: CM.sha_file(ROOT / "src" / f) for f in ("e2_rho_sweep_run.py", "e1_bsens_run.py")})
    outdir = Path(explicit) if explicit else ROOT / "results/e2_ladder_20261208" / f"run_{h}"
    meta = dict(mode=mode, commit=CM.git_commit(), cfg_hash=CM.sha_bytes(raw),
                e2_source=str(SOURCE / "per_fit.csv"), versions=CM.versions(),
                inputs={p: CM.sha_file(p) for p in inputs},
                interpretations=["登録 v1.1", "O2w の追加 5 列（季節 4・トレンド 1）は 3 腕共通", "段間差は両段の共通の収束反復で再計算",
                                 "5節4(e) の累積は自動判定しない"])
    CM.prepare_outdir(str(outdir), h, meta, explicit is not None)
    (outdir / "fits").mkdir(exist_ok=True)
    return cfg, h, outdir


def execute(smoke, jobs, explicit=None):
    t0 = time.monotonic()
    cfg, h, outdir = setup(smoke, explicit)
    CM.check_stop(str(outdir), False)
    CM.disk_guard()
    if not smoke:
        # O1 を 200 反復そろえて正の対照を先に判定。失敗なら M を始めない。
        for stage in STAGES[:6]:   # O1, O2, O2w, O3, O4a, O4p（v1.1）
            path = str(outdir / "fits" / f"{stage}.json")
            key = CM.sha_bytes(h, stage)
            rec = CM.job_done(path, key, h)
            if rec is None:
                rows = []
                for r in range(200):
                    g = E2.gen(r, cfg)
                    rows.extend(oracle_fit(r, stage, arm, cfg, g) for arm in ARMS)
                rec = dict(rows=rows)
                CM.save_job(path, rec, key, h)
            if stage == "O1" and not positive_control(inference(pd.DataFrame(rec["rows"]))):
                summarize(outdir, h)
                raise RuntimeError("O1 の検算が不成立。ほかの判定を出さず停止")
            print(f"{stage}: 保存完了", flush=True)
    rows = []
    pool = ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=20)   # E2 と同じく 20 当てはめごとにワーカーを作り直す
    try:
        for start in range(0, 1 if smoke else 200, 40):
            work = [(r, stage, arm, cfg, str(outdir), h, smoke)
                    for r in range(start, 1 if smoke else start + 40)
                    for stage, arm in (("M1", "C"), ("M3", "NONE"), ("M3", "C"), ("M3", "U0"))]
            for rec in pool.map(fit_job, work):
                rows.append(rec)
                print(f"r={rec['r']} {rec['stage']}/{rec['arm']}: {rec['seconds']:.2f}秒 conv={rec['conv']}", flush=True)
                CM.disk_guard("当てはめ後")
            if not smoke:
                # 登録 6 節（v1.1）：新しく回す 4 セル（M1_C・M3_NONE・M3_C・M3_U0）だけの累計を 40 反復ごとに点検。
                check = pd.DataFrame(rows)
                failure = check.groupby(["stage", "arm"]).conv.apply(lambda x: 1 - x.mean())
                if (failure > .20).any():
                    CM.write_json(dict(reason="40反復ごとの失敗率が20%超", repetitions=start + 40,
                                       failure={f"{k[0]}_{k[1]}": float(v) for k, v in failure.items()}), str(outdir / "stopped.json"))
                    save_csv(check.drop(columns=["attempts"], errors="ignore"), outdir / "per_fit.csv")
                    raise RuntimeError("収束の停止条件に到達")
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)   # ディスクの残りの停止などで、残りの当てはめを即座に打ち切る
        raise
    pool.shutdown()
    if smoke:
        save_csv(pd.DataFrame(rows).drop(columns=["attempts"]), outdir / "per_fit.csv")
        errors = [a["error"] for x in rows for a in x["attempts"] if a["error"]]
        if errors or not all(np.isfinite(x["beta"]) and np.isfinite(x["mroas_P"]) for x in rows):
            raise RuntimeError(f"smoke の実行失敗: {errors}")
        print(f"smoke PASS: {len(rows)} 当てはめ、収束 {sum(x['conv'] for x in rows)}/{len(rows)}（短い鎖は本番の収束保証なし）")
    else:
        summarize(outdir, h)
    print(f"所要時間 {time.monotonic() - t0:.2f}秒; 出力 {outdir}", flush=True)


def test():
    t0 = time.monotonic()
    cfg, _ = CM.load_cfg()
    g = E2.gen(0, cfg)
    data, _ = data_for(0, "NONE", cfg, g)
    expected, _, _ = E2.arm_data(0, .8, "NONE", cfg)
    hashes = {name: CM.sha_array(g[name]) for name in ("Z", "P", "h")}
    hashes["y"] = CM.sha_array(data["y"])
    again = E2.gen(0, cfg)
    assert hashes == dict(y=CM.sha_array(expected["y"]), **{name: CM.sha_array(again[name]) for name in ("Z", "P", "h")})
    # 保存した E2 の job_key にも一致することを検証（生成コード同士だけの比較を避ける）。
    p = SOURCE / "fits/r000_NONE_0.8.json.meta.json"
    meta = json.loads(p.read_text())
    job = dict(r=0, cell="NONE@0.8")
    assert E2.job_key(job, data, None, cfg, meta["hash"]) == meta["job_key"]
    np.testing.assert_array_equal(g["D"][.8], g["Z"])
    print("DGP ハッシュ一致 PASS: " + json.dumps(hashes))
    design = ols_design(g, "O1", "C", cfg)
    coefs = np.r_[1., .5, cfg["E2"]["fourier_coefficients"], cfg["E2"]["event_coefficients"], .15]
    np.testing.assert_allclose(np.linalg.lstsq(design, design @ coefs, rcond=None)[0], coefs, atol=1e-12)
    synthetic = dict(g)
    synthetic["ys"] = lambda U: (cfg["E2"]["sales_scale"] * np.exp(g["mu"] + design @ coefs), None, np.nan)
    result = oracle_fit(0, "O1", "C", cfg, synthetic)
    np.testing.assert_allclose([result["beta"], result["gamma"]], [.5, .15], atol=1e-12)
    d2w = ols_design(g, "O2w", "C", cfg)
    assert d2w.shape[1] == design.shape[1] + 5 and np.linalg.matrix_rank(d2w) == d2w.shape[1]
    r2w = oracle_fit(0, "O2w", "C", cfg, synthetic)
    np.testing.assert_allclose(r2w["beta"], .5, atol=1e-10)
    flat = dict(synthetic); flat["mu"] = np.full(g["T"], cfg["E2"]["level0"])
    flat["ys"] = lambda U: (cfg["E2"]["sales_scale"] * np.exp(flat["mu"] + design @ coefs), None, np.nan)
    r3 = oracle_fit(0, "O3", "C", cfg, flat, raw_z_test=True)
    np.testing.assert_allclose([r3["beta"], r3["gamma"]], [.5, .15], atol=1e-10)
    print("雑音なしの合成データで O1・O2w・生の Z の O3 が β=0.5 を回復 PASS（O2w の列はフルランク）")
    n = g["T"]
    D = np.diff(np.eye(n), axis=0)
    A = np.tril(np.ones((n, n)))
    A[:, 0] = 0  # 初期水準は固定、革新は第 2 週から。
    e = cfg["E2"]
    cov = covariance(n - 1, e["q"], e["sigma"])
    np.testing.assert_allclose(cov, D @ (e["q"]**2 * A @ A.T + e["sigma"]**2 * np.eye(n)) @ D.T, atol=1e-15)
    cholesky(cov, lower=True)
    print("GLS 共分散の形・正定値 PASS")
    # O4p の目的関数の検算（v1.2）：白色化した RSS_Σ は −2 log N(Δe; 0, Σ) と定数差で一致する（σ² で割らない）
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(0); de = rng.standard_normal(n - 1)
    Lc = cholesky(cov, lower=True); z = solve_triangular(Lc, de, lower=True)
    const = -2 * multivariate_normal(np.zeros(n - 1), cov).logpdf(de) - z @ z
    de2 = rng.standard_normal(n - 1); z2 = solve_triangular(Lc, de2, lower=True)
    np.testing.assert_allclose(-2 * multivariate_normal(np.zeros(n - 1), cov).logpdf(de2) - z2 @ z2, const, rtol=1e-9)
    for st in ("O4a", "O4p"):
        rr = oracle_fit(0, st, "C", cfg, g)
        assert np.isfinite(rr["beta"]) and 0 <= rr["alpha"] <= .95 and .1 <= rr["lam"] <= 10   # 値は表示しない
    print("O4p の目的関数（RSS_Σ は −2 log 尤度 ＋ 定数）・O4a/O4p の実行 PASS")
    # コピーの差分は関数名と alpha/lam の定数化だけ。行番号やコメントは比較しない。
    import ast
    original = ast.parse(inspect.getsource(MP.fit_k2)).body[0]
    fixed = ast.parse(inspect.getsource(fit_k2_fixed)).body[0]
    original.name = fixed.name
    # 既知の差分 2（登録 3 節）：M3 は収束の診断から alpha・lam を除く。原本側の var_names を同じにしてから比べる。
    for node in ast.walk(original):
        if isinstance(node, ast.List) and [getattr(e, "value", None) for e in node.elts][:2] == ["alpha", "lam"]:
            node.elts = node.elts[2:]
    for fn in (original, fixed):
        block = next(x for x in fn.body if isinstance(x, ast.With))
        block.body = block.body[2:]
    assert ast.dump(original) == ast.dump(fixed)
    print("M3 の写しの差分検査 PASS")
    assert len(reused_rows()) == 1000
    print("E2 再利用の列・件数・チェックサム・seed PASS")
    print(f"test PASS; 所要時間 {time.monotonic() - t0:.2f}秒")


def main():
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("test", "smoke", "run", "summarize"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--outdir")
    args = ap.parse_args()
    if not 1 <= args.jobs <= 4:
        ap.error("--jobs は 1〜4")
    if args.cmd == "test":
        test()
    elif args.cmd == "summarize":
        _, h, outdir = setup(False, args.outdir)
        if not summarize(outdir, h):
            raise SystemExit("O1 の検算が不成立")
        print("集計を保存しました")
    else:
        execute(args.cmd == "smoke", args.jobs, args.outdir)


if __name__ == "__main__":
    main()
