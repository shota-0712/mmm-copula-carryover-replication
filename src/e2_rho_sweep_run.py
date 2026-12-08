"""E2：129 週の本番 MCMC の人工データで ρ を動かし、命題 1 の予測がどこまで見えるかの本番 runner（2026-12-07）。
事前登録：docs/design/e2_rho_sweep_mcmc_prereg_20261207.md（9・10 節が優先）、configs/e1_e2_prereg_20261207.yaml の E2。
- DGP は登録 2 節（完全人工・1 媒体）。反復 r の乱数は SeedSequence([20261217, r])、全 ρ・全腕で広告・μ・観測雑音を共有し、ρ だけ変える。
- 腕：各 ρ ∈ {0, .3, .6, .8, .95} × {NONE, C0, Cphi}、反復ごとに U0_NONE（U = 0 の基準）、ρ = .8 の TRUEZ_C0（経験 P* を真の Z に替えた診断）、副の C_A（A_t の経験正規スコア、登録 11 節）× 5ρ。計 22 × 200 = 4,400。
- 推定は src/mcmc_posctrl.fit_k2（本番 K2・kflogcg）。seed 10000 + r、再試行 20000 + r（tune/draws 2000、target_accept .99）。
- 中止：20 反復ごとに、どれかのセル（ρ × 腕）の再試行後の失敗率（累計）が 20% を超えたら残りを回さない（smoke では無効）。効果では止めない。
使い方（リポジトリの根で。BLAS は自動で 1 スレッド）：
  .venv_mmm15/bin/python src/e2_rho_sweep_run.py test                   （DGP・第 1 段・判定の集計を偽のデータで検算。MCMC なし）
  .venv_mmm15/bin/python src/e2_rho_sweep_run.py smoke --jobs 4         （r = 0 の 17 当てはめ、短い鎖。results/e2_rho_sweep_20261207_smoke/）
  .venv_mmm15/bin/python src/e2_rho_sweep_run.py run --jobs 4           （本番 3,400 当てはめ。results/e2_rho_sweep_20261207/run_<hash>/。再開は同じコマンド）
  .venv_mmm15/bin/python src/e2_rho_sweep_run.py summarize [--smoke]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1e2_common as CM  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

OUT = "results/e2_rho_sweep_20261207"
OUT_SMOKE = "results/e2_rho_sweep_20261207_smoke"
RUNNER_DEPS = ["e1_bsens_run.py"]                        # 第 1 段の関数を共有する
ADD_CFG = "configs/e1_e2_ca_addendum_20261207.yaml"     # 追加の腕 C_A（登録 11 節）。走っている E1 の鍵を変えないよう別ファイル


def add_cfg():
    import yaml
    return yaml.safe_load(open(ADD_CFG))


def arms(cfg):
    E = cfg["E2"]; out = []
    for rho in E["rho_grid"]:
        for m in E["methods"]:
            out.append((float(rho), m))
    out.append((float("nan"), "U0_NONE"))
    out.append((float(E["oracle_diagnostic"]["rho"]), E["oracle_diagnostic"]["method"]))
    for rho in add_cfg()["E2"]["rho_grid"]:              # 副の腕 C_A（登録 11 節）
        out.append((float(rho), "C_A"))
    return out


REGISTERED_17 = lambda c: not c.startswith("C_A@")      # noqa: E731  中止の規則は登録の 17 セルだけ


def cell(rho, m):
    return m if m == "U0_NONE" else f"{m}@{rho:g}"


# ---------------------------------------------------------------- DGP（登録 2 節）
def gen(r, cfg):
    import semisynth_compare as SC
    from book_mmm_dyn_fit import effect_np, fourier, lag_stack
    E = cfg["E2"]; T = E["T"]; N = E["burn"] + T; phi = E["phi"]; s = np.sqrt(1 - phi ** 2)
    rng = np.random.default_rng(np.random.SeedSequence([E["seed_entropy"], r]))
    e = rng.standard_normal(N); v = rng.standard_normal(T); w = rng.standard_normal(T)
    Zf = lfilter([s], [1, -phi], e)                     # Z_t = φZ_{t−1} + √(1−φ²) e_t、0 から開始
    Z = Zf[-T:]
    D = {float(rho): lfilter([s], [1, -float(rho)], e)[-T:] for rho in E["rho_grid"]}   # D_t = ρD_{t−1} + (Z_t − φZ_{t−1})
    P = E["spend_scale"] * np.exp(E["spend_log_sd"] * Z)
    X = P / P.max(); XL = lag_stack(X)
    h = effect_np(XL, np.array([E["alpha"]]), np.array([E["lam"]]))[0]
    x1 = X * 1.01
    dh = effect_np(lag_stack(x1), np.array([E["alpha"]]), np.array([E["lam"]]))[0] - h
    mu = E["level0"] + E["q"] * np.cumsum(np.r_[0.0, v[1:]])
    eps = E["sigma"] * w
    dates = pd.Series(pd.date_range(E["start_date"], periods=T, freq="7D"))
    FO = fourier(dates); EV = np.zeros((T, 2))
    EV[45::52, 0] = 1; EV[49::52, 1] = 1
    base = mu + E["beta"] * h + FO @ np.array(E["fourier_coefficients"]) + EV @ np.array(E["event_coefficients"])
    Wm = SC.W_of(dates, np.arange(T).astype(float), EV)
    out = dict(Z=Z, D=D, P=P, X=X, h=h, dh=dh, mu=mu, eps=eps, FO=FO, EV=EV, Wm=Wm, base=base, T=T)

    def ys(U):
        y = E["sales_scale"] * np.exp(base + U + eps)
        Et = E["sales_scale"] * np.exp(base + U + E["sigma"] ** 2 / 2)
        m = float((Et * np.expm1(E["beta"] * dh)).sum() / (0.01 * P.sum()))
        return y, Et, m
    out["ys"] = ys
    return out


def C_arm(g, method, cfg):
    """第 1 段：E1 と同じ経験正規スコア・X・初週代入・第 2 週以降の固定 b 回帰。TRUEZ は P* を真の Z に替える（ほかは同じ）"""
    from e1_bsens_run import first_stage_grid
    if method in ("NONE", "U0_NONE"):
        return None
    if method == "C_A":                                  # A_t（既知の α、本番と同じ最大 8 週の正規化した持ち越し）の経験正規スコア
        import semisynth_compare as SC
        from book_mmm_dyn_fit import L_MAX, lag_stack
        a = float(cfg["E2"]["alpha"]); w = a ** np.arange(L_MAX); w = w / w.sum()
        A = lag_stack(g["X"]) @ w
        return SC.tr_norm(A - A.mean(), np.ones(len(A), bool))[:, None]
    fs = first_stage_grid(g["P"], g["Wm"], [0.0])
    if not fs["ok"]:
        raise RuntimeError(f"第 1 段の不成立：{fs['reason']}")
    X = fs["X"]
    if method == "TRUEZ_C0":
        Ps = g["Z"]; LP = np.r_[Ps[0], Ps[:-1]]; b = 0.0
    else:
        Ps, LP = fs["Ps"], fs["LP"]; b = 0.0 if method == "C0" else float(cfg["E2"]["phi"])
    a = np.linalg.lstsq(X[1:], Ps[1:] - b * LP[1:], rcond=None)[0]
    return (Ps - b * LP - X @ a)[:, None]


def arm_data(r, rho, method, cfg, g=None):
    g = g or gen(r, cfg)
    U = np.zeros(g["T"]) if method == "U0_NONE" else cfg["E2"]["confounding_coefficient"] * g["D"][float(rho)]
    y, Et, m = g["ys"](U)
    C = C_arm(g, method, cfg)
    return dict(y=y, raw=g["P"][:, None], inW=np.ones(g["T"], bool), EV0=g["EV"], FO=g["FO"], E=Et), C, m


# ---------------------------------------------------------------- 仕事
def job_list(R, cfg, outdir, h):
    jobs = []
    for r in range(R):                                   # 反復が外側：途中で止めても終わった反復はそろう
        for rho, m in arms(cfg):
            jobs.append(dict(r=r, rho=rho, method=m, cell=cell(rho, m), path=f"{outdir}/fits/r{r:03d}_{cell(rho, m).replace('@', '_')}.json"))
    return jobs


def job_key(job, data, C, cfg, h):
    E = cfg["E2"]
    return CM.sha_bytes(h, job["cell"], job["r"], CM.sha_array(data["y"], data["raw"], data["EV0"], data["FO"], data["E"]), CM.sha_array(C),
                        E["sampler_seed_base"] + job["r"], E["retry_seed_base"] + job["r"])


def run_job(args):
    job, cfg, h, smoke = args
    import mcmc_posctrl as MP
    data, C, m_true = arm_data(job["r"], job["rho"], job["method"], cfg)
    key = job_key(job, data, C, cfg, h)
    done = CM.job_done(job["path"], key, h)
    if done is not None:
        return done, "skip"
    E = cfg["E2"]; st = job["path"] + ".state.json"; t0 = time.time()
    f, att = CM.fit_with_retry(MP.fit_k2, dict(data, C=C, variant=cfg["variant"]), cfg,
                               (E["sampler_seed_base"] + job["r"], E["retry_seed_base"] + job["r"]), smoke, st)
    rec = dict(r=job["r"], rho=job["rho"], method=job["method"], cell=job["cell"], m_true=m_true, attempts=att, retried=len(att) > 1,
               conv=bool(att[-1]["ok"]), error=att[-1]["error"], seconds=time.time() - t0, media=None, gcop=None)
    if f is not None:
        rec["media"], rec["gcop"] = CM.summarize_fit(f, 1, att[-1]["sampler"]["chains"])
    CM.save_job(job["path"], rec, key, h)
    if os.path.exists(st):
        os.remove(st)
    return rec, "ok"


def the_hash(smoke):
    ex = {f: CM.sha_file(os.path.join(CM.SRC, f)) for f in RUNNER_DEPS}; ex[ADD_CFG] = CM.sha_file(ADD_CFG)
    return CM.run_hash(__file__, [], "smoke" if smoke else "production", extra=ex)


def execute(smoke, nproc, override_stop=False, outdir=None):
    from multiprocessing import get_context
    cfg, _ = CM.load_cfg(); E = cfg["E2"]
    mode = "smoke" if smoke else "production"; h = the_hash(smoke)
    explicit = outdir is not None
    outdir = outdir or f"{OUT_SMOKE if smoke else OUT}/run_{h}"
    CM.prepare_outdir(outdir, h, dict(experiment="E2", mode=mode, commit=CM.git_commit(), versions=CM.versions(), cfg=CM.CFG_PATH), explicit)
    CM.check_stop(outdir, override_stop)
    CM.disk_guard("開始前")
    os.makedirs(f"{outdir}/fits", exist_ok=True)
    R = 1 if smoke else E["repetitions"]
    js = job_list(R, cfg, outdir, h)
    nexp = add_cfg()["E2"]["fits_total"]
    if not smoke and len(js) != nexp:
        raise RuntimeError(f"当てはめの数 {len(js)} が登録の {nexp} と違う")
    CM.write_json(dict(hash=h, mode=mode, nproc=nproc, R=R, n_fits=len(js), start=time.strftime("%Y-%m-%d %H:%M:%S")),
                  f"{outdir}/run_meta_{int(time.time())}.json")
    print(f"E2 {mode}：hash {h}、反復 {R}、当てはめ {len(js)}、並列 {nproc}", flush=True)
    bs = E["diagnostic_batch_repetitions"]; nblk = (R + bs - 1) // bs; per = len(arms(cfg))
    left = {k: min(bs, R - k * bs) * per for k in range(nblk)}
    t0 = time.time(); recs = []; n = 0; checked = 0; stop = None; wall = cfg["resources"]["e2_wall_hours_max"] * 3600
    with get_context("spawn").Pool(nproc, maxtasksperchild=20) as pool:
        for rec, stt in pool.imap_unordered(run_job, [(j, cfg, h, smoke) for j in js], chunksize=1):
            n += 1; recs.append(rec); left[rec["r"] // bs] -= 1
            nf = sum(not x["conv"] for x in recs)
            print(f"{n}/{len(js)} r{rec['r']} {rec['cell']} {stt} conv={rec['conv']} 再試行={rec['retried']} {rec['seconds']:.0f} 秒"
                  f"（経過 {time.time() - t0:.0f} 秒、失敗 {nf}/{n}）", flush=True)
            while checked < nblk and left[checked] == 0:
                done = [x for x in recs if x["r"] // bs <= checked]
                cf = {}
                for x in done:
                    c = cf.setdefault(x["cell"], [0, 0]); c[0] += 1; c[1] += (not x["conv"])
                worst = max((v[1] / v[0], k) for k, v in cf.items() if REGISTERED_17(k))
                dg = dict(block=checked, n=len(done), cells={k: v for k, v in cf.items()}, worst_cell=worst[1], worst_rate=worst[0],
                          elapsed=time.time() - t0)
                with open(f"{outdir}/diag_blocks.jsonl", "a") as fh:
                    fh.write(json.dumps(dg) + "\n")
                checked += 1
                if not smoke and worst[0] > cfg["convergence"]["stop_failure_fraction"]:
                    stop = dict(reason="cell_failure_fraction", **dg)
            if stop is None and CM.free_gb() < CM.MIN_FREE_GB:
                stop = dict(reason="disk_free_below_min", free_gb=CM.free_gb())
            if stop is None and time.time() - t0 > wall:
                stop = dict(reason="wall_hours", elapsed=time.time() - t0)
            if stop is not None:
                CM.write_json(dict(stop, time=time.strftime("%Y-%m-%d %H:%M:%S")), f"{outdir}/stopped.json")
                print(f"中止：{stop['reason']}", flush=True); pool.terminate(); break
    print(f"終了：{time.time() - t0:.0f} 秒", flush=True)
    return outdir, h


# ---------------------------------------------------------------- 集計（登録 9.2 節）
ROWS = [  # (名前, [(腕, ρ)], 種類)
    ("below_phi_R0(.6)", [("C0", 0.6)], "neg"),
    ("above_phi_R0(.95)", [("C0", 0.95)], "pos"),
    ("zero_now_R0(.8)", [("C0", 0.8)], "zero"),
    ("zero_inn_Rphi(0)", [("Cphi", 0.0)], "zero"),
    ("pos_inn_Rphi(.95)", [("Cphi", 0.95)], "pos"),
    ("incr_inn_Rphi(.95)-Rphi(.3)", [("Cphi", 0.95), ("Cphi", 0.3)], "pos"),
]


def per_fit_table(recs, cfg):
    E = cfg["E2"]; rows = []
    for x in recs:
        md = (x["media"] or [{}])[0] if x["conv"] else {}
        rows.append(dict(r=x["r"], rho=x["rho"], method=x["method"], cell=x["cell"], conv=x["conv"], retried=x["retried"], error=bool(x["error"]),
                         seconds=x["seconds"], m_true=x["m_true"], beta=md.get("beta_med", np.nan), mP=md.get("mP_med", np.nan),
                         mP_lo=md.get("mP_lo90", np.nan), mP_hi=md.get("mP_hi90", np.nan), mE=md.get("mE_med", np.nan),
                         mE_lo=md.get("mE_lo90", np.nan), mE_hi=md.get("mE_hi90", np.nan), alpha=md.get("alpha_med", np.nan),
                         lam=md.get("lam_med", np.nan), beta_lt025=md.get("beta_frac_lt025", np.nan)))
    d = pd.DataFrame(rows)
    if len(d):
        d["beta_err"] = d.beta - E["beta"]; d["relP"] = d.mP / d.m_true - 1; d["relE"] = d.mE / d.m_true - 1; d["errP"] = d.mP - d.m_true
    return d


def _wide(d, col):
    ok = d[d.conv]
    return ok.pivot_table(index="r", columns="cell", values=col, aggfunc="first")


def _stats(x):
    x = np.asarray(x, float); n = len(x)
    return dict(n=n, mean=float(x.mean()) if n else np.nan, sd=float(x.std(ddof=1)) if n > 1 else np.nan,
                rmse=float(np.sqrt((x ** 2).mean())) if n else np.nan, mcse=float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan)


def tables(d, cfg):
    E = cfg["E2"]; out = []
    wb = _wide(d, "beta"); wrel = _wide(d, "relP")
    for rho in E["rho_grid"]:
        cs = [cell(rho, m) for m in E["methods"]]
        if not all(c in wb.columns for c in cs):
            for m in E["methods"]:
                out.append(dict(rho=rho, method=m, n_common=0)); continue
            continue
        com = wb[cs].dropna().index
        comU = com.intersection(wb["U0_NONE"].dropna().index) if "U0_NONE" in wb.columns else com[:0]
        for m in E["methods"]:
            c = cell(rho, m); row = dict(rho=rho, method=m, n_common=len(com), n_common_U0=len(comU))
            for k, v in _stats(wb.loc[com, c] - E["beta"]).items():
                row[f"beta_err_{k}"] = v
            for k, v in _stats(wb.loc[comU, c] - wb.loc[comU, "U0_NONE"]).items():
                row[f"d_{k}"] = v
            for k, v in _stats(wrel.loc[com, c]).items():
                row[f"relP_{k}"] = v
            if len(comU):
                for k, v in _stats(wrel.loc[comU, c] - wrel.loc[comU, "U0_NONE"]).items():
                    row[f"relP_minus_U0_{k}"] = v
            out.append(row)
    return pd.DataFrame(out)


def secondary(d, cfg):
    """副：方法別の全成功例（失敗数つき）、mE、90% 区間の被覆、α・λ の偏り、β < .025 の割合"""
    E = cfg["E2"]; out = []
    for c, g in d.groupby("cell"):
        ok = g[g.conv]
        out.append(dict(cell=c, n=len(g), n_conv=len(ok), n_fail=int((~g.conv).sum()), n_retried=int(g.retried.sum()),
                        beta_bias=ok.beta_err.mean(), beta_sd=ok.beta.std(ddof=1), relE_bias=ok.relE.mean(), relE_sd=ok.relE.std(ddof=1),
                        covP90=((ok.mP_lo <= ok.m_true) & (ok.m_true <= ok.mP_hi)).mean(), lenP90=(ok.mP_hi - ok.mP_lo).mean(),
                        covE90=((ok.mE_lo <= ok.m_true) & (ok.m_true <= ok.mE_hi)).mean(), lenE90=(ok.mE_hi - ok.mE_lo).mean(),
                        alpha_bias=ok.alpha.mean() - E["alpha"], lam_bias=ok.lam.mean() - E["lam"], beta_lt025=ok.beta_lt025.mean(),
                        m_true_min=g.m_true.min(), m_true_med=g.m_true.median(), sec_mean=g.seconds.mean()))
    return pd.DataFrame(out)


def judge(d, cfg):
    """主の 6 行の判定。共通反復は行ごと（当該の補正腕・同じ ρ の NONE・U0 が全部最終収束した r）。160 未満は判定不能"""
    E = cfg["E2"]; tol = E["relative_bias_tolerance"]; lev = 1 - E["family_alpha"] / E["inference_intervals"]
    wb = _wide(d, "beta"); out = []
    for i, (name, comps, kind) in enumerate(ROWS):
        need = sorted({cell(rho, m) for m, rho in comps} | {cell(rho, "NONE") for _, rho in comps} | {"U0_NONE"})
        row = dict(row=i, name=name, kind=kind, level=lev)
        if not all(c in wb.columns for c in need):
            out.append(dict(row, n_common=0, verdict="判定不能（収束・欠測）")); continue
        W = wb[need].dropna(); n = len(W); row["n_common"] = n
        if n < E["minimum_common_repetitions"]:
            out.append(dict(row, verdict="判定不能（収束・欠測）")); continue
        dN = {rho: (W[cell(rho, "NONE")] - W["U0_NONE"]).to_numpy() for _, rho in comps}
        dB = {(m, rho): (W[cell(rho, m)] - W["U0_NONE"]).to_numpy() for m, rho in comps}
        pc = {}
        for rho, x in dN.items():
            se = x.std(ddof=1) / np.sqrt(n); tq = stats.t.ppf(1 - (1 - lev) / 2, n - 1)
            pc[rho] = (x.mean() - tq * se, x.mean() + tq * se)
        row["posctrl"] = {f"{k:g}": v for k, v in pc.items()}
        if not all(lo > 0 for lo, _ in pc.values()):
            out.append(dict(row, verdict="判定不能（交絡の操作／検出の不足）")); continue

        def stat(idx):
            vals = []
            for m, rho in comps:
                den = dN[rho][idx].mean(axis=-1)
                vals.append((dB[(m, rho)][idx].mean(axis=-1), den))
            return vals
        pts = stat(np.arange(n)); Rhat = [a / b for a, b in pts]
        rng = np.random.default_rng(E["bootstrap_seed"] + i)
        idx = rng.integers(0, n, size=(E["bootstrap_repetitions"], n))
        bs = stat(idx)
        if any((b <= 0).any() for _, b in bs):
            out.append(dict(row, estimate=Rhat[0] if len(Rhat) == 1 else Rhat[0] - Rhat[1], verdict="判定不能（比の分母が非正の再抽出あり）")); continue
        Rb = [a / b for a, b in bs]
        est = Rhat[0] if len(Rhat) == 1 else Rhat[0] - Rhat[1]
        dist = Rb[0] if len(Rb) == 1 else Rb[0] - Rb[1]
        lo, hi = np.quantile(dist, [(1 - lev) / 2, 1 - (1 - lev) / 2])
        if kind == "neg":
            v = "支持" if hi < 0 else ("不一致" if lo > 0 else "保留")
        elif kind == "pos":
            v = "支持" if lo > 0 else ("不一致" if hi < 0 else "保留")
        else:
            v = "支持" if (lo >= -tol and hi <= tol) else ("不一致" if (lo > tol or hi < -tol) else "保留")
        out.append(dict(row, estimate=float(est), lo=float(lo), hi=float(hi), verdict=v))
    J = pd.DataFrame(out)
    vs = list(J.verdict)
    if all(v == "支持" for v in vs):
        overall = "登録した有限標本の6予測が支持"
    elif any(v == "不一致" for v in vs):
        overall = "該当予測の本番への外挿は支持されない：" + ",".join(J[J.verdict == "不一致"].name)
    else:
        overall = "部分的支持／保留"
    sign = bool(vs[0] == "支持" and vs[1] == "支持")
    return J, dict(overall=overall, sign_reversal_confirmed=sign)


def truez_diag(d, cfg):
    wb = _wide(d, "beta"); c0 = cell(0.8, "C0"); tz = cell(0.8, "TRUEZ_C0")
    if not all(c in wb.columns for c in (c0, tz, "U0_NONE", cell(0.8, "NONE"))):
        return dict(n=0)
    W = wb[[c0, tz, "U0_NONE", cell(0.8, "NONE")]].dropna()
    x = (W[tz] - W[c0]).to_numpy()
    den = (W[cell(0.8, "NONE")] - W["U0_NONE"]).mean()
    return dict(n=len(W), diff_mean=float(x.mean()) if len(x) else np.nan, diff_sd=float(x.std(ddof=1)) if len(x) > 1 else np.nan,
                R_truez=float((W[tz] - W["U0_NONE"]).mean() / den) if len(W) and den != 0 else np.nan)


def ca_table(d, cfg):
    """副：C_A の ρ ごとの β の偏り・SD・RMSE、U0 との差 d、比 R_CA(ρ)=mean(d_CA)/mean(d_N) と点ごとの 95% の対応ブートストラップ区間。
    共通反復は C_A・同じ ρ の NONE・U0 が全部収束した r（主の表の共通集合とは別）。主の判定・族には入れない"""
    E = cfg["E2"]; A = add_cfg()["E2"]; wb = _wide(d, "beta"); out = []
    for k, rho in enumerate(A["rho_grid"]):
        ca, nn = cell(rho, "C_A"), cell(rho, "NONE")
        row = dict(rho=rho, method="C_A")
        if not all(c in wb.columns for c in (ca, nn, "U0_NONE")):
            out.append(dict(row, n_common=0)); continue
        W = wb[[ca, nn, "U0_NONE"]].dropna(); n = len(W); row["n_common"] = n
        for kk, v in _stats(W[ca] - E["beta"]).items():
            row[f"beta_err_{kk}"] = v
        dC = (W[ca] - W["U0_NONE"]).to_numpy(); dN = (W[nn] - W["U0_NONE"]).to_numpy()
        for kk, v in _stats(dC).items():
            row[f"d_{kk}"] = v
        if n >= 2:
            row["R"] = float(dC.mean() / dN.mean()) if dN.mean() != 0 else np.nan
            rng = np.random.default_rng(A["bootstrap_seed"] + k); idx = rng.integers(0, n, size=(E["bootstrap_repetitions"], n))
            den = dN[idx].mean(1)
            if (den <= 0).any():
                row["R_note"] = "分母が非正の再抽出あり：区間は有限と報告しない"
            else:
                row["R_lo95"], row["R_hi95"] = np.quantile(dC[idx].mean(1) / den, [.025, .975])
        out.append(row)
    return pd.DataFrame(out)


def summarize(outdir, h, cfg):
    recs = CM.load_done(outdir, h)
    d = per_fit_table(recs, cfg)
    d.to_csv(f"{outdir}/per_fit.csv", index=False)
    tb = tables(d, cfg); tb.to_csv(f"{outdir}/main_by_rho.csv", index=False)
    sc = secondary(d, cfg); sc.to_csv(f"{outdir}/secondary_by_cell.csv", index=False)
    J, ov = judge(d, cfg); J.to_csv(f"{outdir}/judgement.csv", index=False)
    tz = truez_diag(d, cfg)
    ca = ca_table(d, cfg); ca.to_csv(f"{outdir}/ca_secondary_by_rho.csv", index=False)
    CM.write_json(dict(overall=ov, truez=tz, n_fits=len(d), n_conv=int(d.conv.sum()) if len(d) else 0), f"{outdir}/judgement_overall.json")
    return d, tb, sc, J, ov


# ---------------------------------------------------------------- 検算（MCMC なし）
def test():
    cfg, _ = CM.load_cfg(); E = cfg["E2"]
    g = gen(0, cfg); g2 = gen(0, cfg); g1 = gen(1, cfg)
    assert np.array_equal(g["P"], g2["P"]) and not np.array_equal(g["P"], g1["P"])
    assert np.allclose(g["D"][0.8], g["Z"], atol=1e-12)                       # ρ = φ で D = Z
    Zf = g["Z"]; inn = Zf[1:] - E["phi"] * Zf[:-1]
    assert np.allclose(g["D"][0.0][1:], inn, atol=1e-12)                      # ρ = 0 で D = 革新
    assert (g["P"] > 0).all() and len(g["P"]) == E["T"]
    for rho, m in arms(cfg):
        data, C, mt = arm_data(0, rho, m, cfg, g)
        assert np.isfinite(data["y"]).all() and np.isfinite(mt) and mt > 0
        assert (C is None) == (m in ("NONE", "U0_NONE"))
        if C is not None:
            assert C.shape == (E["T"], 1) and np.isfinite(C).all()
    dA, _, _ = arm_data(0, 0.3, "NONE", cfg, g); dB, _, _ = arm_data(0, 0.95, "NONE", cfg, g)
    assert np.array_equal(dA["raw"], dB["raw"])                               # 広告は ρ で変わらない
    _, CB, _ = arm_data(0, 0.95, "Cphi", cfg, g); _, CA, _ = arm_data(0, 0.3, "Cphi", cfg, g)
    assert np.array_equal(CA, CB)                                             # C は売上を使わない
    # E1 の第 1 段との一致：Cφ = b=.8 の固定回帰
    from e1_bsens_run import first_stage_grid
    fs = first_stage_grid(g["P"], g["Wm"], [0.0]); a = np.linalg.lstsq(fs["X"][1:], fs["Ps"][1:] - .8 * fs["LP"][1:], rcond=None)[0]
    assert np.abs(CB[:, 0] - (fs["Ps"] - .8 * fs["LP"] - fs["X"] @ a)).max() < 1e-12
    print(f"DGP：同じ r で同じ、ρ=.8 で D=Z、ρ=0 で D=革新、広告と C は ρ で不変、全 22 腕の形・有限・m_true>0：OK（腕 {len(arms(cfg))}）")
    # 判定の集計：偽の推定値（結果ではない）で配線と分岐を確かめる
    rng = np.random.default_rng(3); rows = []
    truth = {("C0", .6): -.2, ("C0", .95): .1, ("C0", .8): .005, ("Cphi", 0): 0.0, ("Cphi", .95): .1, ("Cphi", .3): .02}
    for r in range(200):
        u0 = .5 + rng.normal(0, .02)
        for rho, m in arms(cfg):
            if m == "U0_NONE":
                b = u0
            elif m == "NONE":
                b = u0 + .3 + rng.normal(0, .02)
            else:
                b = u0 + truth.get((m, rho), .0) + rng.normal(0, .005)
            conv = not (r < 10 and m == "C0" and rho == .6)                       # 失敗 10 件 → 行 0 の共通反復は 190
            rows.append(dict(r=r, rho=rho, method=m, cell=cell(rho, m), conv=conv, retried=False, error=False, seconds=1.0, m_true=1.0,
                             beta=b, mP=1 + rng.normal(0, .1), mP_lo=.8, mP_hi=1.2, mE=1.0, mE_lo=.8, mE_hi=1.2, alpha=.3, lam=2,
                             beta_lt025=0.0))
    d = pd.DataFrame(rows); d["beta_err"] = d.beta - .5; d["relP"] = d.mP - 1; d["relE"] = 0.0; d["errP"] = d.mP - 1
    d.loc[~d.conv, ["beta", "mP"]] = np.nan
    J, ov = judge(d, cfg)
    exp = ["支持", "支持", "支持", "支持", "支持", "支持"]
    assert list(J.verdict) == exp, J[["name", "verdict", "estimate", "lo", "hi"]].to_string()
    assert J.n_common.iloc[0] == 190 and J.n_common.iloc[1] == 200 and ov["sign_reversal_confirmed"]
    d2 = d.copy(); d2.loc[d2.method == "NONE", "beta"] = d2.loc[d2.method == "NONE", "r"].map(
        d2[d2.method == "U0_NONE"].set_index("r").beta) + rng.normal(0, .02, (d2.method == "NONE").sum())
    J2, _ = judge(d2, cfg); assert all(v.startswith("判定不能（交絡") for v in J2.verdict), list(J2.verdict)
    d3 = d.copy(); d3.loc[(d3.r >= 60) & (d3.method == "Cphi") & (d3.rho == 0), "conv"] = False
    J3, _ = judge(d3, cfg); assert J3.verdict.iloc[3] == "判定不能（収束・欠測）" and J3.verdict.iloc[0] == "支持"
    tb = tables(d, cfg); sc = secondary(d, cfg); tz = truez_diag(d, cfg)
    ca = ca_table(d, cfg)
    assert len(tb) == 15 and len(sc) == 22 and tz["n"] == 200 and len(ca) == 5 and ca.n_common.min() == 200 and np.isfinite(ca.R).all()
    print("判定の集計（偽のデータ）：6 行の支持、行ごとの共通反復（190/200）、正の対照の欠如→判定不能、行単位の欠測で他行を巻き込まない、表 15 行・副 22 セル・C_A の副表 5 行：OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "smoke", "run", "summarize"])
    ap.add_argument("--jobs", type=int, default=None, help="並列の数（既定は環境変数 E1E2_JOBS か設定の jobs_max=4）")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--override-stop", action="store_true")
    a = ap.parse_args()
    cfg, _ = CM.load_cfg()
    if a.cmd == "test":
        test(); return
    if a.cmd in ("smoke", "run"):
        outdir, h = execute(a.cmd == "smoke", CM.n_jobs_from(a.jobs, cfg), a.override_stop, a.outdir)
    else:
        h = the_hash(a.smoke); outdir = a.outdir or f"{OUT_SMOKE if a.smoke else OUT}/run_{h}"
    d, tb, sc, J, ov = summarize(outdir, h, cfg)
    print(f"集計：当てはめ {len(d)}（収束 {int(d.conv.sum()) if len(d) else 0}）、主の表 {len(tb)} 行、副 {len(sc)} セル、"
          f"判定 {len(J)} 行（{dict(J.verdict.value_counts())}）→ {outdir}")


if __name__ == "__main__":
    main()
