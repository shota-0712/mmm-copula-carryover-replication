"""E1：実データ 112 組で、補正項 C(b) = Z_t − bZ_{t−1}（b = qφ̂、q ∈ {0, 1/4, 1/2, 3/4, 1}）を動かした mROAS の感度の本番 runner（2026-12-07）。
事前登録：docs/design/e1_realdata_bsens_prereg_20261207.md（7・8 節が優先）、configs/e1_e2_prereg_20261207.yaml の E1。
- 第 1 段は登録 2 節の純粋関数（first_stage_grid）。src/copula_C_lag.py は import しない（import 時に出力を書き換えるため）。
- 推定は src/mcmc_posctrl.fit_k2（本番 K2・kflogcg の写し）。主：全媒体の C を入れる 5 仕様 ＋ 補正なし（65 × 6）。
  副：既存 kflogcg の keep 23 項（results/sparse/steps_full.csv の sid・media・keep だけを読む）を固定した 5 仕様。同じ C の仕様は 1 回だけ当てはめる。
- 中止：sid 辞書順 5 ブランドごとに、再試行の後の失敗の率（累計）が 20% を超えたら残りを回さない（smoke では無効）。効果の値では止めない。
使い方（リポジトリの根で。BLAS は自動で 1 スレッド）：
  .venv_mmm15/bin/python src/e1_bsens_run.py test                      （第 1 段の検算・集計の配線。MCMC は回さない）
  .venv_mmm15/bin/python src/e1_bsens_run.py smoke --jobs 4             （1 媒体の先頭 2 社 × 全格子。短い鎖。results/e1_bsens_20261207_smoke/）
  .venv_mmm15/bin/python src/e1_bsens_run.py run --jobs 4               （本番。results/e1_bsens_20261207/run_<hash>/。再開は同じコマンド）
  .venv_mmm15/bin/python src/e1_bsens_run.py summarize [--smoke]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1e2_common as CM  # noqa: E402  （BLAS を 1 スレッドにしてから numpy を読む）
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = "results/book_mmm_input.csv"
PAIRS = "results/idinfo_stages_20261207/pairs.csv"
KEEP = "results/sparse/steps_full.csv"
MEDIA = ["paid_search", "shopping", "pmax", "facebook", "instagram"]
OUT = "results/e1_bsens_20261207"
OUT_SMOKE = "results/e1_bsens_20261207_smoke"
QN = ["q0", "q1", "q2", "q3", "q4"]


# ---------------------------------------------------------------- 第 1 段（登録 2 節）
def first_stage_grid(P, Wm, qs, tol_mult=1e-10):
    """P：(T,) 広告費、Wm：(T, k) 外生変数（W_of）。返り値 dict(ok, reason, phi, C={q: (T,)})。
    P* = tr_norm(P − mean)、X = [1, W*]（W は平均を引き定数列を落とし tr_norm）、LP* の初週は P*[0]、係数は第 2 週以降。
    φ̂ = P* を [X, LP*] に回帰したラグ係数＝本番 build の先週の P* の偏回帰係数 b̂_prod（切り詰めない。生の自己相関ではない）。C(b) = P* − bLP* − X a(b)、a(b) は第 2 週以降の最小二乗。再標準化しない"""
    import semisynth_compare as SC
    P = np.asarray(P, float); n = len(P)
    if not np.isfinite(P).all():
        return dict(ok=False, reason="nonfinite")
    if np.std(P) == 0:
        return dict(ok=False, reason="constant")
    tr = np.ones(n, bool)
    Wd = Wm - Wm.mean(0); Wd = Wd[:, Wd.std(0) > 0]
    Ws = np.column_stack([SC.tr_norm(Wd[:, i], tr) for i in range(Wd.shape[1])])
    Ps = SC.tr_norm(P - P.mean(), tr)
    X = np.column_stack([np.ones(n), Ws]); LP = np.r_[Ps[0], Ps[:-1]]
    D = np.column_stack([X, LP])[1:]
    sv = np.linalg.svd(D, compute_uv=False)
    if not np.isfinite(sv).all() or sv.min() <= max(D.shape) * sv.max() * tol_mult:
        return dict(ok=False, reason="rank")
    phi = float(np.linalg.lstsq(D, Ps[1:], rcond=None)[0][-1])
    C = {}
    for q in qs:
        b = q * phi
        a = np.linalg.lstsq(X[1:], Ps[1:] - b * LP[1:], rcond=None)[0]
        c = Ps - b * LP - X @ a
        if not np.isfinite(c).all():
            return dict(ok=False, reason="nonfinite_C")
        C[q] = c
    phi_raw = float(np.corrcoef(Ps[1:], Ps[:-1])[0, 1])   # 参考：P* の生のラグ 1 の自己相関（格子には使わない）
    return dict(ok=True, reason="", phi=phi, phi_raw=phi_raw, C=C, Ps=Ps, LP=LP, X=X)


# ---------------------------------------------------------------- データ
def load_brands(cfg):
    import semisynth_compare as SC
    from book_mmm_dyn_fit import fourier
    E = cfg["E1"]; qs = E["q_grid"]
    d = pd.read_csv(INPUT, parse_dates=["date_week"])
    keep = pd.read_csv(KEEP, usecols=["sid", "media", "keep"])        # 選択表は ID・媒体・keep だけ読む（係数・効果は読まない）
    keep = set(map(tuple, keep[keep.keep.astype(bool)][["sid", "media"]].to_numpy()))
    pairs = pd.read_csv(PAIRS, usecols=["sid", "media", "zero_frac"])
    out = []
    for bi, (sid, g) in enumerate(d.groupby("sid", sort=True)):
        g = g.sort_values("date_week").reset_index(drop=True)
        part = [m for m in MEDIA if g[m].isna().any() and g[m].notna().any()]
        if part:
            raise RuntimeError(f"{sid}：一部の週だけ欠測の媒体 {part}。登録の前提外なので止める")
        ch = [m for m in MEDIA if g[m].notna().all()]
        raw = g[ch].to_numpy(float); T = len(g)
        EV = g[["event_bf", "event_xmas"]].to_numpy(float); FO = fourier(g.date_week)
        Wm = SC.W_of(g.date_week, g.t.to_numpy(), EV)
        fs = [first_stage_grid(raw[:, j], Wm, qs, E["rank_tolerance_multiplier"]) for j in range(len(ch))]
        zf = [float((raw[:, j] == 0).mean()) for j in range(len(ch))]
        out.append(dict(bi=bi, sid=sid, T=T, ch=ch, M=len(ch), raw=raw, y=g.y.to_numpy(float), inW=g.inW.to_numpy().astype(bool),
                        EV=EV, FO=FO, fs=fs, zero_frac=zf, keep=[(sid, m) in keep for m in ch]))
    npair = sum(b["M"] for b in out)
    if len(out) != E["brands"] or npair != E["pairs"]:
        raise RuntimeError(f"対象数が登録と違う：ブランド {len(out)}/{E['brands']}、組 {npair}/{E['pairs']}。入力の版を確かめる")
    nz = sum(z == 0 for b in out for z in b["zero_frac"])
    if nz != E["zero_free_pairs"]:
        raise RuntimeError(f"0 の週の無い組 {nz} が登録の {E['zero_free_pairs']} と違う")
    pz = {(r.sid, r.media): r.zero_frac for r in pairs.itertuples()}
    for b in out:
        for m, z in zip(b["ch"], b["zero_frac"]):
            if abs(pz[(b["sid"], m)] - z) > 1e-12:
                raise RuntimeError(f"{b['sid']} {m}：0 の週の割合が pairs.csv と違う")
    return out


def specs_for(b, cfg):
    """ブランドの当てはめの仕様。返り値 [(spec, set, q, cols or None)]。第 1 段で作れない C が要る仕様は作らない（判定不能として数える）"""
    qs = cfg["E1"]["q_grid"]; M = b["M"]
    allc = list(range(M)); kc = [j for j in range(M) if b["keep"][j]]
    out = [("NONE", "none", None, None)]
    sets = [("main", allc)]
    if kc and kc != allc:
        sets.append(("keep", kc))
    for name, cols in sets:
        if all(b["fs"][j]["ok"] for j in cols):
            for qi, q in enumerate(qs):
                out.append((f"{name}_{QN[qi]}", name, q, cols))
    return out


def C_of(b, q, cols):
    return np.column_stack([b["fs"][j]["C"][q] for j in cols])


def job_list(B, cfg, outdir, h):
    jobs = []
    for b in B:
        seen = {}
        for spec, sset, q, cols in specs_for(b, cfg):
            C = None if cols is None else C_of(b, q, cols)
            ch = CM.sha_array(C)
            alias = seen.get(ch)
            if alias is None:
                seen[ch] = spec
            key = CM.sha_bytes(h, b["sid"], spec, CM.sha_array(b["y"], b["raw"], b["inW"], b["EV"], b["FO"]), ch,
                               cfg["E1"]["seed"], cfg["E1"]["retry_seed"])
            jobs.append(dict(sid=b["sid"], bi=b["bi"], spec=spec, set=sset, q=q, cols=cols, alias=alias, key=key,
                             path=f"{outdir}/fits/{b['sid'][:12]}_{spec}.json", C=C,
                             data=dict(y=b["y"], raw=b["raw"], inW=b["inW"], EV0=b["EV"], FO=b["FO"])))
    return jobs


# ---------------------------------------------------------------- 1 つの仕事
def run_job(args):
    job, cfg, h, smoke = args
    import mcmc_posctrl as MP
    done = CM.job_done(job["path"], job["key"], h)
    if done is not None:
        return done, "skip"
    st = job["path"] + ".state.json"
    kw = dict(job["data"], C=job["C"], variant=cfg["variant"], E=None)
    t0 = time.time()
    f, att = CM.fit_with_retry(MP.fit_k2, kw, cfg, (cfg["E1"]["seed"], cfg["E1"]["retry_seed"]), smoke, st)
    M = job["data"]["raw"].shape[1]
    rec = dict(sid=job["sid"], spec=job["spec"], set=job["set"], q=job["q"], cols=job["cols"], alias=None, attempts=att,
               retried=len(att) > 1, conv=bool(att[-1]["ok"]), error=att[-1]["error"], seconds=time.time() - t0,
               C_sha=CM.sha_array(job["C"]), media=None, gcop=None)
    if f is not None:
        rec["media"], rec["gcop"] = CM.summarize_fit(f, M, att[-1]["sampler"]["chains"])
    CM.save_job(job["path"], rec, job["key"], h)
    if os.path.exists(st):
        os.remove(st)
    return rec, "ok"


def alias_record(job, src, h):
    rec = dict(src, spec=job["spec"], set=job["set"], q=job["q"], cols=job["cols"], alias=job["alias"], seconds=0.0)
    CM.save_job(job["path"], rec, job["key"], h)
    return rec


# ---------------------------------------------------------------- 実行
def execute(smoke, nproc, override_stop=False, outdir=None):
    from multiprocessing import get_context
    cfg, _ = CM.load_cfg()
    mode = "smoke" if smoke else "production"
    h = CM.run_hash(__file__, [INPUT, PAIRS, KEEP], mode)
    explicit = outdir is not None
    outdir = outdir or f"{OUT_SMOKE if smoke else OUT}/run_{h}"
    CM.prepare_outdir(outdir, h, dict(experiment="E1", mode=mode, commit=CM.git_commit(), versions=CM.versions(), cfg=CM.CFG_PATH,
                                      inputs={p: CM.sha_file(p) for p in (INPUT, PAIRS, KEEP)}), explicit)
    CM.check_stop(outdir, override_stop)
    CM.disk_guard("開始前")
    os.makedirs(f"{outdir}/fits", exist_ok=True)
    B = load_brands(cfg)
    if smoke:                                            # 登録 7 節：sid 辞書順の 1 媒体ブランドの先頭 2 社（日時・売上・推定結果によらない）
        B = [b for b in B if b["M"] == 1][:2]
    js = job_list(B, cfg, outdir, h)
    prim = [j for j in js if j["alias"] is None]; ali = [j for j in js if j["alias"] is not None]
    blocks = {}
    for k, b in enumerate(B):
        blocks[b["sid"]] = k // cfg["E1"]["diagnostic_batch_brands"]
    nblk = max(blocks.values()) + 1
    left = {k: sum(1 for j in prim if blocks[j["sid"]] == k) for k in range(nblk)}
    CM.write_json(dict(hash=h, mode=mode, nproc=nproc, start=time.strftime("%Y-%m-%d %H:%M:%S"), n_brands=len(B), n_pairs=sum(b["M"] for b in B),
                       n_fits=len(prim), n_alias=len(ali), first_stage_fail=[(b["sid"], b["ch"][j], b["fs"][j]["reason"]) for b in B
                                                                            for j in range(b["M"]) if not b["fs"][j]["ok"]]),
                  f"{outdir}/run_meta_{int(time.time())}.json")
    print(f"E1 {mode}：hash {h}、ブランド {len(B)}、当てはめ {len(prim)}（同じ C の共有 {len(ali)}）、並列 {nproc}", flush=True)
    t0 = time.time(); recs = []; n = 0; checked = 0; stop = None
    wall = cfg["resources"]["e1_wall_hours_max"] * 3600
    with get_context("spawn").Pool(nproc, maxtasksperchild=20) as pool:
        for rec, stt in pool.imap_unordered(run_job, [(j, cfg, h, smoke) for j in prim], chunksize=1):
            n += 1; recs.append(rec); left[blocks[rec["sid"]]] -= 1
            nf = sum(not r["conv"] for r in recs)
            print(f"{n}/{len(prim)} {rec['sid'][:8]} {rec['spec']} {stt} conv={rec['conv']} 再試行={rec['retried']} "
                  f"{rec['seconds']:.0f} 秒（経過 {time.time() - t0:.0f} 秒、失敗 {nf}/{n}）", flush=True)
            while checked < nblk and left[checked] == 0:    # 5 ブランドの区切りが（前の区切りも含め）そろったら診断だけ見る
                done = [r for r in recs if blocks[r["sid"]] <= checked]
                fr = sum(not r["conv"] for r in done) / max(len(done), 1)
                q0 = [r for r in done if r["spec"].endswith("_q0")]
                dg = dict(block=checked, n=len(done), fail_rate=fr, q0_fail=sum(not r["conv"] for r in q0), q0_n=len(q0),
                          retried=sum(r["retried"] for r in done), elapsed=time.time() - t0)
                with open(f"{outdir}/diag_blocks.jsonl", "a") as fh:
                    fh.write(json.dumps(dg) + "\n")
                checked += 1
                if not smoke and fr > cfg["convergence"]["stop_failure_fraction"]:
                    stop = dict(reason="failure_fraction", **dg)
            if stop is None and CM.free_gb() < CM.MIN_FREE_GB:
                stop = dict(reason="disk_free_below_min", free_gb=CM.free_gb())
            if stop is None and time.time() - t0 > wall:
                stop = dict(reason="wall_hours", elapsed=time.time() - t0)
            if stop is not None:
                CM.write_json(dict(stop, time=time.strftime("%Y-%m-%d %H:%M:%S")), f"{outdir}/stopped.json")
                print(f"中止：{stop}", flush=True); pool.terminate(); break
    if stop is None:
        bykey = {(r["sid"], r["spec"]): r for r in recs}
        for j in ali:
            if CM.job_done(j["path"], j["key"], h) is None:
                alias_record(j, bykey[(j["sid"], j["alias"])], h)
    print(f"終了：{time.time() - t0:.0f} 秒", flush=True)
    return outdir, h


# ---------------------------------------------------------------- 集計（登録 4・5・7 節）
def summarize(outdir, h, cfg, B=None):
    E = cfg["E1"]; G = E["gross_margin_grid"]
    recs = CM.load_done(outdir, h)
    if B is None:
        B = load_brands(cfg)
    by = {(r["sid"], r["spec"]): r for r in recs}
    rows = []
    for b in B:
        for j, m in enumerate(b["ch"]):
            fs = b["fs"][j]
            base = dict(sid=b["sid"], media=m, T=b["T"], M=b["M"], zero_free=b["zero_frac"][j] == 0, keep=b["keep"][j],
                        phi_hat=fs.get("phi", np.nan), phi_raw=fs.get("phi_raw", np.nan), fs_ok=fs["ok"], fs_reason=fs["reason"])
            for sset in ("main", "keep"):
                if sset == "keep" and not any(b["keep"]):
                    continue
                specs = [f"{sset}_{q}" for q in QN]
                if sset == "keep" and all(b["keep"]):
                    specs = [f"main_{q}" for q in QN]
                cols_ok = all(b["fs"][k]["ok"] for k in range(b["M"]) if sset == "main" or b["keep"][k])
                rr = [by.get((b["sid"], s)) for s in specs]; rn = by.get((b["sid"], "NONE"))
                row = dict(base, set=sset, fs_set_ok=cols_ok, n_run=sum(r is not None for r in rr),
                           n_conv=sum(bool(r and r["conv"]) for r in rr), none_conv=bool(rn and rn["conv"]),
                           q0_conv=bool(rr[0] and rr[0]["conv"]))
                for q, r in zip(QN, rr):
                    ok = bool(r and r["conv"] and r["media"])
                    row[f"m_{q}"] = r["media"][j]["mP_med"] if ok else np.nan
                    row[f"mcse_{q}"] = r["media"][j]["mP_mcse_med"] if ok else np.nan
                    row[f"lo90_{q}"] = r["media"][j]["mP_lo90"] if ok else np.nan
                    row[f"hi90_{q}"] = r["media"][j]["mP_hi90"] if ok else np.nan
                row["m_NONE"] = rn["media"][j]["mP_med"] if (rn and rn["conv"] and rn["media"]) else np.nan
                ms = np.array([row[f"m_{q}"] for q in QN])
                row["evaluable"] = bool(cols_ok and row["n_conv"] == 5 and np.isfinite(ms).all())
                if row["evaluable"]:
                    row["L"], row["H"] = float(ms.min()), float(ms.max()); row["W"] = row["H"] - row["L"]
                    s = np.array([row[f"mcse_{q}"] for q in QN]); row["s_max"] = float(s.max()) if np.isfinite(s).all() else np.nan
                    row["W_lt_2mcse"] = (bool(row["W"] < 2 * row["s_max"]) if np.isfinite(row["s_max"]) else None)
                    m6 = np.r_[ms, row["m_NONE"]]
                    row["W6"] = float(m6.max() - m6.min()) if np.isfinite(m6).all() else np.nan
                    row["W6_L"] = float(m6.min()) if np.isfinite(m6).all() else np.nan
                    row["W6_H"] = float(m6.max()) if np.isfinite(m6).all() else np.nan
                    row["W_rel"] = row["W"] / max(abs(row["m_NONE"]), E["relative_width_denominator_floor"]) if np.isfinite(row["m_NONE"]) else np.nan
                else:
                    for k in ("L", "H", "W", "s_max", "W6", "W6_L", "W6_H", "W_rel"):
                        row[k] = np.nan
                    row["W_lt_2mcse"] = None
                for g in G:
                    hh = 1 / g
                    for pre, L, H in (("", row["L"], row["H"]), ("six_", row["W6_L"], row["W6_H"])):
                        if not (np.isfinite(L) and np.isfinite(H)):
                            st = "unevaluable"
                        elif L == hh or H == hh:
                            st = "contact"
                        elif L < hh < H:
                            st = "cross"
                        else:
                            st = "same_side"
                        row[f"{pre}g{g}"] = st
                rows.append(row)
    pt = pd.DataFrame(rows)
    pt.to_csv(f"{outdir}/pair_table.csv", index=False)

    def tab(df, label, pre=""):
        out = []
        N = len(df); ev = df[df.evaluable] if not pre else df[np.isfinite(df.W6)]
        for g in G:
            c = df[f"{pre}g{g}"]; nc = int((c == "cross").sum()); nu = int((c == "unevaluable").sum())
            out.append(dict(group=label, g=g, h=1 / g, N=N, n_eval=len(ev), n_unevaluable=nu, n_cross=nc,
                            n_contact=int((c == "contact").sum()), n_same=int((c == "same_side").sum()),
                            rate_eval=nc / len(ev) if len(ev) else np.nan, lower=nc / N if N else np.nan,
                            upper=(nc + nu) / N if N else np.nan))
        return out

    def wsum(df, label, col="W"):
        w = df[col].dropna()
        return dict(group=label, col=col, N=len(df), n_eval=len(w), median=w.median() if len(w) else np.nan,
                    q25=w.quantile(.25) if len(w) else np.nan, q75=w.quantile(.75) if len(w) else np.nan,
                    min=w.min() if len(w) else np.nan, max=w.max() if len(w) else np.nan,
                    n_W_lt_2mcse=int((df.W_lt_2mcse == True).sum()), n_mcse_na=int(df.evaluable.sum() - df.W_lt_2mcse.notna().sum()))  # noqa: E712
    main = pt[pt.set == "main"]; kp = pt[pt.set == "keep"]
    groups = [("main_all112", main), ("main_zero_free80", main[main.zero_free]), ("main_phi_in_01", main[(main.phi_hat > 0) & (main.phi_hat < 1)]),
              ("main_phi_out_01", main[~((main.phi_hat > 0) & (main.phi_hat < 1))])]
    groups += [(f"main_media_{m}", main[main.media == m]) for m in MEDIA]
    groups += [("keep23_keep_pairs", kp[kp.keep]), ("keep23_all_pairs_in_brands", kp)]
    cross = []; ws = []
    for lab, df in groups:
        cross += tab(df, lab); ws.append(wsum(df, lab)); ws.append(wsum(df, lab, "W_rel"))
    cross += tab(main, "main_all112_six_specs", "six_"); ws.append(wsum(main, "main_all112_six_specs", "W6"))
    cross += tab(main[main.zero_free], "main_zero_free80_six_specs", "six_")
    ct = pd.DataFrame(cross); wt = pd.DataFrame(ws)
    ct.to_csv(f"{outdir}/crossing_table.csv", index=False); wt.to_csv(f"{outdir}/width_summary.csv", index=False)
    # 80 組と 112 組の比較量（登録 7 節）：幅の中央値の差、各利益率の境界越え率の差（80 − 112）
    a = ct[ct.group == "main_all112"].set_index("g"); z = ct[ct.group == "main_zero_free80"].set_index("g")
    wa = wt[(wt.group == "main_all112") & (wt.col == "W")].iloc[0]; wz = wt[(wt.group == "main_zero_free80") & (wt.col == "W")].iloc[0]
    diff = [dict(quantity="median_W_diff_80_minus_112", g=np.nan, value=wz["median"] - wa["median"], n80=wz.n_eval, n112=wa.n_eval)]
    for g in G:
        diff.append(dict(quantity="cross_rate_diff_80_minus_112", g=g, value=z.loc[g, "rate_eval"] - a.loc[g, "rate_eval"],
                         n80=z.loc[g, "n_eval"], n112=a.loc[g, "n_eval"]))
    pd.DataFrame(diff).to_csv(f"{outdir}/diff_80_vs_112.csv", index=False)
    # 収束の状況（仕様別。b = 0 の失敗率を別に）
    cv = pd.DataFrame([dict(sid=r["sid"], spec=r["spec"], conv=r["conv"], retried=r["retried"], alias=r.get("alias"), error=bool(r["error"]),
                            seconds=r["seconds"]) for r in recs])
    if len(cv):
        cv.groupby("spec").agg(n=("conv", "size"), conv=("conv", "sum"), retried=("retried", "sum"), error=("error", "sum"),
                               sec_mean=("seconds", "mean")).to_csv(f"{outdir}/convergence_by_spec.csv")
    return pt, ct, wt, cv


# ---------------------------------------------------------------- 検算（MCMC なし）
def test():
    import semisynth_compare as SC
    cfg, _ = CM.load_cfg(); qs = cfg["E1"]["q_grid"]; rng = np.random.default_rng(5)
    T = 129; dates = pd.Series(pd.date_range("2020-01-06", periods=T, freq="7D"))
    ev = np.zeros((T, 2)); ev[45::52, 0] = 1; ev[49::52, 1] = 1
    Wm = SC.W_of(dates, np.arange(T), ev)
    z = np.zeros(T)
    for t in range(1, T):
        z[t] = 0.7 * z[t - 1] + rng.normal()
    P = 100 * np.exp(0.5 * z)
    r = first_stage_grid(P, Wm, qs)
    d1 = np.abs(r["C"][1.0] - SC.first_stage(P / P.max(), Wm, True)).max()
    assert d1 < 1e-10, d1
    Xd = r["X"]; a0 = np.linalg.lstsq(Xd[1:], r["Ps"][1:], rcond=None)[0]
    d0 = np.abs(r["C"][0] - (r["Ps"] - Xd @ a0)).max(); assert d0 < 1e-12, d0
    # b = 0 は既存の lag=False（全行回帰）とは区別：初週を回帰から外す
    d0b = np.abs(r["C"][0] - SC.first_stage(P, Wm, False)).max(); assert d0b > 1e-8
    # 時間の順に依存（逆順で φ̂ は変わる）、尺度の不変性、同順位は乱数で崩さない（決定的）
    r2 = first_stage_grid(3 * P + 0, Wm, qs); assert abs(r2["phi"] - r["phi"]) < 1e-12
    Pt = P.copy(); Pt[10:20] = Pt[10]; ra = first_stage_grid(Pt, Wm, qs); rb = first_stage_grid(Pt, Wm, qs)
    assert np.array_equal(ra["C"][0.5], rb["C"][0.5])
    # φ̂ が負でも除外しない、定数・非有限・階数不足は不成立
    zn = np.zeros(T)
    for t in range(1, T):
        zn[t] = -0.6 * zn[t - 1] + rng.normal()
    rn = first_stage_grid(np.exp(zn), Wm, qs); assert rn["ok"] and rn["phi"] < 0
    assert first_stage_grid(np.ones(T), Wm, qs)["reason"] == "constant"
    Pn = P.copy(); Pn[3] = np.nan; assert first_stage_grid(Pn, Wm, qs)["reason"] == "nonfinite"
    Wbad = np.column_stack([Wm, Wm[:, 0] * 2 + 1])
    assert first_stage_grid(P, Wbad, qs)["reason"] == "rank"
    print(f"第 1 段：b=φ̂ と既存の差 {d1:.2e}、b=0 と直接の回帰の差 {d0:.2e}、φ̂ 負 {rn['phi']:.3f} を除外しない、定数・欠測・階数不足を検出：OK")
    # 入力の対象数（効果は読まない）
    B = load_brands(cfg)
    nfail = sum(not f["ok"] for b in B for f in b["fs"])
    phis = np.array([f["phi"] for b in B for f in b["fs"] if f["ok"]])
    spec_n = sum(len(specs_for(b, cfg)) for b in B)
    print(f"入力：ブランド {len(B)}、組 {sum(b['M'] for b in B)}、0 の週の無い組 {sum(z == 0 for b in B for z in b['zero_frac'])}、"
          f"keep {sum(sum(b['keep']) for b in B)}、第 1 段の不成立 {nfail}、φ̂∉(0,1) {int(((phis <= 0) | (phis >= 1)).sum())}、仕様の数 {spec_n}")
    # 失敗の扱い・再試行・途中状態からの再開（偽の当てはめ関数）
    import tempfile
    calls = []

    def fake(sampler, **kw):
        calls.append(sampler["random_seed"])
        if sampler["random_seed"] == 1:
            raise ValueError("boom")
        S = sampler["draws"] * sampler["chains"]
        return dict(mP=np.ones((1, S // 10)), mE=np.ones((1, S)), beta=np.ones((1, S)), alpha=np.ones((1, S)), lam=np.ones((1, S)),
                    gcop=np.zeros((0, S)), rhat=1.0, ess=1000.0, div=0)
    with tempfile.TemporaryDirectory() as td:
        st = f"{td}/s.json"
        f, att = CM.fit_with_retry(fake, {}, cfg, (1, 2), False, st)
        assert calls == [1, 2] and not att[0]["ok"] and "boom" in att[0]["error"] and att[1]["ok"] and att[1]["sampler"]["draws"] == 2000
        calls.clear(); CM.write_json(dict(attempts=[att[0]]), st)
        f, att2 = CM.fit_with_retry(fake, {}, cfg, (1, 2), False, st)
        assert calls == [2] and len(att2) == 2                     # 途中状態から再試行だけ
        p = f"{td}/x.json"; CM.save_job(p, dict(a=1), "k1", "h1")
        assert CM.job_done(p, "k1", "h1") == dict(a=1)
        for bad in (("k2", "h1"), ("k1", "h2")):
            try:
                CM.job_done(p, *bad); raise AssertionError("鍵の違いを検出できない")
            except RuntimeError:
                pass
        open(p, "a").write(" ");
        try:
            CM.job_done(p, "k1", "h1"); raise AssertionError("破損を検出できない")
        except RuntimeError:
            pass
    print("失敗の扱い（例外→再試行 seed 2・2000 標本）、途中状態からの再開、鍵・ハッシュ・チェックサムの不一致の検出：OK")
    # 集計の配線：偽の当てはめの記録（結果ではない）を一時の置き場に書き、summarize の全分岐を通す
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(f"{td}/fits"); frng = np.random.default_rng(11); hf = "fakehash"
        bad = B[0]["sid"]                                   # 1 社は q2 が不収束 → 判定不能
        for b in B:
            for spec, sset, q, cols in specs_for(b, cfg):
                conv = not (b["sid"] == bad and spec == "main_q2")
                med = [dict(mP_med=float(1.2 + (q or 0) * frng.normal(0, 2)), mP_lo90=0.5, mP_hi90=3.0, mP_mcse_med=0.01) for _ in range(b["M"])]
                CM.save_job(f"{td}/fits/{b['sid'][:12]}_{spec}.json", dict(sid=b["sid"], spec=spec, set=sset, q=q, cols=cols, alias=None,
                            attempts=[], retried=False, conv=conv, error="", seconds=1.0, media=med if conv else None, gcop=[]), "k", hf)
        pt, ct, wt, cv = summarize(td, hf, cfg, B)
        m = pt[pt.set == "main"]
        assert len(m) == 112 and (pt.set == "keep").sum() == sum(b["M"] for b in B if any(b["keep"]))
        assert (~m.evaluable).sum() == B[0]["M"] and m[m.sid == bad]["g1.0"].eq("unevaluable").all()
        a = ct[(ct.group == "main_all112") & (ct.g == 0.4)].iloc[0]
        assert a.N == 112 and a.n_eval == 112 - B[0]["M"] and a.n_cross + a.n_contact + a.n_same + a.n_unevaluable == 112
        assert a.lower <= a.rate_eval <= a.upper or a.n_eval == 0
        z = ct[(ct.group == "main_zero_free80") & (ct.g == 0.4)].iloc[0]; assert z.N == 80
        assert (m.W >= 0).all() or m.W.isna().any()
        d = pd.read_csv(f"{td}/diff_80_vs_112.csv"); assert len(d) == 6
    print(f"集計の配線（偽の記録）：主 112 行・keep {int((pt.set == 'keep').sum())} 行、不収束 1 社の判定不能、"
          f"境界の表 {len(ct)} 行（80 組の N={int(z.N)}）、80−112 の差 {len(d)} 量：OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "smoke", "run", "summarize"])
    ap.add_argument("--jobs", type=int, default=None, help="並列の数（既定は環境変数 E1E2_JOBS か設定の jobs_max=4）")
    ap.add_argument("--smoke", action="store_true", help="summarize の対象を smoke の出力にする")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--override-stop", action="store_true")
    a = ap.parse_args()
    cfg, _ = CM.load_cfg()
    if a.cmd == "test":
        test(); return
    if a.cmd in ("smoke", "run"):
        outdir, h = execute(a.cmd == "smoke", CM.n_jobs_from(a.jobs, cfg), a.override_stop, a.outdir)
        smoke = a.cmd == "smoke"
    else:
        smoke = a.smoke
        h = CM.run_hash(__file__, [INPUT, PAIRS, KEEP], "smoke" if smoke else "production")
        outdir = a.outdir or f"{OUT_SMOKE if smoke else OUT}/run_{h}"
    B = load_brands(cfg)
    if smoke:
        B = [b for b in B if b["M"] == 1][:2]
    pt, ct, wt, cv = summarize(outdir, h, cfg, B)
    print(f"集計：組×集合 {len(pt)} 行、境界越えの表 {len(ct)} 行、幅の要約 {len(wt)} 行、当てはめ {len(cv)}（収束 {int(cv.conv.sum()) if len(cv) else 0}）→ {outdir}")


if __name__ == "__main__":
    main()
