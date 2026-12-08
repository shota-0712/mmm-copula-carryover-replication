"""E1 の副：補正項 C_A,t = Φ^{-1}(F̂(A_t)) を全媒体に入れた 1 仕様を 65 ブランド（112 組）で当てはめる runner（2026-12-07）。
事前登録：docs/design/e1_realdata_bsens_prereg_20261207.md の 10 節、configs/e1_e2_ca_addendum_20261207.yaml の E1。E1 の主の本番が終わってから回す。
- A_t：本番と同じ最大 8 週の正規化した持ち越し。広告費を最大値で割った X に、本番 kflogcg の α の事後の中央値（results/book_mmm_kf_kflogcg/<sid>.npz）の重み。
- C_A = semisynth_compare.tr_norm(A − mean(A))（全週）。W への回帰・ラグは入れない。
- 推定・収束・再試行・保存・再開は E1 の主と同じ（src/e1_bsens_run.run_job をそのまま使う。src/e1_bsens_run.py・src/e1e2_common.py は変えない）。
使い方（リポジトリの根で）：
  .venv_mmm15/bin/python src/e1_ca_run.py test
  .venv_mmm15/bin/python src/e1_ca_run.py smoke --jobs 2                         （1 媒体の先頭 2 社、短い鎖。results/e1_ca_20261207_smoke/）
  .venv_mmm15/bin/python src/e1_ca_run.py run --jobs 4                           （E1 の主の本番の後に。results/e1_ca_20261207/run_<hash>/）
  .venv_mmm15/bin/python src/e1_ca_run.py summarize --e1-outdir results/e1_bsens_20261207/run_<hash>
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
import yaml  # noqa: E402
import e1_bsens_run as E1  # noqa: E402

ADD_CFG = "configs/e1_e2_ca_addendum_20261207.yaml"
FIT = "results/book_mmm_kf_kflogcg"
OUT = "results/e1_ca_20261207"
OUT_SMOKE = "results/e1_ca_20261207_smoke"


def alpha_med(sid, ch):
    z = np.load(f"{FIT}/{sid}.npz")
    zc = list(z["ch"])
    if zc != list(ch):
        raise RuntimeError(f"{sid}：本番の媒体 {zc} と入力の媒体 {list(ch)} が違う")
    return np.median(z["alpha"], 1)


def C_A(raw, a):
    import semisynth_compare as SC
    from book_mmm_dyn_fit import L_MAX, lag_stack
    cols = []
    for j in range(raw.shape[1]):
        x = raw[:, j] / np.abs(raw[:, j]).max(); w = a[j] ** np.arange(L_MAX); w = w / w.sum()
        A = lag_stack(x) @ w
        cols.append(SC.tr_norm(A - A.mean(), np.ones(len(A), bool)))
    return np.column_stack(cols)


def inputs(B):
    return [E1.INPUT, E1.PAIRS, E1.KEEP, ADD_CFG] + [f"{FIT}/{b['sid']}.npz" for b in B]


def jobs_for(B, cfg, outdir, h):
    js = []
    for b in B:
        a = alpha_med(b["sid"], b["ch"]); C = C_A(b["raw"], a)
        key = CM.sha_bytes(h, b["sid"], "CA", CM.sha_array(b["y"], b["raw"], b["inW"], b["EV"], b["FO"]), CM.sha_array(C),
                           cfg["E1"]["seed"], cfg["E1"]["retry_seed"])
        js.append(dict(sid=b["sid"], bi=b["bi"], spec="CA", set="ca", q=None, cols=list(range(b["M"])), alias=None, key=key,
                       path=f"{outdir}/fits/{b['sid'][:12]}_CA.json", C=C, alpha_med=a.tolist(),
                       data=dict(y=b["y"], raw=b["raw"], inW=b["inW"], EV0=b["EV"], FO=b["FO"])))
    return js


def the_hash(B, smoke):
    return CM.run_hash(__file__, inputs(B), "smoke" if smoke else "production", extra={"e1_bsens_run.py": CM.sha_file(E1.__file__)})


def select(B, smoke):
    return [b for b in B if b["M"] == 1][:2] if smoke else B


def execute(smoke, nproc, override_stop=False):
    from multiprocessing import get_context
    cfg, _ = CM.load_cfg(); B = select(E1.load_brands(cfg), smoke)
    mode = "smoke" if smoke else "production"; h = the_hash(B, smoke)
    outdir = f"{OUT_SMOKE if smoke else OUT}/run_{h}"
    CM.prepare_outdir(outdir, h, dict(experiment="E1_CA", mode=mode, commit=CM.git_commit(), versions=CM.versions(),
                                      inputs={p: CM.sha_file(p) for p in inputs(B)}), False)
    CM.check_stop(outdir, override_stop); CM.disk_guard("開始前")
    os.makedirs(f"{outdir}/fits", exist_ok=True)
    js = jobs_for(B, cfg, outdir, h)
    A = yaml.safe_load(open(ADD_CFG))["E1"]
    if not smoke and len(js) != A["fits"]:
        raise RuntimeError(f"当てはめ {len(js)} が登録の {A['fits']} と違う")
    CM.write_json(dict(hash=h, mode=mode, nproc=nproc, n_fits=len(js), alpha_med={j["sid"]: j["alpha_med"] for j in js},
                       start=time.strftime("%Y-%m-%d %H:%M:%S")), f"{outdir}/run_meta_{int(time.time())}.json")
    print(f"E1 C_A {mode}：hash {h}、当てはめ {len(js)}、並列 {nproc}", flush=True)
    blk = {j["sid"]: k // cfg["E1"]["diagnostic_batch_brands"] for k, j in enumerate(js)}
    nblk = max(blk.values()) + 1; left = {k: sum(1 for v in blk.values() if v == k) for k in range(nblk)}
    t0 = time.time(); recs = []; checked = 0; stop = None; wall = cfg["resources"]["e1_wall_hours_max"] * 3600
    with get_context("spawn").Pool(nproc, maxtasksperchild=20) as pool:
        for rec, stt in pool.imap_unordered(E1.run_job, [(j, cfg, h, smoke) for j in js], chunksize=1):
            recs.append(rec); left[blk[rec["sid"]]] -= 1
            print(f"{len(recs)}/{len(js)} {rec['sid'][:8]} CA {stt} conv={rec['conv']} 再試行={rec['retried']} {rec['seconds']:.0f} 秒", flush=True)
            while checked < nblk and left[checked] == 0:
                done = [r for r in recs if blk[r["sid"]] <= checked]; fr = sum(not r["conv"] for r in done) / len(done)
                with open(f"{outdir}/diag_blocks.jsonl", "a") as fh:
                    fh.write(json.dumps(dict(block=checked, n=len(done), fail_rate=fr)) + "\n")
                checked += 1
                if not smoke and fr > cfg["convergence"]["stop_failure_fraction"]:
                    stop = dict(reason="failure_fraction", fail_rate=fr)
            if stop is None and CM.free_gb() < CM.MIN_FREE_GB:
                stop = dict(reason="disk_free_below_min")
            if stop is None and time.time() - t0 > wall:
                stop = dict(reason="wall_hours")
            if stop is not None:
                CM.write_json(dict(stop, time=time.strftime("%Y-%m-%d %H:%M:%S")), f"{outdir}/stopped.json")
                print(f"中止：{stop}", flush=True); pool.terminate(); break
    return outdir, h, B


def summarize(outdir, h, cfg, B, e1_outdir=None):
    """C_A の mROAS を組ごとに保存。E1 の主の pair_table があれば、[L, H] に対する位置と、5 格子＋C_A の 6 仕様の境界越えを数える（副）"""
    recs = {r["sid"]: r for r in CM.load_done(outdir, h)}
    rows = []
    for b in B:
        r = recs.get(b["sid"])
        for j, m in enumerate(b["ch"]):
            ok = bool(r and r["conv"] and r["media"])
            rows.append(dict(sid=b["sid"], media=m, zero_free=b["zero_frac"][j] == 0, ran=r is not None, conv=bool(r and r["conv"]),
                             m_CA=r["media"][j]["mP_med"] if ok else np.nan, mcse_CA=r["media"][j]["mP_mcse_med"] if ok else np.nan,
                             lo90_CA=r["media"][j]["mP_lo90"] if ok else np.nan, hi90_CA=r["media"][j]["mP_hi90"] if ok else np.nan))
    ca = pd.DataFrame(rows)
    out = [ca]
    if e1_outdir and os.path.exists(f"{e1_outdir}/pair_table.csv"):
        pt = pd.read_csv(f"{e1_outdir}/pair_table.csv"); pt = pt[pt.set == "main"][["sid", "media", "L", "H", "evaluable"]]
        x = ca.merge(pt, on=["sid", "media"], how="left")
        ev = x.evaluable.fillna(False).astype(bool) & np.isfinite(x.m_CA)
        x["pos"] = np.where(~ev, "unevaluable", np.where(x.m_CA < x.L, "below", np.where(x.m_CA > x.H, "above", "inside")))
        L7 = np.minimum(x.L, x.m_CA); H7 = np.maximum(x.H, x.m_CA); tab = []
        for g in cfg["E1"]["gross_margin_grid"]:
            hh = 1 / g
            st = np.where(~ev, "unevaluable", np.where((L7 == hh) | (H7 == hh), "contact", np.where((L7 < hh) & (hh < H7), "cross", "same_side")))
            x[f"g{g}"] = st
            for lab, msk in (("all112", np.ones(len(x), bool)), ("zero_free80", x.zero_free.to_numpy())):
                s = st[msk]; N = int(msk.sum()); nc = int((s == "cross").sum()); nu = int((s == "unevaluable").sum()); ne = N - nu
                tab.append(dict(group=lab, g=g, N=N, n_eval=ne, n_cross=nc, n_contact=int((s == "contact").sum()),
                                rate_eval=nc / ne if ne else np.nan, lower=nc / N, upper=(nc + nu) / N))
        x.to_csv(f"{outdir}/ca_vs_grid_pairs.csv", index=False); pd.DataFrame(tab).to_csv(f"{outdir}/ca_six_spec_crossing.csv", index=False)
        out.append(x)
    ca.to_csv(f"{outdir}/ca_pairs.csv", index=False)
    return out


def test():
    cfg, _ = CM.load_cfg(); B = E1.load_brands(cfg)
    a = np.array([0.3, 0.6]); rng = np.random.default_rng(1); raw = np.exp(rng.normal(size=(100, 2)))
    C = C_A(raw, a)
    from book_mmm_dyn_fit import effect_np, lag_stack
    # A の重みは本番の持ち越し（effect_np と同じ正規化）：λ→0 で effect_np/(λ/2) → A
    lam = 1e-6; x = raw[:, 0] / raw[:, 0].max(); A0 = effect_np(lag_stack(x), a[:1], np.array([lam]))[0] / (lam / 2)
    from scipy import stats
    assert np.allclose(stats.rankdata(A0), stats.rankdata(C[:, 0])) and C.shape == (100, 2) and np.isfinite(C).all()
    n = 0
    for b in B:
        am = alpha_med(b["sid"], b["ch"]); n += len(am)
        assert ((am > 0) & (am < 1)).all()
    print(f"C_A：本番の持ち越しの重みと順位が一致、形・有限：OK。本番 α の事後の中央値を 112 組で読めた（{n} 組、媒体の並びも一致）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "smoke", "run", "summarize"])
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e1-outdir", default=None)
    ap.add_argument("--override-stop", action="store_true")
    a = ap.parse_args(); cfg, _ = CM.load_cfg()
    if a.cmd == "test":
        test(); return
    if a.cmd in ("smoke", "run"):
        outdir, h, B = execute(a.cmd == "smoke", CM.n_jobs_from(a.jobs, cfg), a.override_stop)
    else:
        B = select(E1.load_brands(cfg), a.smoke); h = the_hash(B, a.smoke); outdir = f"{OUT_SMOKE if a.smoke else OUT}/run_{h}"
    res = summarize(outdir, h, cfg, B, a.e1_outdir)
    print(f"集計：組 {len(res[0])}（収束の組 {int(res[0].conv.sum())}）、E1 の格子との比較 {'あり' if len(res) > 1 else 'なし'} → {outdir}")


if __name__ == "__main__":
    main()
