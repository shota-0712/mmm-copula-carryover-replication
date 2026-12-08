# [replication package] Only file paths were changed in this file (no computation was changed):
#   NUMBA_CACHE default: a machine-specific absolute temp path -> $TMPDIR/e1e2_numba_cache (override with E1E2_NUMBA_CACHE_DIR).
"""E1・E2 の本番 runner の共通部品（2026-12-07）。新しい推定量は作らない。推定は src/mcmc_posctrl.fit_k2（本番 K2・kflogcg の写し）だけ。
事前登録：docs/design/e1_realdata_bsens_prereg_20261207.md、docs/design/e2_rho_sweep_mcmc_prereg_20261207.md、configs/e1_e2_prereg_20261207.yaml。
- BLAS は 1 スレッド（numpy を読む前に環境変数を固定。子のプロセスも引き継ぐ）。並列は 1 プロセス 1 当てはめ、上限は設定の jobs_max。
- 再開：出力先は「設定・コード・入力・ライブラリの版・実行の種類（本番／確かめ）」のハッシュで分ける。各当てはめの出力には、
  その当てはめの鍵（実配列・C・seed を含む）と出力のチェックサムを付け、合わなければ読まずにエラーで止める（古い出力を読み替えない）。
- 再試行：初回が収束の基準を満たさない（例外を含む）当てはめだけ 1 回。初回の診断を途中状態として保存し、再開では再試行だけを回す。
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
# numba のキャッシュは results の外の一時の場所へ（既定の ~/.pytensor/numba が 14GB まで膨らんだ。2026-12-07）。子のプロセスも引き継ぐ
NUMBA_CACHE = os.environ.get("E1E2_NUMBA_CACHE_DIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "e1e2_numba_cache"))  # [replication] path only
os.environ["NUMBA_CACHE_DIR"] = NUMBA_CACHE
os.makedirs(NUMBA_CACHE, exist_ok=True)
MIN_FREE_GB = 3.0                                          # 実行の前と各当てはめの後に、空きがこれ未満なら止める

import hashlib  # noqa: E402
import importlib.metadata as _md  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import yaml  # noqa: E402

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
CFG_PATH = "configs/e1_e2_prereg_20261207.yaml"
# 結果に効くコード（直接・間接の依存）。どれかが変われば別のハッシュの出力先になる
CODE_FILES = ["e1e2_common.py", "mcmc_posctrl.py", "book_mmm_kf_fit.py", "book_mmm_dyn_fit.py", "semisynth_compare.py", "breakeven_T.py"]
LIBS = ["numpy", "scipy", "pandas", "pymc", "pytensor", "arviz", "xarray"]
SMOKE_SAMPLER = dict(draws=100, tune=100)                 # 登録の小規模確認：各鎖 tune/draws 各 100
SMOKE_RETRY = dict(draws=200, tune=200)                   # 失敗時 各 200


def load_cfg():
    raw = open(CFG_PATH, "rb").read()
    return yaml.safe_load(raw), raw


def sha_bytes(*bs):
    h = hashlib.sha256()
    for b in bs:
        h.update(b if isinstance(b, bytes) else str(b).encode())
    return h.hexdigest()


def sha_file(path):
    return sha_bytes(open(path, "rb").read())


def sha_array(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        if a is None:
            h.update(b"None"); continue
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def versions():
    v = {"python": platform.python_version()}
    for lib in LIBS:
        try:
            v[lib] = _md.version(lib)
        except Exception:
            v[lib] = "missing"
    return v


def git_commit():
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src/", CFG_PATH], capture_output=True, text=True).stdout.strip()
        return c + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def run_hash(runner_file, inputs, mode, extra=None):
    """出力先を決めるハッシュ：設定ファイル全体・runner と依存コード・入力ファイル全体・ライブラリの版・mode（本番／smoke）"""
    _, raw = load_cfg()
    parts = [b"cfg", raw, b"mode", mode, b"extra", json.dumps(extra or {}, sort_keys=True, default=str), b"ver", json.dumps(versions(), sort_keys=True)]
    for f in [os.path.basename(runner_file)] + CODE_FILES:
        parts += [f.encode(), open(os.path.join(SRC, f), "rb").read()]
    for p in inputs:
        parts += [p.encode(), open(p, "rb").read()]
    return sha_bytes(*parts)[:12]


def write_json(obj, path):
    """原子の書き込み（一時のファイルに書いてから名前を替える）"""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, ensure_ascii=False, default=_js)
    os.replace(tmp, path)


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def prepare_outdir(outdir, h, meta, explicit):
    """出力先の来歴を確かめる。既存の来歴のハッシュが違えばエラー（古い結果を読み替えない）。停止の印があれば無言で再開しない"""
    os.makedirs(outdir, exist_ok=True)
    pv = f"{outdir}/provenance.json"
    if os.path.exists(pv):
        old = json.load(open(pv))
        if old.get("hash") != h:
            raise RuntimeError(f"出力先 {outdir} は別の版（hash {old.get('hash')}）の結果。現在の hash は {h}。古い結果は使わない")
    else:
        if explicit and any(f for f in os.listdir(outdir) if not f.startswith(".")):
            raise RuntimeError(f"指定の出力先 {outdir} に来歴の無いファイルがある")
        write_json(dict(meta, hash=h), pv)
    return pv


def check_stop(outdir, override):
    st = f"{outdir}/stopped.json"
    if os.path.exists(st) and not override:
        raise RuntimeError(f"{st} がある：停止の条件に達した run。無言で再開しない（判断のうえ --override-stop で再開し、その旨を記録する）")
    if os.path.exists(st) and override:
        write_json(dict(json.load(open(st)), override_at=time.strftime("%Y-%m-%d %H:%M:%S")), f"{outdir}/stopped_overridden_{int(time.time())}.json")
        os.remove(st)


# ---------------------------------------------------------------- 1 つの当てはめ（初回 → 必要なら再試行 1 回）
def sampler_for(cfg, attempt, seed, smoke):
    s = cfg["sampler"]; rt = cfg["convergence"]["retry"]
    if attempt == 1:
        d = dict(draws=s["draws"], tune=s["tune"], chains=s["chains"], cores=s["cores"], target_accept=s["target_accept"], random_seed=int(seed))
        if smoke:
            d.update(SMOKE_SAMPLER)
    else:
        d = dict(draws=rt["draws"], tune=rt["tune"], chains=s["chains"], cores=s["cores"], target_accept=rt["target_accept"], random_seed=int(seed))
        if smoke:
            d.update(SMOKE_RETRY)
    return d


def conv_check(f, cfg, sampler):
    """登録の収束基準：全パラメータ（補正・季節を含む）の R̂ ≤ 1.01、bulk ESS ≥ 400、発散 ≤ 1%、mROAS が有限"""
    c = cfg["convergence"]; n = sampler["draws"] * sampler["chains"]
    finite = bool(np.isfinite(f["mP"]).all() and np.isfinite(f["beta"]).all())
    ok = bool(np.isfinite(f["rhat"]) and f["rhat"] <= c["rhat_max"] and np.isfinite(f["ess"]) and f["ess"] >= c["bulk_ess_min"]
              and f["div"] <= c["divergence_fraction_max"] * n and finite)
    return ok, dict(rhat=float(f["rhat"]), ess=float(f["ess"]), div=int(f["div"]), div_frac=float(f["div"]) / n, finite=finite, n_draws=n)


def mcse_median(x, chains):
    """mP（10 個おき、鎖の順に並ぶ）の中央値の MCSE。ArviZ の quantile 法に (鎖, 標本) の形で渡す。計算できなければ NaN"""
    try:
        import arviz as az
        a = np.asarray(x, float).reshape(chains, -1)
        return float(az.mcse(a, method="quantile", prob=0.5))
    except Exception:
        return float("nan")


def summarize_fit(f, M, chains):
    """当てはめの結果から保存する量（媒体ごと）。効果の値はファイルに書くだけで、runner は表示しない"""
    out = []
    for j in range(M):
        mp = f["mP"][j]; me = f["mE"][j]; b = f["beta"][j]
        g = f["gcop"]
        out.append(dict(mP_med=float(np.median(mp)), mP_lo90=float(np.percentile(mp, 5)), mP_hi90=float(np.percentile(mp, 95)),
                        mP_mcse_med=mcse_median(mp, chains),
                        mE_med=float(np.median(me)) if np.isfinite(me).all() else float("nan"),
                        mE_lo90=float(np.percentile(me, 5)) if np.isfinite(me).all() else float("nan"),
                        mE_hi90=float(np.percentile(me, 95)) if np.isfinite(me).all() else float("nan"),
                        beta_med=float(np.median(b)), beta_frac_lt025=float((b < 0.025).mean()),
                        alpha_med=float(np.median(f["alpha"][j])), lam_med=float(np.median(f["lam"][j]))))
    gc = [float(np.median(g[i])) for i in range(g.shape[0])] if g is not None and len(g) else []
    return out, gc


def fit_with_retry(fit_fn, kw, cfg, seeds, smoke, state_path):
    """初回 → 失敗なら再試行 1 回。初回の診断は state_path に途中状態として保存（再開では初回をやり直さない）"""
    attempts = []
    if os.path.exists(state_path):
        attempts = json.load(open(state_path))["attempts"]
    res = None
    for k in (1, 2):
        if k <= len(attempts):
            continue                                   # 途中状態から再開：初回は失敗として記録済み
        smp = sampler_for(cfg, k, seeds[k - 1], smoke)
        t0 = time.time()
        try:
            f = fit_fn(sampler=smp, **kw)
            ok, diag = conv_check(f, cfg, smp); err = ""
        except Exception as ex:                       # 例外で止まった当てはめは失敗
            f = None; ok = False; diag = {}; err = repr(ex)[:400]
        rec = dict(attempt=k, sampler=smp, ok=ok, error=err, seconds=time.time() - t0, **diag)
        attempts.append(rec)
        if ok or k == 2:
            res = f
            break
        write_json(dict(attempts=attempts), state_path)
    return res, attempts


# ---------------------------------------------------------------- 出力の書き込みと再開の確かめ
def job_done(path, job_key, h):
    """終わった当てはめなら記録を返す。鍵・ハッシュ・チェックサムが合わなければエラー（読み替えない）"""
    meta = path + ".meta.json"
    if not os.path.exists(path) or not os.path.exists(meta):
        return None
    m = json.load(open(meta))
    if m.get("hash") != h or m.get("job_key") != job_key:
        raise RuntimeError(f"既存の出力 {path} の鍵が今の仕事と違う（hash {m.get('hash')} / {h}）")
    if m.get("sha256") != sha_file(path):
        raise RuntimeError(f"既存の出力 {path} のチェックサムが合わない（破損の疑い）")
    return json.load(open(path))


def save_job(path, rec, job_key, h):
    write_json(rec, path)
    write_json(dict(hash=h, job_key=job_key, sha256=sha_file(path), written=time.strftime("%Y-%m-%d %H:%M:%S")), path + ".meta.json")


def load_done(outdir, h):
    """出力先の全当てはめを読み、各々のチェックサムを確かめる"""
    import glob
    recs = []
    for p in sorted(glob.glob(f"{outdir}/fits/*.json")):
        if p.endswith(".meta.json") or ".state" in p or ".tmp" in p:
            continue
        m = json.load(open(p + ".meta.json"))
        if m["hash"] != h or m["sha256"] != sha_file(p):
            raise RuntimeError(f"{p}：ハッシュかチェックサムが合わない")
        recs.append(json.load(open(p)))
    return recs


def free_gb(path="."):
    import shutil
    return min(shutil.disk_usage(path).free, shutil.disk_usage(NUMBA_CACHE).free) / 1e9


def disk_guard(where="開始前"):
    """空きが MIN_FREE_GB 未満なら止める（結果・キャッシュの書き込みの途中で落ちるのを防ぐ）"""
    f = free_gb()
    if f < MIN_FREE_GB:
        raise SystemExit(f"{where}：ディスクの空き {f:.1f}GB が {MIN_FREE_GB}GB 未満。止める（NUMBA_CACHE_DIR={NUMBA_CACHE}）")
    return f


def n_jobs_from(args_jobs, cfg):
    j = int(args_jobs or os.environ.get("E1E2_JOBS", cfg["resources"]["jobs_max"]))
    if j > cfg["resources"]["jobs_max"]:
        raise SystemExit(f"並列 {j} は登録の上限 {cfg['resources']['jobs_max']} を超える")
    return j
