"""Phase 5 の段階的な MMM（model_spec v0.4 §9）。stage で要素を足していく。
M0：y/ȳ_g = α_g + 系列別フーリエ(3次) + Σ_m β_{m,g} Hill(Adstock(A)/Ā_{g,m}; K_m, S_m) + ε,  ε ~ N(0, σ_g)
M1：M0 + 暦週FE τ_t + 系列別の104週トレンド s_g(t) + 祝日 δ_{g,h}（BFCM・年末）（§3.3）
M2：M1 + 誤差を AR(1)・Student-t・スケール ∝ ベースライン μ_{g,t}（§3.5）。初週は定常分布。
log β_{m,g} ~ N(a_m, η_m²)（非中心化）。λ, K, S は媒体ごとに全系列共通（D4, D5）。
a_m の事前分布は「普段の支出（u=1）での効果」の対数 a'_m = a_m − log(1+K_m^{S_m}) に置く。K ≫ 1 のとき Hill は
(u/K)^S にほぼ等しく、β と K^S が比でしか識別されない尾根ができて NUTS が進まないため（実データの試走で確認）。尤度は同じ。
データは系列×週の行列（T_max 列）に詰め、観測のないセルは mask で尤度から外す。系列内に欠けた週はない。
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd

from common.baseline import fourier, spline

MEDIA = ["google_paid_search_spend", "google_shopping_spend", "google_pmax_spend", "google_display_spend",
         "google_video_spend", "meta_facebook_spend", "meta_instagram_spend", "meta_other_spend", "tiktok_spend"]
L, ORDER, KNOT = 8, 3, 104
STAGES = {"M0": 0, "M1": 1, "M2": 2}


def holidays(weeks: pd.DatetimeIndex) -> np.ndarray:
    """祝日のダミー（週の月曜日で判定）。BFCM：ブラックフライデーを含む週とサイバーマンデーの週。年末：12/25 を含む週とその翌週。"""
    out = np.zeros((len(weeks), 2))
    for y in range(weeks.year.min() - 1, weeks.year.max() + 1):
        nov1 = pd.Timestamp(y, 11, 1)
        bf = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7 + 22)   # 感謝祭（11月の第4木曜日）の翌日
        xm = pd.Timestamp(y, 12, 25)
        for h, mon in [(0, bf - pd.Timedelta(days=bf.weekday())), (1, xm - pd.Timedelta(days=xm.weekday()))]:
            out[(weeks == mon) | (weeks == mon + pd.Timedelta(days=7)), h] = 1
    return out


def to_panel(w, media=MEDIA):
    """週次の長いデータ（load_weekly の出力）を系列×週の行列にする。各系列は左詰め（列 0 が系列の初週）。"""
    w = w.sort_values(["mmm_timeseries_id", "week"])
    ids = w.mmm_timeseries_id.unique()
    G, T = len(ids), w.groupby("mmm_timeseries_id").size().max()
    Y = np.zeros((G, T)); A = np.zeros((G, T, len(media))); mask = np.zeros((G, T), bool)
    t_cal = np.zeros((G, T), int)   # 暦の週番号（フーリエの位相と暦週FEを全系列でそろえる）
    B = np.zeros((G, T, 5)); H = np.zeros((G, T, 2))
    t0 = w.week.min()
    for g, (sid, d) in enumerate(w.groupby("mmm_timeseries_id", sort=True)):
        n = len(d)
        Y[g, :n] = d.rev.to_numpy(); A[g, :n] = d[media].to_numpy(); mask[g, :n] = True
        k0 = (d.week.iloc[0] - t0).days // 7
        t_cal[g] = k0 + np.arange(T)
        # 系列の長さで節点の数が変わる（3〜5列）。切断べき基底は列どうしの相関が高く（t, t², t³）、係数が打ち消し合う尾根で
        # チェーンが混ざらないので、QR で直交化して標準偏差 1 にそろえる（張る関数の空間は同じ）
        q = np.linalg.qr(spline(np.arange(n), KNOT))[0]
        B[g, :n, : q.shape[1]] = q / q.std(0)
        H[g, :n] = holidays(pd.DatetimeIndex(d.week))
    ybar = np.array([Y[g, mask[g]].mean() for g in range(G)])
    pos = A > 0
    abar = np.where(pos.any(1), A.sum(1) / np.maximum(pos.sum(1), 1), 1.0)   # 正の支出の平均（D5）
    F = fourier(t_cal.ravel(), ORDER).reshape(G, T, 2 * ORDER)
    wk = np.where(mask, t_cal, 0)
    return dict(ids=ids, Y=Y, y=Y / ybar[:, None], A=A, u=A / abar[:, None, :], mask=mask, ybar=ybar,
                abar=abar, has=pos.any(1), F=F, B=B, H=H, wk=wk, n_weeks=int(t_cal[mask].max()) + 1,
                media=list(media))


def adstock(u, lam):
    """正規化した幾何減衰（D4）。u: (G, T, M), lam: (M,)。系列の初週より前の支出は 0 とする。"""
    w = lam[None, :] ** jnp.arange(L + 1)[:, None]            # (L+1, M)
    x = sum(w[l] * jnp.pad(u, ((0, 0), (l, 0), (0, 0)))[:, : u.shape[1]] for l in range(L + 1))
    return x / w.sum(0)


def hill(x, K, S):
    xs = jnp.power(jnp.maximum(x, 1e-12), S)
    return jnp.where(x > 0, xs / (xs + jnp.power(K, S)), 0.0)


def media_effect(u, lam, K, S, beta):
    """Σ_m β_{m,g} h_m。beta: (G, M)。"""
    return (beta[:, None, :] * hill(adstock(u, lam), K, S)).sum(-1)


# ---- 事前分布は configs/priors_mmm.yaml から読む（研究者が判断する値をコードの外に出す。2026-12-01） ----
import os as _os
import yaml as _yaml
PRIORS_FILE = _os.environ.get("MMM_PRIORS", _os.path.join(_os.path.dirname(__file__), "..", "..", "configs", "priors_mmm.yaml"))
with open(PRIORS_FILE, encoding="utf-8") as _f:
    PRIORS = _yaml.safe_load(_f)


def PR(name):
    """設定ファイルの名前 name の事前分布を、NumPyro の分布にして返す（例：lam → Beta(1, 3)）。"""
    p = PRIORS[name]
    return getattr(dist, p["分布"])(*[float(v) for v in p["値"]])



def model(u, F, mask, y=None, stage=0, B=None, H=None, wk=None, n_weeks=None, keep_mu=False,
          cf=None, cfz=None, cf_delta=0.0, cf_units="std", common_beta=False, s_min=0.0, lam_fixed=None, s_fixed=None,
          base_kind="full", no_pool=False):
    """段ごとの推定（docs/design/model_build_up.md）で足した引数：base_kind = "book" なら書籍と同じベースライン
    （切片 + フーリエ 2 次 + 線形トレンド + 祝日 2 つ。係数は縮めない N(0, 1)。stage = 0 のときだけ）。no_pool = True なら
    β_gm = exp(a1_gm + log(1 + K^S))、a1_gm ~ N(−3.5, 1.5) をブランドごとに独立（階層なし）。stage < 2 で cf を与えると、補正項を y の平均に足す。
    M3（docs/design/design_dynamic_copula_step3f.md §12）で足した引数。既定値なら M0〜M2 と同じ。
    cf, cfz：(G, T, M) の制御項 Ĉ と第1段の ẑ（補正しない組と初めの L0 週は 0）。stage = 2 のときだけ使う。
    革新項 ξ_t = ε_t − ρε_{t-1} の条件付き平均を Σ_m γ_m (1 + δ ẑ_m) Ĉ_m とする（δ = cf_delta）。cf_units = "std" なら ξ の尺度（σ_g × ベースライン）を掛けた
    標準化した単位、"raw" なら正規化した売上の単位。common_beta = True なら β_{m,g} = exp(a_m)（全系列共通、異質性なし）。
    s_min > 0 なら Hill の形 S = s_min + Gamma(3, 3)（S が 0 に近いと Hill が出稿の有無の関数になるのを防ぐ確認用）。
    lam_fixed・s_fixed：長さ M の配列で、nan でない媒体はその値に固定する（§13 の仕様比較）。固定した媒体の元の標本（lam_raw / S_raw）は使われない。"""
    G, _, M = u.shape
    with numpyro.plate("m", M):
        if lam_fixed is None:
            lam = numpyro.sample("lam", PR("lam"))
        else:
            lf = jnp.asarray(lam_fixed)
            lam = numpyro.deterministic("lam", jnp.where(jnp.isnan(lf), numpyro.sample("lam_raw", PR("lam")), jnp.nan_to_num(lf)))
        K = numpyro.sample("K", PR("K"))
        if s_fixed is not None:
            sf = jnp.asarray(s_fixed)
            S = numpyro.deterministic("S", jnp.where(jnp.isnan(sf), numpyro.sample("S_raw", PR("S")), jnp.nan_to_num(sf)))
        elif s_min == 0:
            S = numpyro.sample("S", PR("S"))
        else:
            S = numpyro.deterministic("S", s_min + numpyro.sample("S_ex", PR("S")))
        if not no_pool:
            a1 = numpyro.sample("a1", PR("a1"))    # 普段の支出での効果の中央値 ≈ 売上の 3%
            eta = numpyro.sample("eta", PR("eta"))
    tau_g = numpyro.sample("tau_gamma", PR("tau_gamma"))
    with numpyro.plate("g", G):
        alpha = numpyro.sample("alpha", PR("alpha"))
        sigma = numpyro.sample("sigma", PR("sigma"))
        gamma = numpyro.sample("gamma", dist.Normal(0.0, 1.0).expand([F.shape[-1]]).to_event(1)) * tau_g
        if no_pool:
            a1g = numpyro.sample("a1g", PR("a1g").expand([M]).to_event(1))
        else:
            z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([M]).to_event(1))
        if base_kind == "book":
            gb = numpyro.sample("gamma_book", PR("gamma_book").expand([4]).to_event(1))
            sl = numpyro.sample("slope", PR("slope"))
            db = numpyro.sample("delta_book", PR("delta_book").expand([2]).to_event(1))
    if no_pool:
        beta = numpyro.deterministic("beta", jnp.exp(a1g + jnp.log1p(jnp.power(K, S))[None, :]))
    else:
        a = numpyro.deterministic("a", a1 + jnp.log1p(jnp.power(K, S)))
        beta = numpyro.deterministic("beta", jnp.broadcast_to(jnp.exp(a), (G, M)) if common_beta else jnp.exp(a + eta * z))
    if base_kind == "book":
        assert stage == 0
        n_obs = mask.sum(1)
        tr = jnp.arange(mask.shape[1])[None, :] / n_obs[:, None] - 0.5             # 系列ごとの線形トレンド
        base = alpha[:, None] + jnp.einsum("gtk,gk->gt", F[..., np.array([0, 1, 3, 4])], gb) + sl[:, None] * tr \
            + jnp.einsum("gth,gh->gt", H, db)
    else:
        base = alpha[:, None] + jnp.einsum("gtk,gk->gt", F, gamma)
    if stage >= 1 and base_kind != "book":
        # 暦週FE（全系列に共通のショック）。平均 0 に中心化して α_g と分ける
        s_tau = numpyro.sample("s_tau", PR("s_tau"))
        tau = numpyro.sample("tau_raw", dist.Normal(0.0, 1.0).expand([n_weeks]).to_event(1)) * s_tau
        tau = numpyro.deterministic("tau", tau - tau.mean())
        # 系列別の104週トレンド（基底は系列ごとに標準化）。滑らかさの尺度 s_trend は全系列共通（§4）
        s_tr = numpyro.sample("s_trend", PR("s_trend"))
        s_h = numpyro.sample("s_holiday", PR("s_holiday"))
        with numpyro.plate("g1", G):
            c = numpyro.sample("trend_raw", dist.Normal(0.0, 1.0).expand([B.shape[-1]]).to_event(1)) * s_tr
            delta = numpyro.sample("delta_raw", dist.Normal(0.0, 1.0).expand([2]).to_event(1)) * s_h
        base = base + tau[wk] + jnp.einsum("gtk,gk->gt", B, c) + jnp.einsum("gth,gh->gt", H, delta)
    mu = base + media_effect(u, lam, K, S, beta)
    if keep_mu:
        numpyro.deterministic("mu", mu)
    if stage < 2:
        mu_obs = mu
        if cf is not None:
            with numpyro.plate("m_cf", cf.shape[-1]):
                gcf = numpyro.sample("gamma_cf", PR("gamma_cf"))
            mu_obs = mu + jnp.einsum("gtm,m->gt", cf, gcf)
        if keep_mu:                                                  # 当てはめ・予測の値（誤差が独立なので一歩先の予測 = 平均）
            numpyro.deterministic("pred1", mu_obs)
        with numpyro.handlers.mask(mask=mask):
            numpyro.sample("y", dist.Normal(mu_obs, sigma[:, None]), obs=y)
        return
    # M2：ε_t = ρ ε_{t-1} + ξ_t, ξ ~ t_ν(0, σ_g μ_{g,t})。μ はベースライン（媒体を除く）で、正に保つため softplus を通し、下限を平均売上の 5% にする（§3.3）。
    # 系列は左詰めで欠けた週がないので、列 0 が初週、列 t と t-1 はともに観測されている。
    rho = numpyro.sample("rho", PR("rho"))
    nu = numpyro.sample("nu", PR("nu"))
    scale = sigma[:, None] * (jax.nn.softplus(20 * (base - 0.05)) / 20 + 0.05)
    e = y - mu
    loc = 0.0
    if cf is not None:
        with numpyro.plate("m_cf", cf.shape[-1]):                  # 制御項の列数（媒体別に加えて総額の列を足せる。§14）
            gcf = numpyro.sample("gamma_cf", PR("gamma_cf"))
        loc = jnp.einsum("gtm,m->gt", (1 + cf_delta * cfz) * cf, gcf)[:, 1:]
        loc = loc * (scale[:, 1:] if cf_units == "std" else 1.0)
    if keep_mu:                                                      # 標準化した革新 η̂ = (ξ − 条件付き平均)/尺度（D-6 の診断用）
        numpyro.deterministic("eta_std", (e[:, 1:] - rho * e[:, :-1] - loc) / scale[:, 1:])
        # 一歩先の予測 ŷ_t = μ_t + ρ(y_{t-1} − μ_{t-1}) + 条件付き平均（列 0 は μ_0）。精度（R²・外部の 13 週の誤差）の計算用
        numpyro.deterministic("pred1", jnp.concatenate([mu[:, :1], mu[:, 1:] + rho * e[:, :-1] + loc], 1))
    with numpyro.handlers.mask(mask=mask[:, 0]):
        numpyro.sample("y_first", dist.StudentT(nu, 0.0, scale[:, 0] / jnp.sqrt(1 - rho**2)), obs=e[:, 0])
    with numpyro.handlers.mask(mask=mask[:, 1:]):
        numpyro.sample("y_innov", dist.StudentT(nu, loc, scale[:, 1:]), obs=e[:, 1:] - rho * e[:, :-1])


def model_args(P, stage, **kw):
    """model に渡す引数。stage は "M0", "M1" など。"""
    return dict(u=P["u"], F=P["F"], mask=P["mask"], stage=STAGES[stage], B=P["B"], H=P["H"], wk=P["wk"],
                n_weeks=P["n_weeks"], **kw)


def mroas(p, P, window=52, scale=1.01):
    """mROAS_{m,g}（§2）を事後標本ごとに計算する。p: 事後標本の dict、P: to_panel の出力。
    返り値 (S, G, M)。期間 W は系列の終わりの L 週前までの window 週で、持ち越しの L 週がすべて観測の中に入る（2026-11-25 合意）。
    補正項などの誤差側の項は使わず、媒体の項の差だけで計算する（反実仮想で選択の仕組みは動かさない）。"""
    u, mask, ybar = P["u"], P["mask"], P["ybar"]
    G, T, M = u.shape
    n = mask.sum(1)
    tt = np.arange(T)[None, :]
    inW = (tt >= (n - L - window)[:, None]) & (tt < (n - L)[:, None]) & mask   # (G, T)
    out = np.zeros((len(p["lam"]), G, M))
    for s in range(len(p["lam"])):
        lam, K, S, beta = (jnp.asarray(p[k][s]) for k in ("lam", "K", "S", "beta"))
        base = hill(adstock(u, lam), K, S)                                     # (G, T, M)
        for m in range(M):
            u1 = u.copy(); u1[..., m] = np.where(inW, u[..., m] * scale, u[..., m])
            d = (hill(adstock(u1, lam), K, S)[..., m] - base[..., m]) * beta[:, None, m]
            dY = (np.asarray(d) * mask).sum(1) * ybar                          # 通貨単位の増分売上
            dA = (scale - 1) * (P["A"][..., m] * inW).sum(1)
            out[s, :, m] = np.where(dA > 0, dY / np.where(dA > 0, dA, 1), np.nan)
    return out
