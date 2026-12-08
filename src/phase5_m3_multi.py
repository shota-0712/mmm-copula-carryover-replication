"""M3-2：複数媒体の同時推定（部分的な内生性補正の中間モデル）。使い方：PYTHONPATH=src python src/phase5_m3_multi.py [B]
docs/design/design_dynamic_copula_step3f.md §10。

標本：5 媒体のどれかで基準（9 割以上の週で支出、80 週以上）を満たす 65 系列。M3-2c だけ paid_search と facebook の両方が基準を満たす 19 系列。
指標 I_im：系列 i で媒体 m が基準を満たすなら 1。制御項 Ĉ_m は I_im = 1 の系列でだけ作り、それ以外は 0（補正しない＝「内生性が未補正」で、外生とはみなさない）。
正規化：y = 純売上/系列平均。u_m = 支出/系列の正の支出の平均（支出が一度もない媒体は 0）。β_m・γ_m は全系列共通。
第1段（I_im = 1 の組ごと、M3-1 と同じ）：u_mt ~ 1 + y_{t-1} + u_{m,t-1..t-8} + フーリエ 3 次（暦）+ 線形トレンド。σ̂ は一次式。他の媒体の履歴は入れていない。
  ゼロ出稿の週（I = 1 では 1 割以下）も連続の場合と同じに扱う：予測値との残差を σ̂ で割って系列内で順位をとる。A = 0 の質点は考慮していないので、その週の Ĉ は正しい条件付き順位ではない。
第2段：y_t − ρy_{t-1} = N_t θ + Σ_m β_m(S_mt(λ_m) − ρS_{m,t-1}(λ_m)) + Σ_m γ_m{1 + δẑ_m}Ĉ_m [+ 他の 4 媒体]。N_t は M3-1b と同じ（系列ごとのベースライン + 暦週FE）。
推定：局外の項を FWL で一度除き、(λ_1..λ_5, ρ) を座標降下（各座標は λ_m の格子 × ρ の格子の全探索）。点推定は 8 つの初期値から行い、最良と局所解の数を記録。
  ブートストラップ（系列単位、B 回）は点推定から座標降下する。局外の射影は全標本で固定（近似）。
モデル：
  M3-1b65：媒体 1 つずつ、65 系列（その媒体の支出がない系列は u = 0）、その媒体に I = 1 の系列で補正。
  M3-2a：5 媒体同時、補正なし。 M3-2b（主）：5 媒体同時、I = 1 の組で補正。 M3-2c：19 系列で M3-2b。
  M3-2d：M3-2b + 他の 4 媒体（display, video, meta_other, tiktok）の当期の支出（λ = 0、補正なし）。
  M3-2b-qd：M3-2b の局外の項に 1 期前の基底（N_{t-1}、日付ダミーの 1 期前を含む）を足す。N_t と N_{t-1} の張る空間は任意の ρ の B_t − ρB_{t-1} を含むので、ベースラインを準差分した場合の確認になる。
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

sys.path.insert(0, "src")
from common.baseline import fourier, spline
from common.weekly import load_weekly
from mmm.model import holidays

MEDIA = ["google_paid_search_spend", "google_shopping_spend", "google_pmax_spend", "meta_facebook_spend", "meta_instagram_spend"]
EXTRA = ["google_display_spend", "google_video_spend", "meta_other_spend", "tiktok_spend"]
SHORT = [m.removesuffix("_spend").removeprefix("google_").removeprefix("meta_") for m in MEDIA]
L0, NLAG = 9, 8
LG = np.round(np.arange(0.0, 0.901, 0.02), 2); NL = len(LG)
RG = np.round(np.arange(-0.5, 0.981, 0.02), 2)
T0 = pd.Timestamp("2020-02-10")
NM, NE = len(MEDIA), len(EXTRA)


def iS(j, li): return 2 * (j * NL + li)                     # noqa: E704
IY1, IY = 2 * NM * NL, 2 * NM * NL + 1
def iC(j): return IY + 1 + 2 * j                             # noqa: E704
def iE(k): return IY + 1 + 2 * NM + 2 * k                    # noqa: E704
NCOL = iE(NE)


def ok_media(d):
    return np.array([(d[m] > 0).mean() >= 0.9 and len(d) >= 80 for m in MEDIA])


def norm_u(x):
    pos = x[x > 0]
    return x / pos.mean() if len(pos) else np.zeros_like(x)


def stock(u, lam):
    S = np.zeros_like(u); S[0] = u[0] / (1 - lam)
    for t in range(1, len(u)):
        S[t] = u[t] + lam * S[t - 1]
    return S


def first_stage(u, y, tc, n_train=None):
    """第1段（行 t ≥ L0）：u_t ~ 1 + y_{t-1} + u_{t-1..t-8} + フーリエ 3 次（暦）+ 線形トレンド。σ̂ は一次式。返り値 (Ĉ, ẑ)。
    n_train を与えると、係数・ẑ の標準化・順位の経験分布を t < n_train の週だけで作り、それ以降の週にも当てはめる（時系列の外部検証用、§13）。"""
    n = len(u); rows = np.arange(L0, n)
    H = np.column_stack([np.ones(len(rows)), y[rows - 1]] + [u[rows - k] for k in range(1, NLAG + 1)] + [fourier(tc[rows], 3), rows / n])
    tr = rows < (n if n_train is None else n_train)
    b = np.linalg.lstsq(H[tr], u[rows][tr], rcond=None)[0]
    p = H @ b; r = u[rows] - p; z = (p - p[tr].mean()) / (p[tr].std() + 1e-12)
    X1 = np.column_stack([np.ones_like(z), z])
    v = r / np.exp(X1 @ np.linalg.lstsq(X1[tr], np.log(np.abs(r[tr]) + 1e-9), rcond=None)[0])
    if n_train is None:
        return norm.ppf(rankdata(v) / (len(v) + 1)), z
    vt = np.sort(v[tr]); q = np.empty_like(v)
    q[tr] = rankdata(v[tr]) / (tr.sum() + 1)                                   # 学習の週は全期間版と同じ定義
    q[~tr] = (np.searchsorted(vt, v[~tr], side="right") + 0.5) / (tr.sum() + 1)   # 外部の週は学習の経験分布
    return norm.ppf(q), z


def series_block(d):
    """1 系列の列（NCOL 列）、局外の基底、診断。"""
    n = len(d); rows = np.arange(L0, n)
    tc = ((d.week - T0).dt.days // 7).to_numpy()
    y = d.rev.to_numpy() / d.rev.mean()
    I = ok_media(d)
    Z = np.zeros((len(rows), NCOL)); diag = []
    for j, m in enumerate(MEDIA):
        u = norm_u(d[m].to_numpy().astype(float))
        for li, lam in enumerate(LG):
            S = stock(u, lam); Z[:, iS(j, li)] = S[rows]; Z[:, iS(j, li) + 1] = S[rows - 1]
        if I[j]:
            C, z = first_stage(u, y, tc)
            Z[:, iC(j)] = C; Z[:, iC(j) + 1] = z * C
            diag.append(dict(media=SHORT[j], zero_share=(d[m].to_numpy()[rows] <= 0).mean()))
    for k, m in enumerate(EXTRA):
        u = norm_u(d[m].to_numpy().astype(float)); Z[:, iE(k)] = u[rows]; Z[:, iE(k) + 1] = u[rows - 1]
    Z[:, IY1] = y[rows - 1]; Z[:, IY] = y[rows]
    Nb = np.column_stack([np.ones(n), fourier(tc, 3), spline(np.arange(n), 104), holidays(pd.DatetimeIndex(d.week))])
    spend = np.array([d[m].sum() for m in MEDIA])
    ratio = np.array([d.rev.mean() / d[m][d[m] > 0].mean() if (d[m] > 0).any() else np.nan for m in MEDIA])
    return dict(Z=Z, N=Nb[rows], N1=Nb[rows - 1], tc=tc[rows], I=I, spend=spend, ratio=ratio, diag=diag)


def residualize(blocks, qd=False):
    gid = np.concatenate([np.full(len(b["Z"]), g) for g, b in enumerate(blocks)])
    Z = np.vstack([b["Z"] for b in blocks]); tc = np.concatenate([b["tc"] for b in blocks])
    Nm = []
    for key in (["N", "N1"] if qd else ["N"]):
        for g, b in enumerate(blocks):
            X = np.zeros((len(Z), b[key].shape[1])); X[gid == g] = b[key]; Nm.append(X)
    ud = np.unique(tc)
    Nm.append((tc[:, None] == ud[None, 1:]).astype(float))
    if qd:
        Nm.append((tc[:, None] - 1 == ud[None, 1:]).astype(float))
    N = np.hstack(Nm)
    Zr = Z - N @ np.linalg.lstsq(N, Z, rcond=None)[0]
    Mg = np.array([Zr[gid == g].T @ Zr[gid == g] for g in range(len(blocks))])
    return Mg, len(Z), Zr, gid


class Spec:
    def __init__(self, media, corrected, extra=False):
        self.media, self.corrected, self.extra = list(media), list(corrected), extra


def ssr_grid(M, spec, li, r_vals, m_vary, delta):
    """媒体 m_vary の λ を格子全体で動かし、ρ も格子で動かしたときの SSR。返り値 (NL, nρ) と係数。"""
    J = spec.media
    base = []
    for j in J:
        base += [("S", j), ("S1", j)]
    base += [("y1", None), ("y", None)]
    base += [(c, j) for j in spec.corrected for c in ("C", "zC")]
    if spec.extra:
        base += [(c, k) for k in range(NE) for c in ("E", "E1")]
    d = len(base); pos = {b: i for i, b in enumerate(base)}

    def idx(li_m):
        out = []
        for kind, j in base:
            if kind in ("S", "S1"):
                l_ = li_m if j == m_vary else li[j]
                out.append(iS(j, l_) + (kind == "S1"))
            elif kind == "y1": out.append(IY1)
            elif kind == "y": out.append(IY)
            elif kind in ("C", "zC"): out.append(iC(j) + (kind == "zC"))
            else: out.append(iE(j) + (kind == "E1"))
        return out
    lis = range(NL) if m_vary is not None else [None]
    Msub = np.array([M[np.ix_(idx(l_), idx(l_))] for l_ in lis])          # (nl, d, d)
    k = len(J) + len(spec.corrected) + (NE if spec.extra else 0)
    P = np.zeros((len(r_vals), d, k)); p = np.zeros((len(r_vals), d))
    for ri, r in enumerate(r_vals):
        c = 0
        for j in J:
            P[ri, pos[("S", j)], c] = 1; P[ri, pos[("S1", j)], c] = -r; c += 1
        for j in spec.corrected:
            P[ri, pos[("C", j)], c] = 1; P[ri, pos[("zC", j)], c] = delta; c += 1
        if spec.extra:
            for kk in range(NE):
                P[ri, pos[("E", kk)], c] = 1; P[ri, pos[("E1", kk)], c] = -r; c += 1
        p[ri, pos[("y", None)]] = 1; p[ri, pos[("y1", None)]] = -r
    MP = np.einsum("lde,rek->lrdk", Msub, P)
    XX = np.einsum("rdk,lrdj->lrkj", P, MP)
    Xy = np.einsum("rd,lrdk->lrk", p, MP)
    yy = np.einsum("rd,lde,re->lr", p, Msub, p)
    XX = XX + 1e-10 * np.eye(k)
    bb = np.linalg.solve(XX, Xy[..., None])[..., 0]
    ssr = yy - np.einsum("lrk,lrk->lr", Xy, bb)
    return ssr, bb


def coord_descent(M, spec, li0, delta, fixed=None, sweeps=30):
    li = dict(li0); r_i = None; last = np.inf
    for _ in range(sweeps):
        for m in spec.media:
            if m == fixed:
                continue
            ssr, _ = ssr_grid(M, spec, li, RG, m, delta)
            a, b = np.unravel_index(np.argmin(ssr), ssr.shape); li[m] = a; r_i = b
        if fixed is not None and all(m == fixed for m in spec.media):
            ssr, _ = ssr_grid(M, spec, li, RG, None, delta); r_i = int(np.argmin(ssr[0]))
        ssr, bb = ssr_grid(M, spec, li, RG[[r_i]], None, delta)
        if last - ssr[0, 0] < 1e-12:
            break
        last = ssr[0, 0]
    return dict(li=li, rho=RG[r_i], ssr=ssr[0, 0], beta=bb[0, 0, :len(spec.media)], gamma=bb[0, 0, len(spec.media):len(spec.media) + len(spec.corrected)])


def starts(spec, rng):
    S = [{m: 0 for m in spec.media}, {m: 25 for m in spec.media}, {m: 40 for m in spec.media}]
    S += [{m: int(rng.integers(0, NL)) for m in spec.media} for _ in range(5)]
    return S


def g8(b, lam):
    return b * (lam ** np.arange(9)).sum()


def run_model(name, Mg, n, spec, blocks, B, rng):
    G = len(Mg); M = Mg.sum(0); rows = []
    res = {}
    for delta in (0.0, -0.25, 0.25):
        if delta != 0 and not spec.corrected:
            continue
        sols = [coord_descent(M, spec, s, delta) for s in starts(spec, rng)]
        best = min(sols, key=lambda s: s["ssr"])
        n_local = len({round(s["ssr"], 8) for s in sols})
        res[delta] = (best, n_local)
    best, n_local = res[0.0]
    boots = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        boots.append(coord_descent(np.einsum("g,gij->ij", w, Mg), spec, best["li"], 0.0))
    for jj, j in enumerate(spec.media):
        lam = LG[best["li"][j]]; b = best["beta"][jj]
        G8b = np.array([g8(s["beta"][jj], LG[s["li"][j]]) for s in boots])
        lamb = np.array([LG[s["li"][j]] for s in boots])
        LR = {}
        for lv in (0.2, 0.4):
            li_f = dict(best["li"]); li_f[j] = int(np.where(LG == lv)[0][0])
            s = coord_descent(M, spec, li_f, 0.0, fixed=j)
            LR[lv] = n * np.log(s["ssr"] / best["ssr"])
        ratio = np.nanmedian([bl["ratio"][j] for bl in blocks])
        row = dict(model=name, media=SHORT[j], n_series=G, n_obs=n, corrected=j in spec.corrected,
                   n_series_I=int(sum(bl["I"][j] for bl in blocks)), beta=b, lam=lam, rho=best["rho"],
                   G8=g8(b, lam), G8_lo=g8(b, lam) - 1.645 * G8b.std(), G8_hi=g8(b, lam) + 1.645 * G8b.std(),
                   lam_boundary=(lamb <= 0.02).mean(), lam_q95=np.quantile(lamb, 0.95),
                   rho_lo=np.quantile([s["rho"] for s in boots], 0.05), rho_hi=np.quantile([s["rho"] for s in boots], 0.95),
                   LR_lam02=LR[0.2], LR_lam04=LR[0.4], n_local_optima=n_local, mroas8=g8(b, lam) * ratio)
        if spec.corrected:
            for delta, key in ((-0.25, "G8_dm025"), (0.25, "G8_dp025")):
                bd = res[delta][0]; row[key] = g8(bd["beta"][jj], LG[bd["li"][j]])
            if j in spec.corrected:
                row["gamma"] = best["gamma"][spec.corrected.index(j)]
        rows.append(row)
    print(f"{name} 終わり", flush=True)
    return rows, best


def main(B=200):
    w = load_weekly().sort_values(["mmm_timeseries_id", "week"])
    rng = np.random.default_rng(20261126)
    ds = [d for _, d in w.groupby("mmm_timeseries_id") if ok_media(d).any()]
    blocks = [series_block(d) for d in ds]
    print(f"系列 {len(blocks)}", flush=True)
    Mg, n, Zr, gid = residualize(blocks)
    allm = list(range(NM))
    corr_all = [j for j in allm if any(b["I"][j] for b in blocks)]
    out = []
    for j in allm:
        r, _ = run_model("M3-1b65", Mg, n, Spec([j], [j]), blocks, B, rng); out += r
    r, _ = run_model("M3-2a", Mg, n, Spec(allm, []), blocks, B, rng); out += r
    r, best2b = run_model("M3-2b", Mg, n, Spec(allm, corr_all), blocks, B, rng); out += r
    r, _ = run_model("M3-2d", Mg, n, Spec(allm, corr_all, extra=True), blocks, B, rng); out += r
    Mq, nq, *_ = residualize(blocks, qd=True)
    r, _ = run_model("M3-2b-qd", Mq, nq, Spec(allm, corr_all), blocks, B, rng); out += r
    sub = [b for b in blocks if b["I"][0] and b["I"][3]]
    Ms, ns, *_ = residualize(sub)
    corr_sub = [j for j in allm if any(b["I"][j] for b in sub)]
    r, _ = run_model("M3-2c", Ms, ns, Spec(allm, corr_sub), sub, B, rng); out += r
    d = pd.DataFrame(out); d.to_csv("results/phase5_m3_multi.csv", index=False)

    # 診断：媒体間の相関（局外の項を除いた当期の支出、λ = 0）と Ĉ の相関、VIF、未補正の支出割合、ゼロ出稿
    U = np.column_stack([Zr[:, iS(j, 0)] for j in allm])
    cu = pd.DataFrame(np.corrcoef(U.T), index=SHORT, columns=SHORT)
    Iall = np.array([[b["I"][j] for j in allm] for b in blocks])
    cc = pd.DataFrame(index=SHORT, columns=SHORT, dtype=float)
    Craw = np.vstack([b["Z"][:, [iC(j) for j in allm]] for b in blocks])
    for a, b_ in itertools.combinations(allm, 2):
        mask = Iall[gid, a] & Iall[gid, b_]
        if mask.sum() > 50:
            cc.iloc[a, b_] = cc.iloc[b_, a] = np.corrcoef(Craw[mask, a], Craw[mask, b_])[0, 1]
    li = best2b["li"]; rho = best2b["rho"]
    X = np.column_stack([Zr[:, iS(j, li[j])] - rho * Zr[:, iS(j, li[j]) + 1] for j in allm])
    R = np.corrcoef(X.T); vif = np.diag(np.linalg.inv(R))
    share = np.array([b["spend"][~b["I"]].sum() / max(b["spend"].sum(), 1e-12) for b in blocks])
    zs = pd.DataFrame([x for b in blocks for x in b["diag"]]).groupby("media").zero_share.agg(["mean", "max"])
    with open("results/phase5_m3_multi_diag.txt", "w") as f:
        f.write(f"系列 {len(blocks)}、M3-2c の系列 {len(sub)}\n補正する組の数（媒体ごと）：{dict(zip(SHORT, Iall.sum(0).tolist(), strict=True))}\n\n")
        f.write("局外の項を除いた当期の支出の相関（65 系列をまとめて）\n" + cu.round(3).to_string() + "\n\n")
        f.write("Ĉ の相関（両方の媒体が I = 1 の系列）\n" + cc.round(3).to_string() + "\n\n")
        f.write("M3-2b の推定値での準差分した広告ストックの VIF：" + ", ".join(f"{s} {v:.2f}" for s, v in zip(SHORT, vif, strict=True)) + "\n\n")
        f.write(f"未補正の組の支出割合（系列ごと、5 媒体の支出のうち I = 0 の媒体の割合）：平均 {share.mean():.3f}、中央値 {np.median(share):.3f}、"
                f"0 より大きい系列 {np.mean(share > 0):.3f}、0.5 超 {np.mean(share > 0.5):.3f}\n\n")
        f.write("I = 1 の組のゼロ出稿の割合（第2段の週）\n" + zs.round(4).to_string() + "\n")
    print(Path("results/phase5_m3_multi_diag.txt").read_text())
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 40)
    print(d.drop(columns=["n_obs"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
