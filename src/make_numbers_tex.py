"""E1・E2 の集計（results/ の CSV・JSON）から paper/numbers.tex を書き出す（2026-12-07）。

本文の E1・E2 の数値はすべて numbers.tex のマクロで受ける（本文に手で数値を書かない）。
結果がまだ無いマクロは \\notcomputed{...} になり、組むと「[not computed: ...]」と出る。

読むもの（どれも各 runner の summarize が書く集計。当てはめの fits/ は読まない）
  E1 主：results/e1_bsens_20261207/run_<hash>/ の crossing_table.csv・width_summary.csv・diff_80_vs_112.csv・
          pair_table.csv・convergence_by_spec.csv（src/e1_bsens_run.py の summarize）
  E1 副 C_A：results/e1_ca_20261207/run_<hash>/ の ca_six_spec_crossing.csv・ca_vs_grid_pairs.csv（src/e1_ca_run.py の summarize）
  E2：results/e2_rho_sweep_20261207/run_<hash>/ の judgement.csv・judgement_overall.json・ca_secondary_by_rho.csv、
       副の表（事後の追加、2026-12-07）の main_by_rho.csv（beta_err_mean・beta_err_sd）・secondary_by_cell.csv（U0_NONE の行）
       （src/e2_rho_sweep_run.py の summarize）
出力先の run_<hash> が 2 つ以上あるときは黙って選ばずに止める（--e1-dir などで明示する）。_smoke の出力は既定では読まない。

使い方
  python3 src/make_numbers_tex.py                       （結果が無ければ全部 \\notcomputed のまま書く）
  python3 src/make_numbers_tex.py --e1-dir results/e1_bsens_20261207/run_xxx --e2-dir ... --ca-dir ...
  python3 src/make_numbers_tex.py --fig2                （E1 の pair_table.csv があれば paper/figures/fig2_e1_ranges.pdf も描く）
  python3 src/make_numbers_tex.py --test                （smoke の出力の形で読めるかだけ確かめる。paper/ には書かない）
"""
import argparse
import ast
import glob
import json
import math
import os
import sys
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "numbers.tex")
FIG2 = os.path.join(ROOT, "paper", "figures", "fig2_e1_ranges.pdf")
E1_BASE = "results/e1_bsens_20261207"
E2_BASE = "results/e2_rho_sweep_20261207"
CA_BASE = "results/e1_ca_20261207"

G_NAMES = {0.2: "Gtwo", 0.4: "Gfour", 0.6: "Gsix", 0.8: "Geight", 1.0: "Gten"}   # 利益率 g（登録 E1 4 節）
RHO_NAMES = {0.0: "Zero", 0.3: "Three", 0.6: "Six", 0.8: "Eight", 0.95: "NineFive"}
E2_METHODS = {"NONE": "None", "C0": "Czero", "Cphi": "Cphi"}   # 副の表（真値 β からの誤差）の腕
E2_ROWS = ["A", "B", "C", "D", "E", "F"]   # judgement.csv の row 0..5（登録 E2 9.2 節の表の順）
VERDICT = {
    "支持": "supported",
    "不一致": "not supported",
    "保留": "undecided",
    "判定不能（収束・欠測）": "undecidable (too few converged replications)",
    "判定不能（交絡の操作／検出の不足）": "undecidable (positive control not met)",
    "判定不能（比の分母が非正の再抽出あり）": "undecidable (non-positive denominator in a resample)",
}
ROW_EN = {
    "below_phi_R0(.6)": "over-correction below $\\phi$",
    "above_phi_R0(.95)": "under-correction above $\\phi$",
    "zero_now_R0(.8)": "contemporaneous zero at $\\phi$",
    "zero_inn_Rphi(0)": "innovation zero at $\\rho = 0$",
    "pos_inn_Rphi(.95)": "innovation bias at high $\\rho$",
    "incr_inn_Rphi(.95)-Rphi(.3)": "innovation bias increases",
}


def nc(what):
    return f"\\notcomputed{{{what}}}"


def fmt(x, d=2):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return f"{x:.{d}f}"


def fint(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(x) else f"{int(round(x))}"


def pick_dir(base, given, need):
    """本番の run_<hash> を 1 つ選ぶ。need のファイルを持つものが 0 なら None、2 以上なら止める"""
    if given:
        if not os.path.exists(os.path.join(ROOT, given, need)):
            sys.exit(f"{given} に {need} が無い")
        return os.path.join(ROOT, given)
    cands = [d for d in glob.glob(os.path.join(ROOT, base, "run_*")) if os.path.exists(os.path.join(d, need))]
    if len(cands) > 1:
        sys.exit(f"{base} に集計済みの run が {len(cands)} 個ある。--*-dir で明示する：{cands}")
    return cands[0] if cands else None


def e1_macros(d, M):
    import pandas as pd
    if d is None:
        return
    ct = pd.read_csv(os.path.join(d, "crossing_table.csv"))
    wt = pd.read_csv(os.path.join(d, "width_summary.csv"))
    w = wt[(wt.group == "main_all112") & (wt.col == "W")]
    if len(w):
        w = w.iloc[0]
        M["EoneNpairs"] = fint(w.N)
        M["EoneNeval"] = fint(w.n_eval)
        M["EoneNuneval"] = fint(w.N - w.n_eval)
        M["EoneWmed"] = fmt(w["median"])
        M["EoneWqlo"] = fmt(w.q25)
        M["EoneWqhi"] = fmt(w.q75)
        M["EoneWmin"] = fmt(w["min"])
        M["EoneWmax"] = fmt(w["max"])
        M["EoneNWsmall"] = fint(w.n_W_lt_2mcse)
    wz = wt[(wt.group == "main_zero_free80") & (wt.col == "W")]
    if len(wz):
        M["EoneWmedZF"] = fmt(wz.iloc[0]["median"])
        M["EoneNevalZF"] = fint(wz.iloc[0].n_eval)
    w6 = wt[(wt.group == "main_all112_six_specs") & (wt.col == "W6")]
    if len(w6):
        M["EoneWsixMed"] = fmt(w6.iloc[0]["median"])
    for grp, suf in (("main_all112", "All"), ("main_zero_free80", "ZF"), ("main_all112_six_specs", "Six"),
                     ("keep23_keep_pairs", "Keep")):
        sub = ct[ct.group == grp]
        for _, r in sub.iterrows():
            gn = G_NAMES.get(round(float(r.g), 2))
            if gn is None:
                continue
            M[f"EoneCross{suf}{gn}"] = fint(r.n_cross)
            M[f"EoneEval{suf}{gn}"] = fint(r.n_eval)
            M[f"EoneUneval{suf}{gn}"] = fint(r.n_unevaluable)
            M[f"EoneContact{suf}{gn}"] = fint(r.n_contact)
            lo, up = fmt(r.lower), fmt(r.upper)
            M[f"EoneBounds{suf}{gn}"] = f"[{lo}, {up}]" if lo and up else None
            # 表 2 の 1 マス：越えた組の数 / 評価できた組の数（全対象での下限・上限）
            if fint(r.n_cross) is not None:
                # 下限と上限が同じ（判定不能の組が無い）ときは括弧を省く（2026-12-08、外部の点検の指摘）
                M[f"EoneCell{suf}{gn}"] = f"{fint(r.n_cross)}/{fint(r.n_eval)}" + ("" if lo == up else f" [{lo}, {up}]")
    # 本文の代表値（登録 E1 4 節：g = .4 を先頭に置く）
    M["EoneNcross"] = M.get("EoneCrossAllGfour")
    M["EoneNcrossZF"] = M.get("EoneCrossZFGfour")
    p = os.path.join(d, "diff_80_vs_112.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        r = df[df.quantity == "median_W_diff_80_minus_112"]
        if len(r):
            M["EoneMedWdiff"] = fmt(r.iloc[0].value)
    p = os.path.join(d, "convergence_by_spec.csv")
    if os.path.exists(p):
        cv = pd.read_csv(p)
        cv = cv[~cv.spec.str.startswith("keep")]   # 本文で使う 5 項＋補正なし（選択の 23 組の副の実行 keep_* は除く）
        if len(cv):
            M["EoneNfits"] = fint(cv.n.sum())
            M["EoneNconv"] = fint(cv.conv.sum())


def ca_macros(d, M):
    import pandas as pd
    if d is None:
        return
    p = os.path.join(d, "ca_vs_grid_pairs.csv")
    if os.path.exists(p):
        x = pd.read_csv(p)
        for k, nm in (("inside", "Inside"), ("below", "Below"), ("above", "Above"), ("unevaluable", "Uneval")):
            M[f"EoneCA{nm}"] = fint((x.pos == k).sum())
    p = os.path.join(d, "ca_six_spec_crossing.csv")
    if os.path.exists(p):
        t = pd.read_csv(p)
        for _, r in t[t.group == "all112"].iterrows():
            gn = G_NAMES.get(round(float(r.g), 2))
            if gn:
                M[f"EoneCACross{gn}"] = fint(r.n_cross)
                M[f"EoneCAEval{gn}"] = fint(r.n_eval)


def posthoc_macros(e1, ca, M):
    """結果を見たあとの分析（事前登録の外）。g = 0.4（h = 2.5）で、5 つの項の範囲に
    補正なし（NONE）・持ち越し後の補正項（C_A）を足したときに跨ぐ組の数、
    範囲の端が閾値から MCSE（5 つの項の最大）以内の跨ぐ組の数。set == main の 112 組だけを使う。"""
    import pandas as pd
    if e1 is None or ca is None:
        return
    p = pd.read_csv(os.path.join(e1, "pair_table.csv"))
    p = p[p.set == "main"]
    c = pd.read_csv(os.path.join(ca, "ca_vs_grid_pairs.csv"))
    e = p.merge(c[["sid", "media", "m_CA"]], on=["sid", "media"])
    e = e[e.evaluable.astype(bool)]
    h = 2.5

    def cr(cols):
        return (e[cols].min(axis=1) <= h) & (e[cols].max(axis=1) >= h)
    c5, c6, cC = cr(["L", "H"]), cr(["L", "H", "m_NONE"]), cr(["L", "H", "m_CA"])
    ca_ = cr(["L", "H", "m_NONE", "m_CA"])
    nN, nC = c6 & ~c5, cC & ~c5
    M["EonePHCrossAny"] = fint(ca_.sum())
    M["EonePHNoneOnly"] = fint((nN & ~nC).sum())
    M["EonePHCAOnly"] = fint((nC & ~nN).sum())
    M["EonePHCAOnlyZF"] = fint((nC & ~nN & e.zero_free.astype(bool)).sum())
    M["EonePHBothNew"] = fint((nN & nC).sum())
    x = e[c5]
    dist = pd.concat([x.H - h, h - x.L], axis=1).min(axis=1)
    mc = x[[f"mcse_q{k}" for k in range(5)]].max(axis=1)
    M["EonePHNear"] = fint((dist < mc).sum())
    M["EonePHNearMin"] = fmt(dist.min(), 3)
    m5 = e[[f"m_q{k}" for k in range(5)]].to_numpy()
    dd = m5[:, 1:] - m5[:, :-1]
    M["EonePHMono"] = fint(((dd > 0).all(axis=1) | (dd < 0).all(axis=1)).sum())   # b について単調な組（事後、MCMC の誤差を含む）


def e2_macros(d, M):
    import pandas as pd
    if d is None:
        return
    J = pd.read_csv(os.path.join(d, "judgement.csv"))
    for _, r in J.iterrows():
        k = E2_ROWS[int(r.row)]
        M[f"EtwoVerdict{k}"] = VERDICT.get(str(r.verdict), None)
        M[f"EtwoN{k}"] = fint(r.get("n_common"))
        M[f"EtwoEst{k}"] = fmt(r.get("estimate"))
        lo, hi = fmt(r.get("lo")), fmt(r.get("hi"))
        M[f"EtwoCI{k}"] = f"[{lo}, {hi}]" if lo and hi else None
        pc = r.get("posctrl")
        if isinstance(pc, str) and pc.startswith("{"):
            v = ast.literal_eval(re.sub(r"np\.float64\(([^()]*)\)", r"\1", pc))
            los = [fmt(t[0], 3) for t in v.values()]
            M[f"EtwoPosLo{k}"] = ", ".join(x for x in los if x) or None
        # 表 1 の 1 マス：判定（推定値 [区間]）
        if M.get(f"EtwoVerdict{k}"):
            est = M.get(f"EtwoEst{k}")
            ci = M.get(f"EtwoCI{k}")
            M[f"EtwoCell{k}"] = M[f"EtwoVerdict{k}"] + (f"; {est} {ci}" if est and ci else "")
    p = os.path.join(d, "judgement_overall.json")
    if os.path.exists(p):
        o = json.load(open(p))
        ov = o["overall"]["overall"]
        if ov.startswith("登録した有限標本の6予測が支持"):
            M["EtwoOverall"] = "all six preregistered predictions were supported"
        elif ov.startswith("該当予測の本番への外挿は支持されない"):
            names = ov.split("：", 1)[1].split(",") if "：" in ov else []
            M["EtwoOverall"] = "the extrapolation to the production estimator was not supported for: " + "; ".join(ROW_EN.get(n, n) for n in names)
        elif ov.startswith("部分的支持"):
            M["EtwoOverall"] = "the predictions were partially supported or undecided"
        vs = list(J.verdict)
        ns, nn = sum(v == "支持" for v in vs), sum(v == "不一致" for v in vs)
        words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
        if ns == 6:
            M["EtwoOverallShort"] = "all six predictions held"
        elif nn > 0:
            M["EtwoOverallShort"] = f"{words[nn]} of six predictions failed"
        else:
            M["EtwoOverallShort"] = f"{words[ns]} of six predictions held, none failed"
        M["EtwoSignReversal"] = "confirmed" if o["overall"].get("sign_reversal_confirmed") else "not confirmed"
        M["EtwoNfits"] = fint(o.get("n_fits"))
        M["EtwoNconv"] = fint(o.get("n_conv"))
        tz = o.get("truez") or {}
        M["EtwoTrueZR"] = fmt(tz.get("R_truez"))
    # 副の表（事後の追加。登録の判定には使わない）：β の事後の中央値の真値 β = 0.5 からの誤差の平均と反復間の SD。
    # main_by_rho.csv は ρ ごとに 3 つの腕が全部収束した反復で計算（e2_rho_sweep_run.tables）。基準 U0_NONE は secondary_by_cell.csv の全収束例
    p = os.path.join(d, "main_by_rho.csv")
    if os.path.exists(p):
        mb = pd.read_csv(p)
        for _, r in mb.iterrows():
            nm, mn = RHO_NAMES.get(round(float(r.rho), 2)), E2_METHODS.get(str(r.method))
            if not (nm and mn):
                continue
            M[f"EtwoErr{mn}{nm}"] = fmt(r.get("beta_err_mean"), 3)
            M[f"EtwoSD{mn}{nm}"] = fmt(r.get("beta_err_sd"), 3)
            if mn == "None":
                M[f"EtwoNcom{nm}"] = fint(r.get("n_common"))
        # 記述（区間なし）：全 ρ の点推定の比 R_b(ρ) = mean(d_b)/mean(d_NONE)。登録 5 節「全点の曲線を表示」に対応、判定には使わない
        for rho, g in mb.groupby(mb.rho.round(2)):
            nm = RHO_NAMES.get(rho)
            dn = g[g.method == "NONE"].d_mean
            for meth in ("C0", "Cphi"):
                db = g[g.method == meth].d_mean
                if nm and len(dn) and len(db) and float(dn.iloc[0]) > 0:
                    M[f"EtwoRpt{E2_METHODS[meth]}{nm}"] = fmt(float(db.iloc[0]) / float(dn.iloc[0]))
    p = os.path.join(d, "secondary_by_cell.csv")
    if os.path.exists(p):
        sc = pd.read_csv(p)
        u = sc[sc.cell == "U0_NONE"]
        if len(u):
            M["EtwoErrRef"] = fmt(u.iloc[0].get("beta_bias"), 3)
            M["EtwoSDRef"] = fmt(u.iloc[0].get("beta_sd"), 3)
            M["EtwoNRef"] = fint(u.iloc[0].get("n_conv"))
    p = os.path.join(d, "ca_secondary_by_rho.csv")
    if os.path.exists(p):
        ca = pd.read_csv(p)
        for _, r in ca.iterrows():
            nm = RHO_NAMES.get(round(float(r.rho), 2))
            if not nm:
                continue
            R = fmt(r.get("R"))
            lo, hi = fmt(r.get("R_lo95")), fmt(r.get("R_hi95"))
            M[f"EtwoCAR{nm}"] = (f"{R} [{lo}, {hi}]" if lo and hi else R) if R else None



def e2_posthoc_macros(d, M):
    """事後の診断（登録外、2026-12-08 の外部の点検の指摘で追加、追加の MCMC なし）：fits/*.json の事後の中央値から、
    ρ = .8 の真の Z の腕と C0 の補正項の係数 γ（真値 .15）、α（真値 .3）の中央値、交絡なし U0 の α の中央値"""
    import pandas as pd
    fs = [f for f in glob.glob(os.path.join(d, "fits", "r*.json")) if not f.endswith(".meta.json")]
    if not fs:
        return
    rows = []
    for f in fs:
        j = json.load(open(f)); m = (j.get("media") or [{}])[0]
        if j.get("conv"):
            rows.append(dict(rho=j.get("rho"), method=j["method"], a=m.get("alpha_med"), g=(j.get("gcop") or [float("nan")])[0]))
    df = pd.DataFrame(rows)
    sel = lambda meth: df[(df.method == meth) & (df.rho.astype(float).round(2) == 0.8)]
    tz, c0, u0 = sel("TRUEZ_C0"), sel("C0"), df[df.method == "U0_NONE"]
    M["EtwoPHgTrueZ"] = fmt(tz.g.median()) if len(tz) else None
    M["EtwoPHgCzero"] = fmt(c0.g.median()) if len(c0) else None
    M["EtwoPHaTrueZ"] = fmt(tz.a.median()) if len(tz) else None
    M["EtwoPHaRef"] = fmt(u0.a.median()) if len(u0) else None


ALL_KEYS = (
    ["EoneNpairs", "EoneNeval", "EoneNuneval", "EoneWmed", "EoneWqlo", "EoneWqhi", "EoneWmin", "EoneWmax", "EoneNWsmall",
     "EoneWmedZF", "EoneNevalZF", "EoneWsixMed", "EoneNcross", "EoneNcrossZF", "EoneMedWdiff", "EoneNfits", "EoneNconv"]
    + [f"Eone{k}{s}{g}" for s in ("All", "ZF", "Six", "Keep") for g in G_NAMES.values()
       for k in ("Cross", "Eval", "Uneval", "Contact", "Bounds", "Cell")]
    + [f"EoneCA{k}" for k in ("Inside", "Below", "Above", "Uneval")]
    + [f"EoneCA{k}{g}" for g in G_NAMES.values() for k in ("Cross", "Eval")]
    + [f"EonePH{k}" for k in ("CrossAny", "NoneOnly", "CAOnly", "CAOnlyZF", "BothNew", "Near", "NearMin", "Mono")]
    + [f"Etwo{k}{r}" for r in E2_ROWS for k in ("Verdict", "N", "Est", "CI", "PosLo", "Cell")]
    + ["EtwoOverall", "EtwoOverallShort", "EtwoSignReversal", "EtwoNfits", "EtwoNconv", "EtwoTrueZR"]
    + [f"EtwoCAR{n}" for n in RHO_NAMES.values()]
    + [f"Etwo{k}{m}{n}" for m in E2_METHODS.values() for n in RHO_NAMES.values() for k in ("Err", "SD")]
    + [f"EtwoNcom{n}" for n in RHO_NAMES.values()]
    + [f"EtwoRpt{m}{n}" for m in ("Czero", "Cphi") for n in RHO_NAMES.values()]
    + ["EtwoPHgTrueZ", "EtwoPHgCzero", "EtwoPHaTrueZ", "EtwoPHaRef"]
    + ["EtwoErrRef", "EtwoSDRef", "EtwoNRef"]
)


def render(M, src):
    lines = [
        "% 自動生成：src/make_numbers_tex.py（手で直さない。結果が出たら同じスクリプトを回し直す）",
        f"% 出典：{src}",
        "% \\notcomputed のマクロはまだ結果が無い（投稿前に 0 件にする）。",
        "\\DeclareRobustCommand{\\notcomputed}[1]{\\textbf{[?]}}% 名前は numbers.tex のマクロ名で追える。表の幅を崩さないよう短く表示",
    ]
    for k in ALL_KEYS:
        v = M.get(k)
        lines.append(f"\\newcommand{{\\{k}}}{{{v if v is not None else nc(k)}}}")
    return "\n".join(lines) + "\n"


def fig2(d, path):
    """図 2：組ごとの [L_i, H_i] を W_i の順に並べ、損益分岐 h = 1/g の線を引く（E1 の主、112 組）"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    pt = pd.read_csv(os.path.join(d, "pair_table.csv"))
    pt = pt[(pt.set == "main") & (pt.evaluable == True)].sort_values("W").reset_index(drop=True)  # noqa: E712
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, r in pt.iterrows():
        ax.plot([r.L, r.H], [i, i], color="#1f3b73", lw=1.2, solid_capstyle="butt")
    for g, ls in ((0.4, "-"), (0.2, ":"), (1.0, "--")):
        ax.axvline(1 / g, color="#c55a11", lw=0.9, ls=ls, label=f"$h = 1/g$, $g = {g:g}$")
    if (pt.L > 0).all():   # β ≥ 0 なので mROAS ≥ 0。0 があれば対数の軸にしない
        ax.set_xscale("log")
        ax.set_xlabel("Posterior median mROAS (log scale)")
    else:
        ax.set_xlabel("Posterior median mROAS")
    ax.set_ylabel("Brand–channel pairs (sorted by $W_i$)")
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-dir")
    ap.add_argument("--e2-dir")
    ap.add_argument("--ca-dir")
    ap.add_argument("--fig2", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.test:   # smoke の出力で形だけ確かめる（paper/ には書かない）
        e1 = pick_dir(E1_BASE + "_smoke", a.e1_dir, "crossing_table.csv") if a.e1_dir else sorted(glob.glob(os.path.join(ROOT, E1_BASE + "_smoke/run_*/crossing_table.csv")))[-1].rsplit("/", 1)[0]
        e2 = sorted(glob.glob(os.path.join(ROOT, E2_BASE + "_smoke/run_*/judgement.csv")))[-1].rsplit("/", 1)[0]
        M = {}
        e1_macros(e1, M)
        e2_macros(e2, M)
        txt = render(M, "smoke（test）")
        assert txt.count("\\newcommand") == len(ALL_KEYS)
        print(f"test OK：{len(ALL_KEYS)} マクロ、値のあるもの {sum(v is not None for v in M.values())}")
        return
    e1 = pick_dir(E1_BASE, a.e1_dir, "crossing_table.csv")
    e2 = pick_dir(E2_BASE, a.e2_dir, "judgement.csv")
    ca = pick_dir(CA_BASE, a.ca_dir, "ca_pairs.csv")
    M = {}
    e1_macros(e1, M)
    ca_macros(ca, M)
    posthoc_macros(e1, ca, M)
    e2_macros(e2, M)
    if e2:
        e2_posthoc_macros(e2, M)
    src = "; ".join(f"{n}={os.path.relpath(d, ROOT) if d else 'none'}" for n, d in (("E1", e1), ("E1_CA", ca), ("E2", e2)))
    open(a.out, "w").write(render(M, src))
    n_nc = sum(M.get(k) is None for k in ALL_KEYS)
    print(f"{a.out}：{len(ALL_KEYS)} マクロ、未計算 {n_nc}（{src}）")
    if a.fig2:
        if e1 is None:
            print("図 2：E1 の集計が無いので描かない")
        else:
            fig2(e1, FIG2)
            print(f"図 2：{FIG2}")


if __name__ == "__main__":
    main()
