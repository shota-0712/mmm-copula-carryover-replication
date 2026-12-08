"""論文の付録 A（paper/sections/A1_proofs.tex）の閉じた式の検算（2026-12-07）。

新しい結果は足さない。付録に書いた式・恒等式を、記号計算（sympy）と打ち切った級数・小さな行列で確かめる。
記号は論文に合わせる（持ち越し率は alpha。出典の文書の delta は alpha に読み替えた）。

確かめる項目（すべて assert。失敗すれば終了コード 1）：
  S1 共分散の閉じた式（<a,k_rho>, <a,c_b>, ||c_b||^2, <c_b,k_rho>, V_A）を打ち切った級数と照合（6 点）。
  S2 B(b) の分子 = F * Q(b)、Q の係数 (a2, a1, a0)、B(0) の閉じた式、B(phi)/B_none の式、Q(phi) の式。
  S3 命題 A.1（b の族）の部品：b_S、Q(b_S)、corr^2 の微分の因数分解、a2 の下界の恒等式、a1(phi), a1(1)、
     dQ/drho の因数分解、特別な場合の根。
  S4 補題 A.2（GLS）の部品：内部の重み w_h、和 0、sum_h w_h phi^|h|、反例 B の比 -(1-theta)/2、
     三重対角の逆行列の式、切片を除いた重み = 1 階差の重み、Delta Sigma_mu Delta' = I、端点の差の l1 和が有界。
  S5 非退化（tau = 1, alpha > 0）：革新の係数の比較で alpha^2 = 0 が要ること。
  S7 命題 A.2（一般の非負の持ち越しの重み）：幾何の重みで B(0) に戻ること、打ち切った級数との照合。
  S8 外部の草稿の多項式 P(b, rho) の恒等式（Q と同じであること）。
  S6 実データの中央値（phi = 0.83, alpha = 0.18）での数値の例（付録の Remark の値）。

使い方：OMP_NUM_THREADS=1 .venv/bin/python src/check_appendix_algebra.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import sympy as sp

a, f, r, b, t, k, th = sp.symbols("alpha phi rho b tau kappa theta", real=True)

# ---- 閉じた式（付録の記号） ----
lam = f + a * (1 - f**2)
ak = t * (1 - a) * (1 - f**2) / ((1 - a * r) * (1 - f * r))
ac = t * (1 - a) * (1 - b * lam) / (1 - a * f)
cc = 1 + b**2 - 2 * b * f
ck = (1 - f**2) * (1 - b * r) / (1 - f * r)


def zero(expr):
    return sp.simplify(sp.together(sp.expand(expr))) == 0


ok = []


def check(name, cond):
    ok.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


# ---- S1：打ち切った級数との照合 ----
def series_cov(al, ph, rh, bb, v, L=600):
    """x_t = sum_k c_k He_k(Z_t), v_k = k! c_k^2（v[0] は 1 次）。打ち切った和で共分散を作る。"""
    tau_ = np.sqrt(v[0])
    l = np.arange(L)
    wA = (1 - al) * al**l
    # Cov(x_{t-l}, Z_{t-j}) = tau phi^{|l-j|}
    covAZ0 = np.sum(wA * tau_ * ph**l)
    covAZ1 = np.sum(wA * tau_ * ph ** np.abs(l - 1))
    # Cov(x_{t-l}, eps_{t-j}) = tau phi^{j-l}(1-phi^2) (j >= l), 0 (j < l)
    j = np.arange(L)
    M = np.where(j[None, :] >= l[:, None], tau_ * ph ** np.clip(j[None, :] - l[:, None], 0, None) * (1 - ph**2), 0.0)
    covAD = np.sum(wA[:, None] * M * (rh ** j)[None, :])
    # V_A = sum_{l,m} wA_l wA_m sum_k v_k phi^{k|l-m|}
    Ls = 300
    ll = np.arange(Ls)
    D = np.abs(ll[:, None] - ll[None, :])
    w2 = ((1 - al) * al**ll)
    VA = 0.0
    for kk, vk in enumerate(v, start=1):
        VA += vk * np.sum(w2[:, None] * w2[None, :] * ph ** (kk * D))
    # C(b) = Z_t - b Z_{t-1}
    covAC = covAZ0 - bb * covAZ1
    varC = 1 + bb**2 - 2 * bb * ph
    # Cov(Z_{t-i}, D_t) = sum_{j>=i} rho^j phi^{j-i}(1-phi^2)
    covZ0D = np.sum(rh**j * ph**j * (1 - ph**2))
    covZ1D = np.sum(np.where(j >= 1, rh**j * ph ** np.clip(j - 1, 0, None) * (1 - ph**2), 0.0))
    covCD = covZ0D - bb * covZ1D
    return covAD, covAC, varC, covCD, VA


rng = np.random.default_rng(20261207)
for i in range(6):
    al, ph, rh, bb = rng.uniform(0.05, 0.6), rng.uniform(-0.6, 0.9), rng.uniform(-0.7, 0.9), rng.uniform(-1, 1.5)
    raw = rng.uniform(0.1, 1, 4)
    v = list(raw / raw.sum())
    got = series_cov(al, ph, rh, bb, v)
    sub = {a: al, f: ph, r: rh, b: bb, t: np.sqrt(v[0])}
    VA_cf = (1 - al) / (1 + al) * sum(vk * (1 + al * ph**kk) / (1 - al * ph**kk) for kk, vk in enumerate(v, start=1))
    want = [float(ak.subs(sub)), float(ac.subs(sub)), float(cc.subs(sub)), float(ck.subs(sub)), VA_cf]
    err = max(abs(g - w) for g, w in zip(got, want))
    check(f"S1 共分散の閉じた式 点{i + 1}（最大の差 {err:.1e}）", err < 1e-9)

# ---- S2：B(b) の分子と B(0)・B(phi) ----
F = t * (1 - a) * (1 - f**2) / ((1 - f * r) * (1 - a * r) * (1 - a * f))
a2 = (1 - a * f) - r * lam * (1 - a * r)
a1 = -2 * f * (1 - a * f) + (lam + r) * (1 - a * r)
a0 = a * (r - f)
Q = a2 * b**2 + a1 * b + a0
N = ak * cc - ac * ck
check("S2 分子 N(b) = F Q(b)", zero(N - F * Q))
VA = sp.symbols("V_A", positive=True)
Q0 = VA - (t * (1 - a) / (1 - a * f)) ** 2
B0_cf = t * (1 - a) * (1 - f**2) * a * (r - f) / ((1 - f * r) * (1 - a * r) * (1 - a * f) * Q0)
B0_gen = (N / (VA * cc - ac**2)).subs(b, 0)
check("S2 B(0)/kappa_c の閉じた式（式 B0）", zero(B0_gen - B0_cf))
check("S2 1 - phi*lambda = (1-phi^2)(1-alpha phi)", zero(1 - f * lam - (1 - f**2) * (1 - a * f)))
check("S2 <a,c_phi> = tau(1-alpha)(1-phi^2)", zero(ac.subs(b, f) - t * (1 - a) * (1 - f**2)))
S2 = 1 - t**2 * (1 - a) ** 2 * (1 - f**2) / VA
Bphi_over_Bnone = (N / (VA * cc - ac**2)).subs(b, f) / (ak / VA)
check("S2 B(phi)/B_none = rho(alpha+phi-alpha phi rho)/S_2", zero(Bphi_over_Bnone - r * (a + f - a * f * r) / S2))
check("S2 Var(C(phi)) S_2 の分母：V_A||c_phi||^2 - <a,c_phi>^2 = (1-phi^2) V_A S_2",
      zero((VA * cc - ac**2).subs(b, f) - (1 - f**2) * VA * S2))
check("S2 Q(phi) = (1-phi^2)(1-alpha phi) rho (alpha+phi-alpha phi rho)",
      zero(Q.subs(b, f) - (1 - f**2) * (1 - a * f) * r * (a + f - a * f * r)))
check("S2 Q(0) = alpha(rho - phi)", zero(Q.subs(b, 0) - a * (r - f)))

# ---- S3：命題 A.1 の部品 ----
corr2 = ac**2 / (VA * cc)
bS = 1 / lam
check("S3 <a,c_b> = 0 at b_S = 1/lambda", zero(ac.subs(b, bS)))
check("S3 Q(b_S) = (1-alpha phi)||c(b_S)||^2", zero(Q.subs(b, bS) - (1 - a * f) * cc.subs(b, bS)))
h = (1 - b * lam) ** 2 / cc
check("S3 d/db (1-b lam)^2/||c_b||^2 = 2(1-b lam)[(phi-lam)+(phi lam-1)b]/||c_b||^4",
      zero(sp.diff(h, b) - 2 * (1 - b * lam) * ((f - lam) + (f * lam - 1) * b) / cc**2))
check("S3 phi - lambda = -alpha(1-phi^2)", zero(f - lam + a * (1 - f**2)))
check("S3 (1-alpha phi) - rho(1-alpha rho) = (1-rho) - alpha(phi-rho^2)",
      zero((1 - a * f) - r * (1 - a * r) - ((1 - r) - a * (f - r**2))))
check("S3 (1-rho)(1+phi) - (phi-rho^2) = (1-rho)^2 + rho(1-phi)",
      zero((1 - r) * (1 + f) - (f - r**2) - ((1 - r) ** 2 + r * (1 - f))))
check("S3 a1(rho=phi) = alpha(1-phi^2)(1-alpha phi)", zero(a1.subs(r, f) - a * (1 - f**2) * (1 - a * f)))
check("S3 a1(rho=1) = (1-phi)[1-alpha phi-alpha^2(1+phi)]",
      zero(a1.subs(r, 1) - (1 - f) * (1 - a * f - a**2 * (1 + f))))
check("S3 d^2 a1/drho^2 = -2 alpha", zero(sp.diff(a1, r, 2) + 2 * a))
check("S3 dQ/drho = (1-b lam)[alpha(1-b rho) + b(1-alpha rho)]",
      zero(sp.diff(Q, r) - (1 - b * lam) * (a * (1 - b * r) + b * (1 - a * r))))
check("S3 b_S - phi = (1-phi^2)(1-alpha phi)/lambda", zero(bS - f - (1 - f**2) * (1 - a * f) / lam))
check("S3 rho=0 の根 {phi, -alpha/(1-alpha phi)}",
      zero(Q.subs(r, 0).subs(b, f)) and zero(Q.subs(r, 0).subs(b, -a / (1 - a * f))))
check("S3 rho=phi の根 {0, -alpha/(1-alpha phi)}",
      zero(Q.subs(r, f).subs(b, 0)) and zero(Q.subs(r, f).subs(b, -a / (1 - a * f))))
check("S3 alpha=0 の根 {0, (phi-rho)/(1-phi rho)}",
      zero(Q.subs(a, 0).subs(b, 0)) and zero(Q.subs(a, 0).subs(b, (f - r) / (1 - f * r))))
# 格子：0<phi<1, 0<alpha<1/(1+phi) で a2 > 0（rho in (-1,1)）、rho in (phi,1) で a1 > 0
fa2 = sp.lambdify((a, f, r), a2)
fa1 = sp.lambdify((a, f, r), a1)
g_ok2, g_ok1 = True, True
for ph in np.linspace(0.01, 0.99, 50):
    for al in np.linspace(0.005, 0.995, 50) / (1 + ph):
        rr = np.linspace(-0.99, 0.999, 120)
        g_ok2 &= bool(np.all(fa2(al, ph, rr) > 0))
        rr2 = np.linspace(ph + 1e-6, 0.999, 60)
        g_ok1 &= bool(np.all(fa1(al, ph, rr2) > 0))
check("S3 格子で a2 > 0（rho in (-1,1)）", g_ok2)
check("S3 格子で a1 > 0（rho in (phi,1)）", g_ok1)

# ---- S4：補題 A.2（GLS）の部品 ----
g = lambda hh: th ** sp.Abs(hh) / (1 / th - th)
w0 = sp.simplify(2 * g(0) - 2 * g(1))
check("S4 w_0 = 2 theta/(1+theta)", zero(w0 - 2 * th / (1 + th)))
hs = sp.symbols("h", integer=True, positive=True)
wh = sp.simplify((2 * th**hs - th ** (hs + 1) - th ** (hs - 1)) / (1 / th - th))
check("S4 w_h = -theta^h(1-theta)/(1+theta)（h>=1）", zero(wh + th**hs * (1 - th) / (1 + th)))
geo = lambda x: x / (1 - x)  # sum_{h>=1} x^h（|x|<1）
check("S4 sum_h w_h = 0", zero(w0 - 2 * (1 - th) / (1 + th) * geo(th)))
sw = w0 - 2 * (1 - th) / (1 + th) * geo(th * f)
check("S4 sum_h w_h phi^|h| = w0 (1-phi)/(1-theta phi)", zero(sw - w0 * (1 - f) / (1 - th * f)))
check("S4 反例 B：w_1/w_0 = -(1-theta)/2", zero((-th * (1 - th) / (1 + th)) / w0 + (1 - th) / 2))
kk = sp.symbols("kappa", positive=True)
thk = (2 + kk - sp.sqrt(kk**2 + 4 * kk)) / 2
check("S4 theta + 1/theta = 2 + kappa", zero(thk + 1 / thk - 2 - kk))
check("S4 w_0 = 1 - sqrt(kappa/(kappa+4))", abs(float((2 * thk / (1 + thk) - 1 + sp.sqrt(kk / (kk + 4))).subs(kk, 0.105))) < 1e-14
      and abs(float((2 * thk / (1 + thk) - 1 + sp.sqrt(kk / (kk + 4))).subs(kk, 3.7))) < 1e-14)


def W_diff(T, kap):
    Dl = np.diff(np.eye(T), axis=0)  # (T-1) x T, (Dv)_t = v_{t+1} - v_t
    M = kap * np.eye(T - 1) + Dl @ Dl.T
    return Dl.T @ np.linalg.solve(M, Dl), Dl, M


def tri_inv_formula(n, kap):
    thv = (2 + kap - np.sqrt(kap**2 + 4 * kap)) / 2
    i = np.arange(1, n + 1)
    I, J = np.meshgrid(i, i, indexing="ij")
    num = thv ** np.abs(I - J) - thv ** (I + J) - thv ** (2 * (n + 1) - I - J) + thv ** (2 * (n + 1) - np.abs(I - J))
    return num / ((1 / thv - thv) * (1 - thv ** (2 * (n + 1))))


ok_tri = True
for n in (2, 5, 30):
    for kap in (0.105, 1.0):
        Wd, Dl, M = W_diff(n + 1, kap)
        ok_tri &= np.allclose(np.linalg.inv(M), tri_inv_formula(n, kap), atol=1e-12)
check("S4 三重対角の逆行列の式", ok_tri)

ok_id = True
for T in (3, 10, 60):
    for kap in (0.105, 1.0):
        for s0 in (0.0, 4.0):
            idx = np.arange(1, T + 1)
            Smu = np.minimum.outer(idx, idx).astype(float)
            Om = np.eye(T) + kap * Smu + s0 * np.ones((T, T))
            Oi = np.linalg.inv(Om)
            one = np.ones(T)
            P = Oi - np.outer(Oi @ one, one @ Oi) / (one @ Oi @ one)
            Wd, Dl, M = W_diff(T, kap)
            ok_id &= np.allclose(P, Wd, atol=1e-10)
            ok_id &= np.allclose(Dl @ Smu @ Dl.T, np.eye(T - 1), atol=1e-12)
check("S4 切片を除いた Omega^{-1} = Delta'(kappa I + Delta Delta')^{-1} Delta、Delta Sigma_mu Delta' = I", ok_id)

l1 = []
for T in (50, 100, 200, 400, 800):
    kap = 0.105
    thv = (2 + kap - np.sqrt(kap**2 + 4 * kap)) / 2
    Wd, _, _ = W_diff(T, kap)
    hh = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    Wt = np.where(hh == 0, 2 * thv / (1 + thv), -thv**hh * (1 - thv) / (1 + thv))
    l1.append(np.abs(Wd - Wt).sum())
print("    端点の差の l1 和（T = 50..800）:", np.round(l1, 4))
check("S4 sum|W_diff - W_Toep| が T に依らず有界（T=400 と 800 の差 < 1e-8）", abs(l1[-1] - l1[-2]) < 1e-8)
ok_op = True
for kap in (0.105, 1.0):
    for kp in (0.05, 0.5):
        Wd, Dl, M = W_diff(300, kp)
        Om_d = kap * np.eye(299) + Dl @ Dl.T  # Delta Omega Delta' / sigma^2
        G = Dl.T @ np.linalg.solve(kp * np.eye(299) + Dl @ Dl.T, Om_d) @ np.linalg.solve(kp * np.eye(299) + Dl @ Dl.T, Dl)
        ok_op &= np.linalg.norm(G, 2) <= (kap + 4) / (4 * kp) + 1e-9
        ok_op &= np.linalg.norm(Wd, 2) <= 1 + 1e-12
check("S4 作用素ノルムの上界：||W_d|| <= 1、||W_d(k') Omega W_d(k')|| <= (kappa+4)/(4 k')", ok_op)

# ---- S5：非退化（tau = 1, alpha > 0） ----
c_ = sp.symbols("c")
psi = [(1 - a) * sum(a**l * f ** (jj - l) for l in range(jj + 1)) for jj in range(3)]
cof = [1, f - b, f * (f - b)]
sol = sp.solve([sp.Eq(psi[0], c_ * cof[0]), sp.Eq(psi[1], c_ * cof[1])], [c_, b], dict=True)[0]
resid = sp.simplify(psi[2] - sol[c_] * cof[2].subs(b, sol[b]))
check("S5 革新の係数 psi_2 の食い違い = (1-alpha) alpha^2", zero(resid - (1 - a) * a**2))


# ---- S7：命題 A.2（一般の非負の持ち越しの重み、b = 0） ----
z = sp.symbols("z")
Wgeo = (1 - a) / (1 - a * z)
check("S7 幾何の重み：W(rho) - W(phi) = (1-alpha) alpha (rho-phi)/((1-alpha rho)(1-alpha phi))",
      zero(Wgeo.subs(z, r) - Wgeo.subs(z, f) - (1 - a) * a * (r - f) / ((1 - a * r) * (1 - a * f))))
Bgen_geo = t * (1 - f**2) * (Wgeo.subs(z, r) - Wgeo.subs(z, f)) / ((1 - f * r) * (VA - t**2 * Wgeo.subs(z, f) ** 2))
check("S7 幾何の重みで B^w(0) = B(0)（式 B0）、Var(tilde A) = Q_0", zero(Bgen_geo - B0_cf))
check("S7 W(z) = z^2 では rho = -phi も零点", zero((r**2 - f**2).subs(r, -f)))


def gen_cov(wts, ph, rh, v, L=800):
    """打ち切った級数で Cov(tilde A_t, D_t) を作り、閉じた式 tau(1-phi^2)(W(rho)-W(phi))/(1-phi rho) と比べる。"""
    tau_ = np.sqrt(v[0])
    j = np.arange(L)
    tot = 0.0
    for kk, wk in enumerate(wts):
        # Cov(x_{t-k}, D_t) = sum_{j>=k} rho^j tau phi^{j-k}(1-phi^2)
        cxd = np.sum(np.where(j >= kk, rh**j * tau_ * ph ** np.clip(j - kk, 0, None) * (1 - ph**2), 0.0))
        czd = np.sum(rh**j * ph**j * (1 - ph**2))  # Cov(Z_t, D_t)
        tot += wk * (cxd - tau_ * ph**kk * czd)
    Wf = lambda zz: sum(wk * zz**kk for kk, wk in enumerate(wts))
    return tot, tau_ * (1 - ph**2) * (Wf(rh) - Wf(ph)) / (1 - ph * rh)


ok7 = True
for wts in ([0.4, 0.6], [0.1, 0.5, 0.4], [0, 0, 1]):
    for rh in (0.3, 0.83, 0.95, -0.83):
        got7, want7 = gen_cov(wts, 0.83, rh, [0.87, 0.1, 0.03])
        ok7 &= abs(got7 - want7) < 1e-10
check("S7 Cov(tilde A, D) の閉じた式を打ち切った級数と照合（重み 3 通り × rho 4 通り）", ok7)
got7, _ = gen_cov([0, 0, 1], 0.83, -0.83, [0.87, 0.1, 0.03])
check("S7 重み [0,0,1]・rho = -phi で共分散 0", abs(got7) < 1e-12)

# ---- S8：外部の草稿との照合（命題 A.1 の別の書き方） ----
dd = 1 - a * f
vv = 1 - 2 * b * f + b**2
P = dd * vv - (1 - b * lam) * (1 - a * r) * (1 - b * r)
check("S8 P(b,rho) = Q(b)", zero(P - Q))
check("S8 P(0,rho) = alpha(rho-phi)", zero(P.subs(b, 0) - a * (r - f)))
check("S8 P(b,0) = (b-phi)(d b + alpha)", zero(P.subs(r, 0) - (b - f) * (dd * b + a)))
check("S8 P(b,phi) = d(1-phi^2) b (alpha + d b)", zero(P.subs(r, f) - dd * (1 - f**2) * b * (a + dd * b)))
check("S8 dP/drho = (1-b lambda)(alpha + b - 2 alpha b rho)", zero(sp.diff(P, r) - (1 - b * lam) * (a + b - 2 * a * b * r)))

# ---- S6：中央値での数値の例 ----
med = {f: 0.83, a: 0.18}
bS_med = float(bS.subs(med))
roots = lambda rv: np.roots([float(a2.subs(med).subs(r, rv)), float(a1.subs(med).subs(r, rv)), float(a0.subs(med).subs(r, rv))])
bB3 = max(roots(0.3).real)
bB5 = max(roots(0.5).real)
disc = sp.Poly(sp.expand((a1**2 - 4 * a2 * a0).subs(med)), r)
dr = sorted(complex(z).real for z in disc.nroots() if abs(complex(z).imag) < 1e-12 and 0 < complex(z).real < 1)
print(f"    b_S = {bS_med:.6f}, b_B(0.3) = {bB3:.6f}, b_B(0.5) = {bB5:.6f}, 判別式の (0,1) の根 = {[round(x, 6) for x in dr]}")
check("S6 b_S = 1.128671", abs(bS_med - 1.128671) < 1e-6)
check("S6 b_B(0.3) = 0.708743, b_B(0.5) = 0.569825", abs(bB3 - 0.708743) < 1e-6 and abs(bB5 - 0.569825) < 1e-6)
check("S6 判別式が負の範囲 (0.854400, 0.967945)", len(dr) == 2 and abs(dr[0] - 0.854400) < 1e-6 and abs(dr[1] - 0.967945) < 1e-6)
fd = sp.lambdify(r, disc.as_expr())
check("S6 判別式は (0.8544, 0.9679) の中で負、外の (0,1) で正",
      fd(0.9) < 0 and fd(0.85) > 0 and fd(0.97) > 0 and fd(0.3) > 0)

n_fail = sum(1 for _, c in ok if not c)
print(f"\n{len(ok) - n_fail}/{len(ok)} PASS")
raise SystemExit(1 if n_fail else 0)
