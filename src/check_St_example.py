# 確認：アドストックをかけた正規スコア S_t を制御すると ρ に依らず一致するか（線形の反応・α 既知）。飽和ありも参考に。
import numpy as np
from scipy.stats import norm, rankdata
from scipy.signal import lfilter
rng=np.random.default_rng(1); T=2_000_000; phi=0.8; alpha=0.5; beta=0.5; kc=0.5
eps=rng.standard_normal(T); Z=lfilter([1],[1,-phi],eps)*np.sqrt(1-phi**2)   # Var(Z)=1
x=np.exp(0.6*Z); x=(x-x.mean())/x.std()
ad=lambda v,a: lfilter([1-a],[1,-a],v)
A=ad(x,alpha); S=ad(Z,alpha)
zs=lambda v: norm.ppf(rankdata(v)/(len(v)+1))
CA=zs(A)
def ols(y,*X):
    M=np.column_stack([np.ones(T),*X]); return np.linalg.lstsq(M,y,rcond=None)[0][1]
for rho in [0.0,0.4,0.8,0.95]:
    U=lfilter([1],[1,-rho],kc*eps*np.sqrt(1-phi**2)+0.5*rng.standard_normal(T))
    y=beta*A+U+0.3*rng.standard_normal(T)
    r=[ols(y,A)-beta, ols(y,A,Z)-beta, ols(y,A,CA)-beta, ols(y,A,S)-beta]
    # 飽和あり：y = beta*h(A)+U、h は tanh、制御は同じ
    hA=np.tanh(A-A.min()); hA=(hA-hA.mean())/hA.std(); y2=beta*hA+U+0.3*rng.standard_normal(T)
    r2=[ols(y2,hA)-beta, ols(y2,hA,Z)-beta, ols(y2,hA,S)-beta]
    print(f"rho={rho}: 線形 偏り NONE {r[0]:+.4f} Z_t {r[1]:+.4f} C_A {r[2]:+.4f} S_t {r[3]:+.4f} | 飽和 NONE {r2[0]:+.4f} Z_t {r2[1]:+.4f} S_t {r2[2]:+.4f}")
