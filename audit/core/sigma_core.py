"""
SIGMA 5-state muOR desensitization model: closed-form linear solution + ABC.
Model from SI Section S1; fixed parameters from SI Table S2; priors Table S1.

KEY STRUCTURAL FACT (verified here):
  The system is LINEAR with constant coefficients ([L] constant), so
      y(t) = A^{-1}(e^{At} - I) b,     y = (fL, fLP, fLPb, fi), y(0)=0
  i.e. the forward map has a closed form. No stiff solver is required, and the
  observable depends on theta_lig ONLY through (kon, koff, tau_bias).
  Emax and Khalf do not enter the ODE system or the observable at all.
"""
import numpy as np
from scipy.integrate import solve_ivp

# Fixed cell-type parameters, SI Table S2 (HEK293)
THETA_CELL = dict(k_p=0.050, k_dp=0.005, k_beta=0.100, k_mbeta=0.020,
                  k_e=0.003, k_r=0.001, c_beta=50.0)
L_CONC = 100.0            # nM
T_END  = 72 * 3600.0      # s
NT     = 400

def sigma(t):
    return 1.0 / (1.0 + np.exp(-np.asarray(t, float)))

def logit(w):
    return np.log(w / (1.0 - w))

def build_A_b(kon, koff, kp_eff, p=THETA_CELL, Lc=L_CONC):
    a = kon * Lc
    kbc = p['k_beta'] * p['c_beta']
    A = np.array([
        [-(a + koff + kp_eff), p['k_dp'] - a,        -a,                    -a       ],
        [ kp_eff,             -(p['k_dp'] + kbc),     p['k_mbeta'],           0.0     ],
        [ 0.0,                 kbc,                 -(p['k_mbeta']+p['k_e']), 0.0     ],
        [ 0.0,                 0.0,                   p['k_e'],             -p['k_r'] ],
    ])
    b = np.array([a, 0.0, 0.0, 0.0])
    return A, b

def solve_closed_form(kon, koff, kp_eff, ts, p=THETA_CELL, Lc=L_CONC):
    """y(t) = A^{-1}(e^{At}-I) b via eigendecomposition. ts: (n,) seconds."""
    A, b = build_A_b(kon, koff, kp_eff, p, Lc)
    w, V = np.linalg.eig(A)
    Vi = np.linalg.inv(V)
    c  = Vi @ b                                  # b in eigenbasis
    ts = np.asarray(ts, float)
    # per-mode integral: (e^{w t} - 1)/w   (w != 0 for this system)
    E  = (np.exp(np.outer(ts, w)) - 1.0) / w     # (n, 4)
    Y  = (E * c) @ V.T                           # (n, 4)
    return np.real(Y)

def solve_radau(kon, koff, kp_eff, ts, p=THETA_CELL, Lc=L_CONC):
    def rhs(t, y):
        fL, fLP, fLPb, fi = y
        ff = 1.0 - fL - fLP - fLPb - fi
        return [kon*Lc*ff - koff*fL - kp_eff*fL + p['k_dp']*fLP,
                kp_eff*fL - p['k_dp']*fLP - p['k_beta']*p['c_beta']*fLP + p['k_mbeta']*fLPb,
                p['k_beta']*p['c_beta']*fLP - p['k_mbeta']*fLPb - p['k_e']*fLPb,
                p['k_e']*fLPb - p['k_r']*fi]
    sol = solve_ivp(rhs, (0, ts[-1]), [0,0,0,0], method="Radau",
                    t_eval=ts, rtol=1e-6, atol=1e-8)
    return sol.y.T

TS = np.linspace(0.0, T_END, NT)

def summary_stats(kon, koff, tau, ts=TS, p=THETA_CELL, Lc=L_CONC, closed=True):
    """Five statistics per SI Section S2. SG = 1 - fi, Tol = fi."""
    kp_eff = p['k_p'] * sigma(tau)
    Y = (solve_closed_form if closed else solve_radau)(kon, koff, kp_eff, ts, p, Lc)
    fi = Y[:, 3]
    SG = 1.0 - fi
    Tol = fi
    target = SG[0] - 0.5*(SG[0] - SG[-1])
    t_half = ts[int(np.argmin(np.abs(SG - target)))]
    S_plateau = SG[int(0.9*len(SG)):].mean()
    auc_loss = np.trapezoid(Tol, ts)
    tol_peak = Tol.max()
    sdot0 = (SG[1] - SG[0]) / (ts[1] - ts[0])
    return np.array([t_half, S_plateau, auc_loss, tol_peak, sdot0])

def tol72(kon, koff, tau, p=THETA_CELL, Lc=L_CONC):
    kp_eff = p['k_p'] * sigma(tau)
    return solve_closed_form(kon, koff, kp_eff, np.array([0.0, T_END]), p, Lc)[-1, 3]

# ---- Priors, SI Table S1 ----
def sample_prior(n, rng):
    return dict(
        kon   = np.exp(rng.normal(-6.9, 1.5, n)),
        koff  = np.exp(rng.normal(-3.0, 1.0, n)),
        Emax  = rng.uniform(0.5, 1.0, n),       # does NOT enter the model
        Khalf = np.exp(rng.normal(-0.7, 1.0, n)),  # does NOT enter the model
        tau   = rng.uniform(-3.0, 3.0, n),
    )

EPS = 1e-12
def discrepancy(s_sim, s_obs):
    return np.sqrt((((s_sim - s_obs) / (np.abs(s_obs) + EPS))**2).sum(axis=-1))

def abc_run(s_obs, rng, n_prior=1500, q=0.05):
    """ABC-rejection exactly as specified: n_prior draws, top q accepted."""
    th = sample_prior(n_prior, rng)
    S = np.empty((n_prior, 5))
    for i in range(n_prior):
        S[i] = summary_stats(th['kon'][i], th['koff'][i], th['tau'][i])
    d = discrepancy(S, s_obs)
    k = max(1, int(round(q * n_prior)))
    idx = np.argsort(d)[:k]
    return {key: val[idx] for key, val in th.items()} | {'d': d[idx], 'n_acc': k}
