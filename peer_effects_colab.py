# %% [markdown]
"""
# Peer effects bivariate probit workflow for Google Colab

This script is a Python translation/adaptation of the Lin and Vella (2024)
exercise/self-esteem R workflow for a Colab setting. It uses the user's new
file names and variable mapping:

```python
data = pd.read_csv("Analytical_Data.csv")
SF_df = pd.read_csv("Friend_Matrix.csv")
D = data["phone_high"].values
YY = data["dep"].values
X_cols = [
    "bs_stu_age", "tea_age", "tea_experience",
    "female", "bs_stu_onechild", "bs_stu_boarding", "bs_stu_ethnicity",
    "bs_stu_asset", "tea_coll_yn", "tea_female",
]
```

Run this file cell-by-cell in Colab, or run it as a script after mounting Drive.
The implementation replaces R's `glm(..., link="probit")`, `GJRM::gjrm`,
`VGAM::pbinorm`, and simulation loops with `statsmodels`, `scipy`, and `joblib`.
"""

# %%
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


def install_colab_dependencies(
    drive_package_dir: str = "/content/drive/MyDrive/colab_python_packages",
) -> None:
    """Install Python equivalents of the R dependencies into Google Drive.

    Colab VMs are ephemeral. Installing with `--target` under Google Drive lets
    later sessions reuse the downloaded packages. This function is safe to call
    outside Colab; it simply installs packages into the provided directory if
    required imports are unavailable.
    """
    package_dir = Path(drive_package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)
    if str(package_dir) not in sys.path:
        sys.path.insert(0, str(package_dir))

    required_imports = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "statsmodels": "statsmodels",
        "joblib": "joblib",
    }
    missing = []
    for pip_name, module_name in required_imports.items():
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(pip_name)

    if missing:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade", "--target", str(package_dir), *missing]
        )


# In Colab, uncomment the following three lines before running the rest.
# from google.colab import drive
# drive.mount('/content/drive')
# install_colab_dependencies('/content/drive/MyDrive/colab_python_packages')

# %%
import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import multivariate_normal, norm


@dataclass
class PeerEffectsConfig:
    data_path: str = "Analytical_Data.csv"
    friend_matrix_path: str = "Friend_Matrix.csv"
    continuous_vars: tuple[str, ...] = ("bs_stu_age", "tea_age", "tea_experience")
    binary_and_scaled_vars: tuple[str, ...] = (
        "female",
        "bs_stu_onechild",
        "bs_stu_boarding",
        "bs_stu_ethnicity",
        "bs_stu_asset",
        "tea_coll_yn",
        "tea_female",
    )
    treatment_col: str = "phone_high"
    outcome_col: str = "dep"
    npl_tolerance: float = 1e-3
    npl_max_reps: int = 100
    cf_tolerance: float = 1e-5
    cf_max_reps: int = 100
    simulation_reps: int = 100
    target_count: int = 1000
    policy_shift: float = 0.5
    random_seed: int = 10000
    n_jobs: int = -1

    @property
    def x_cols(self) -> list[str]:
        return [*self.continuous_vars, *self.binary_and_scaled_vars]


# %%
def add_intercept(x: np.ndarray) -> np.ndarray:
    return sm.add_constant(np.asarray(x, dtype=float), has_constant="add")


def as_binary(values: Iterable[float], name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype == bool:
        return arr.astype(int)
    unique = set(pd.Series(arr).dropna().unique().tolist())
    if not unique.issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError(f"{name} must be binary 0/1. Found values such as {sorted(list(unique))[:10]}")
    return arr.astype(int)


def friend_average(sf: np.ndarray, values: np.ndarray, inv_nf: np.ndarray) -> np.ndarray:
    """Compute row-normalized friend average: SF @ values / number_of_friends."""
    return (sf @ np.asarray(values, dtype=float)) * inv_nf


def bivnorm_cdf(a: np.ndarray, b: np.ndarray, rho: float) -> np.ndarray:
    """Vectorized standard bivariate normal CDF Phi_2(a, b; rho)."""
    rho = float(np.clip(rho, -0.999, 0.999))
    pts = np.column_stack([np.asarray(a, dtype=float), np.asarray(b, dtype=float)])
    return multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]).cdf(pts)


def safe_divide(num: np.ndarray, den: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.asarray(num, dtype=float) / np.clip(np.asarray(den, dtype=float), eps, None)


# %%
def fit_probit(y: np.ndarray, x: np.ndarray):
    return sm.Probit(as_binary(y, "probit dependent variable"), add_intercept(x)).fit(disp=False)


def unpack_bivariate_params(params: np.ndarray, k_s: int, k_o: int):
    beta_s = params[:k_s]
    beta_o = params[k_s : k_s + k_o]
    rho = np.tanh(params[-1])
    return beta_s, beta_o, rho


def bivariate_probit_negloglike(params: np.ndarray, d: np.ndarray, y: np.ndarray, xs: np.ndarray, xo: np.ndarray) -> float:
    beta_s, beta_o, rho = unpack_bivariate_params(params, xs.shape[1], xo.shape[1])
    eta_s = xs @ beta_s
    eta_o = xo @ beta_o

    q_s = 2 * d - 1
    q_o = 2 * y - 1
    # P(D=d, Y=y) = Phi_2(q_s*eta_s, q_o*eta_o; q_s*q_o*rho)
    probs = np.empty_like(eta_s, dtype=float)
    for sign in (-1, 1):
        idx = (q_s * q_o) == sign
        if np.any(idx):
            probs[idx] = bivnorm_cdf(q_s[idx] * eta_s[idx], q_o[idx] * eta_o[idx], sign * rho)
    return -np.sum(np.log(np.clip(probs, 1e-12, 1.0)))


def fit_bivariate_probit(
    d: np.ndarray,
    y: np.ndarray,
    xs: np.ndarray,
    xo: np.ndarray,
    start_params: Optional[np.ndarray] = None,
):
    """Fit recursive bivariate probit by maximum likelihood.

    This is the Python replacement for `GJRM::gjrm(..., model="B", margins=c("probit", "probit"))`.
    The last unconstrained parameter is transformed to rho with tanh().
    """
    d = as_binary(d, "D")
    y = as_binary(y, "YY")
    if start_params is None:
        treat_fit = fit_probit(d, xs[:, 1:])
        out_fit = fit_probit(y, xo[:, 1:])
        start_params = np.r_[treat_fit.params, out_fit.params, 0.0]

    result = minimize(
        bivariate_probit_negloglike,
        start_params,
        args=(d, y, xs, xo),
        method="BFGS",
        options={"maxiter": 1000, "gtol": 1e-5},
    )
    beta_s, beta_o, rho = unpack_bivariate_params(result.x, xs.shape[1], xo.shape[1])
    return {"result": result, "beta_s": beta_s, "beta_o": beta_o, "rho": rho, "params": result.x}


# %%
def conditional_outcome_probability(
    d: np.ndarray,
    eta_o: np.ndarray,
    eta_s: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Compute Pr(Y=1 | D=d, X, network terms) under bivariate probit."""
    p_s = norm.cdf(eta_s)
    joint_11 = bivnorm_cdf(eta_o, eta_s, rho)
    p_y = norm.cdf(eta_o)
    p_y1_d0 = safe_divide(p_y - joint_11, 1.0 - p_s)
    p_y1_d1 = safe_divide(joint_11, p_s)
    return d * p_y1_d1 + (1 - d) * p_y1_d0


def run_npl_estimation(data: pd.DataFrame, sf_df: pd.DataFrame, cfg: PeerEffectsConfig):
    d = as_binary(data[cfg.treatment_col].to_numpy(), cfg.treatment_col)
    yy = as_binary(data[cfg.outcome_col].to_numpy(), cfg.outcome_col)
    x = data[cfg.x_cols].astype(float).to_numpy()
    sf = sf_df.astype(float).to_numpy()

    n = len(data)
    if sf.shape != (n, n):
        raise ValueError(f"Friend matrix must be n x n. Expected {(n, n)}, got {sf.shape}.")

    nf = sf.sum(axis=1)
    inv_nf = np.divide(1.0, nf, out=np.zeros_like(nf, dtype=float), where=nf != 0)

    probit_s = fit_probit(d, x)
    bnes = np.asarray(probit_s.predict(add_intercept(x)))
    bneo = bnes.copy()
    start_params = None
    bivar = None

    for rep in range(1, cfg.npl_max_reps + 1):
        v = friend_average(sf, bnes, inv_nf)
        w = friend_average(sf, bneo, inv_nf)
        xs = add_intercept(np.column_stack([x, v]))
        xo = add_intercept(np.column_stack([x, d, w]))

        bivar = fit_bivariate_probit(d, yy, xs, xo, start_params=start_params)
        start_params = bivar["params"]
        beta_s = bivar["beta_s"]
        beta_o = bivar["beta_o"]
        rho = bivar["rho"]

        eta_s = xs @ beta_s
        eta_o = xo @ beta_o
        bnes_update = norm.cdf(eta_s)
        bneo_update = conditional_outcome_probability(d, eta_o, eta_s, rho)

        err = np.linalg.norm(np.column_stack([bnes_update - bnes, bneo_update - bneo])) / np.sqrt(n)
        print(f"{rep} iteration, distance: {err:.6g}")
        bnes, bneo = bnes_update, bneo_update
        if err <= cfg.npl_tolerance:
            break
    else:
        print("The NPL algorithm did not converge. Increase max reps or relax tolerance.")

    return {
        "data": data,
        "sf": sf,
        "nf": nf,
        "inv_nf": inv_nf,
        "D": d,
        "YY": yy,
        "X": x,
        "X_cols": cfg.x_cols,
        "BNES": bnes,
        "BNEO": bneo,
        "bivariate": bivar,
        "probit_treatment": probit_s,
    }


# %%
def average_marginal_effect_no_network(d: np.ndarray, yy: np.ndarray, x: np.ndarray) -> float:
    """Baseline single-equation probit AME for D, matching the R `glm` section."""
    xo = np.column_stack([x, d])
    fit = fit_probit(yy, xo)
    xb0 = add_intercept(np.column_stack([x, np.zeros_like(d)])) @ fit.params
    xb1 = add_intercept(np.column_stack([x, np.ones_like(d)])) @ fit.params
    print(fit.summary())
    return float(np.mean(norm.cdf(xb1) - norm.cdf(xb0)))


def two_step_selection_control_function(d: np.ndarray, yy: np.ndarray, x: np.ndarray):
    """Python analogue of the inverse-Mills-ratio probit robustness check."""
    treat_fit = fit_probit(d, x)
    eta = add_intercept(x) @ treat_fit.params
    imr1 = norm.pdf(eta) / np.clip(norm.cdf(eta), 1e-12, None)
    imr0 = norm.pdf(eta) / np.clip(1.0 - norm.cdf(eta), 1e-12, None)
    gr = np.where(d == 1, imr1, -imr0)
    out_fit = fit_probit(yy, np.column_stack([x, d, gr]))
    print(out_fit.summary())
    return out_fit


# %%
def solve_treatment_fixed_point(x: np.ndarray, sf: np.ndarray, inv_nf: np.ndarray, beta_s: np.ndarray, shift: np.ndarray, initial_ps: np.ndarray, cfg: PeerEffectsConfig):
    ps = initial_ps.copy()
    for _ in range(cfg.cf_max_reps):
        v = friend_average(sf, ps, inv_nf)
        ps_next = norm.cdf(add_intercept(np.column_stack([x, v])) @ beta_s + shift)
        if np.linalg.norm(ps_next - ps) / np.sqrt(len(ps)) <= cfg.cf_tolerance:
            return ps_next, v
        ps = ps_next
    return ps, friend_average(sf, ps, inv_nf)


def solve_outcome_fixed_point(
    d_cf: np.ndarray,
    x: np.ndarray,
    sf: np.ndarray,
    inv_nf: np.ndarray,
    beta_s: np.ndarray,
    beta_o: np.ndarray,
    rho: float,
    shift: np.ndarray,
    v: np.ndarray,
    initial_po: np.ndarray,
    cfg: PeerEffectsConfig,
) -> tuple[np.ndarray, np.ndarray]:
    po = initial_po.copy()
    eta_s = add_intercept(np.column_stack([x, v])) @ beta_s + shift
    for _ in range(cfg.cf_max_reps):
        w = friend_average(sf, po, inv_nf)
        eta_o = add_intercept(np.column_stack([x, d_cf, w])) @ beta_o
        po_next = conditional_outcome_probability(d_cf, eta_o, eta_s, rho)
        if np.linalg.norm(po_next - po) / np.sqrt(len(po)) <= cfg.cf_tolerance:
            return po_next, w
        po = po_next
    return po, friend_average(sf, po, inv_nf)


def individual_marginal_effect(k: int, d_cf: np.ndarray, po_cf: np.ndarray, x: np.ndarray, sf: np.ndarray, inv_nf: np.ndarray, beta_s: np.ndarray, beta_o: np.ndarray, rho: float, shift: np.ndarray, v: np.ndarray, cfg: PeerEffectsConfig) -> float:
    eta_s_k = (add_intercept(np.column_stack([x, v])) @ beta_s + shift)[k]

    if d_cf[k] == 1:
        po1 = po_cf
        d0 = d_cf.copy()
        d0[k] = 0
        po0, _ = solve_outcome_fixed_point(d0, x, sf, inv_nf, beta_s, beta_o, rho, shift, v, np.zeros(len(d_cf)), cfg)
    else:
        po0 = po_cf
        d1 = d_cf.copy()
        d1[k] = 1
        po1, _ = solve_outcome_fixed_point(d1, x, sf, inv_nf, beta_s, beta_o, rho, shift, v, np.zeros(len(d_cf)), cfg)

    sy1 = friend_average(sf, po1, inv_nf)
    sy0 = friend_average(sf, po0, inv_nf)
    xo1_k = add_intercept(np.column_stack([x, np.ones(len(d_cf)), sy1]))[k]
    xo0_k = add_intercept(np.column_stack([x, np.zeros(len(d_cf)), sy0]))[k]
    eta_o1 = xo1_k @ beta_o
    eta_o0 = xo0_k @ beta_o

    p_d1 = norm.cdf(eta_s_k)
    y1_if_d1 = safe_divide(bivnorm_cdf(np.array([eta_o1]), np.array([eta_s_k]), rho), np.array([p_d1]))[0]
    y1_if_d0 = safe_divide(
        norm.cdf(np.array([eta_o0])) - bivnorm_cdf(np.array([eta_o0]), np.array([eta_s_k]), rho),
        np.array([1.0 - p_d1]),
    )[0]
    return float(y1_if_d1 - y1_if_d0)


def simulate_policy_once(seed: int, target_idx: np.ndarray, shift: np.ndarray, estimation: dict, cfg: PeerEffectsConfig) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = estimation["X"]
    sf = estimation["sf"]
    inv_nf = estimation["inv_nf"]
    beta_s = estimation["bivariate"]["beta_s"]
    beta_o = estimation["bivariate"]["beta_o"]
    rho = estimation["bivariate"]["rho"]
    bnes = estimation["BNES"]
    bneo = estimation["BNEO"]
    n = len(bnes)

    ps_cf, v = solve_treatment_fixed_point(x, sf, inv_nf, beta_s, shift, bnes, cfg)
    eps = rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], size=n)
    eta_s = add_intercept(np.column_stack([x, v])) @ beta_s + shift
    d_cf = (eta_s + eps[:, 0] > 0).astype(int)
    po_cf, w = solve_outcome_fixed_point(d_cf, x, sf, inv_nf, beta_s, beta_o, rho, shift, v, bneo, cfg)
    eta_o = add_intercept(np.column_stack([x, d_cf, w])) @ beta_o
    o_cf = (eta_o + eps[:, 1] > 0).astype(int)

    eme = np.array([
        individual_marginal_effect(int(k), d_cf, po_cf, x, sf, inv_nf, beta_s, beta_o, rho, shift, v, cfg)
        for k in target_idx
    ])
    return np.r_[eme.mean(), d_cf[target_idx], o_cf[target_idx], d_cf, o_cf]


def run_counterfactuals(estimation: dict, cfg: PeerEffectsConfig):
    n = len(estimation["D"])
    target_count = min(cfg.target_count, n)
    income_like = estimation["data"]["bs_stu_asset"].astype(float).to_numpy()
    poorest_idx = np.argsort(income_like)[:target_count]
    popular_idx = np.argsort(estimation["sf"].sum(axis=0))[::-1][:target_count]

    shift_poor = np.zeros(n)
    shift_poor[poorest_idx] = cfg.policy_shift
    shift_popular = np.zeros(n)
    shift_popular[popular_idx] = cfg.policy_shift

    seeds = cfg.random_seed + np.arange(cfg.simulation_reps)
    came1 = Parallel(n_jobs=cfg.n_jobs)(
        delayed(simulate_policy_once)(int(seed), poorest_idx, shift_poor, estimation, cfg) for seed in seeds
    )
    came2 = Parallel(n_jobs=cfg.n_jobs)(
        delayed(simulate_policy_once)(int(seed + 10_000), popular_idx, shift_popular, estimation, cfg) for seed in seeds
    )
    came1 = np.vstack(came1)
    came2 = np.vstack(came2)

    slice_target_d = slice(1, target_count + 1)
    slice_target_o = slice(target_count + 1, 2 * target_count + 1)
    slice_all_d = slice(2 * target_count + 1, 2 * target_count + n + 1)
    slice_all_o = slice(2 * target_count + n + 1, 2 * target_count + 2 * n + 1)

    summary = {
        "CAME1": came1,
        "CAME2": came2,
        "poorest_idx": poorest_idx,
        "popular_idx": popular_idx,
        "mean_CAME1": came1[:, 0].mean(),
        "mean_CAME2": came2[:, 0].mean(),
        "mean_treated_all_policy1": came1[:, slice_all_d].sum(axis=1).mean(),
        "mean_treated_all_policy2": came2[:, slice_all_d].sum(axis=1).mean(),
        "mean_outcome_all_policy1": came1[:, slice_all_o].sum(axis=1).mean(),
        "mean_outcome_all_policy2": came2[:, slice_all_o].sum(axis=1).mean(),
        "sd_treated_all_policy1": came1[:, slice_all_d].sum(axis=1).std(ddof=1),
        "sd_treated_all_policy2": came2[:, slice_all_d].sum(axis=1).std(ddof=1),
        "sd_outcome_all_policy1": came1[:, slice_all_o].sum(axis=1).std(ddof=1),
        "sd_outcome_all_policy2": came2[:, slice_all_o].sum(axis=1).std(ddof=1),
        "mean_treated_target_policy1": came1[:, slice_target_d].sum(axis=1).mean(),
        "mean_treated_target_policy2": came2[:, slice_target_d].sum(axis=1).mean(),
        "mean_outcome_target_policy1": came1[:, slice_target_o].sum(axis=1).mean(),
        "mean_outcome_target_policy2": came2[:, slice_target_o].sum(axis=1).mean(),
    }
    return summary


# %%
def main(cfg: PeerEffectsConfig = PeerEffectsConfig()):
    np.random.seed(cfg.random_seed)
    start = time.process_time()
    data = pd.read_csv(cfg.data_path)
    sf_df = pd.read_csv(cfg.friend_matrix_path)

    estimation = run_npl_estimation(data, sf_df, cfg)
    print("\nBivariate probit coefficients")
    print("Treatment beta_s:", estimation["bivariate"]["beta_s"])
    print("Outcome beta_o:", estimation["bivariate"]["beta_o"])
    print("rho:", estimation["bivariate"]["rho"])
    print("optimizer success:", estimation["bivariate"]["result"].success)
    print("optimizer message:", estimation["bivariate"]["result"].message)

    ame = average_marginal_effect_no_network(estimation["D"], estimation["YY"], estimation["X"])
    print("Single-equation probit AME:", ame)
    two_step_selection_control_function(estimation["D"], estimation["YY"], estimation["X"])

    cf = run_counterfactuals(estimation, cfg)
    print("\nCounterfactual summary")
    for key, value in cf.items():
        if not isinstance(value, np.ndarray):
            print(f"{key}: {value}")
    print("Elapsed CPU time:", time.process_time() - start)
    return estimation, cf


# %%
if __name__ == "__main__":
    # For quick Colab tests, you can reduce simulation_reps and target_count, e.g.:
    # cfg = PeerEffectsConfig(simulation_reps=5, target_count=100, n_jobs=2)
    cfg = PeerEffectsConfig()
    main(cfg)
