# -*- coding: utf-8 -*-
"""
绘制 Gaia-DR4-like raw AL profile-5p 拟合结果
================================================

对应 C 模型：logll_gaia_al_raw_profile5p.c

这个绘图脚本适用于“先用最小二乘求 5 个恒星线性参数，MCMC 只采样行星参数 + jitter”的版本。
因此链文件中不再包含：
    dalpha0_star_mas, ddelta0_mas, pmra_star_masyr, pmdec_masyr, parallax_mas

绘图时，本脚本会对 best-fit 的行星参数重新做一次与 C 端完全一致的加权最小二乘，求出：
    bestfit_dalpha0_star_mas
    bestfit_ddelta0_mas
    bestfit_pmra_star_masyr
    bestfit_pmdec_masyr
    bestfit_parallax_mas
然后用它们绘制完整 AL 模型和 residual。

默认可直接运行：
    python3 plot.py

如果需要临时用命令行覆盖顶部配置：
    python3 plot.py --use_cli --data_matrix input.dat --chain chains/chain7.dat --nplanet 2
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MaxNLocator


# ============================================================
# 0. 用户配置区：正常情况下只改这里，然后直接运行 python3 plot.py
# ============================================================

DATA_MATRIX = "input.dat"
INPUT_INI = "input.ini"
CHAIN_FILE = "chains/chain7.dat"
NPLANET = 2
OUTDIR = "fit_plots_profile5p"

# 链文件中 log-likelihood 所在列。你的框架常用第三倒数列。
# Chain layout: sampled parameters followed by 3 metadata columns; cold chain beta=1.
LOGLIKE_COL = -3
PARAM_START_COL = 0
BURNIN_FRACTION = 0.60

# 没有 truth 文件就保持 None。
TRUTH_JSON = None

# sky-plane 图设置
SHOW_CONSTRAINT_LINES = True
LINE_HALF_LENGTH_MAS = 1.5

# 相位折叠图是否对模型点做平滑化显示。
PHASE_SMOOTH_NGRID = 800
PHASE_SMOOTH_WINDOW = 31   # 奇数更好；仅用于可视化平滑，不参与拟合

# 恒星质量，用于把 alpha_ast_mas + parallax_mas 转成 Mp 和 K。
# 你之前给出的 Mstar_in_g = 1.53153e33。这里换算到 Msun。
MSTAR_MSUN = 1.53153e33 / 1.98847e33

# 物理常数
MJUP_TO_MSUN = 9.547919e-4
AU_M = 1.495978707e11
DAY_S = 86400.0
TWOPI = 2.0 * np.pi
DEG2RAD = np.pi / 180.0

USE_INTERNAL_CONFIG_BY_DEFAULT = True


# [MODIFY HERE - JD epoch axis display]
def format_jd_epoch_axis(ax, nbins: int = 5) -> None:
    """Show JD/epoch x-axis labels as plain horizontal numbers."""
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    formatter.set_useOffset(False)
    ax.xaxis.set_major_formatter(formatter)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.xaxis.get_offset_text().set_visible(False)
    ax.tick_params(axis="x", labelrotation=0)
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")


# ============================================================
# 1. 轨道与 AL 模型函数：与 C 端保持一致
# ============================================================


def wrap_to_2pi(x):
    return np.mod(x, TWOPI)


def kepler_E_array(M: np.ndarray, e: float, max_iter: int = 100) -> np.ndarray:
    """批量求解 Kepler 方程 E - e sinE = M。"""
    M = np.asarray(wrap_to_2pi(M), dtype=float)
    E = M.copy() if e < 0.8 else np.full_like(M, np.pi, dtype=float)
    for _ in range(max_iter):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = -f / fp
        E = E + dE
        if np.nanmax(np.abs(dE)) < 1e-13:
            break
    bad = ~np.isfinite(E) | (np.abs(E - e*np.sin(E) - M) > 1e-11)
    if np.any(bad):
        lo, hi = np.zeros_like(M), np.full_like(M, TWOPI)
        for _ in range(60):
            mid = (lo + hi)/2
            low = mid - e*np.sin(mid) < M
            lo = np.where(low, mid, lo)
            hi = np.where(low, hi, mid)
        E = np.where(bad, (lo+hi)/2, E)
    return E


def orbit_xy_from_tau(t_jd: np.ndarray,
                      t_ref_jd: float,
                      P_day: float,
                      e: float,
                      tau_frac: float) -> Tuple[np.ndarray, np.ndarray]:
    """由 t_ref 下的 tau_frac 计算椭圆平面坐标 X,Y。"""
    tau_frac = float(tau_frac) - np.floor(float(tau_frac))
    M = TWOPI * tau_frac + TWOPI * (np.asarray(t_jd, dtype=float) - t_ref_jd) / P_day
    E = kepler_E_array(M, e)
    X = np.cos(E) - e
    Y = np.sqrt(max(0.0, 1.0 - e * e)) * np.sin(E)
    return X, Y


def thiele_innes(alpha_mas: float,
                 omega_deg: float,
                 Omega_deg: float,
                 cosi: float) -> Tuple[float, float, float, float]:
    """Thiele-Innes 常数。alpha_mas 可为负。"""
    omega = omega_deg * DEG2RAD
    Omega = Omega_deg * DEG2RAD
    cO, sO = np.cos(Omega), np.sin(Omega)
    cw, sw = np.cos(omega), np.sin(omega)
    ci = cosi
    A = alpha_mas * (cw * cO - sw * sO * ci)
    B = alpha_mas * (cw * sO + sw * cO * ci)
    F = alpha_mas * (-sw * cO - cw * sO * ci)
    G = alpha_mas * (-sw * sO + cw * cO * ci)
    return float(A), float(B), float(F), float(G)


def planet_reflex_offsets_mas(t_jd: np.ndarray,
                              t_ref_jd: float,
                              P_day: float,
                              e: float,
                              alpha_ast_mas: float,
                              tau_frac: float,
                              omega_deg: float,
                              cosi: float,
                              Omega_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    单颗行星导致的恒星/光心 reflex 切平面偏移。

    注意：alpha_ast_mas 在参数中为正值；角度仍按“行星相对恒星轨道”定义。
    为转换为恒星 reflex，这里与 C 端一致，传入 -alpha_ast_mas。
    """
    A, B, F, G = thiele_innes(-float(alpha_ast_mas), omega_deg, Omega_deg, cosi)
    X, Y = orbit_xy_from_tau(np.asarray(t_jd, dtype=float), t_ref_jd, P_day, e, tau_frac)
    dalpha_star_mas = B * X + G * Y
    ddelta_mas = A * X + F * Y
    return dalpha_star_mas, ddelta_mas


def compute_orbit_components(params: np.ndarray,
                              df: pd.DataFrame,
                              t_ref_jd: float,
                              nplanet: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """计算总轨道 reflex 以及每颗行星单独贡献。"""
    t = df["obs_time_tcb"].to_numpy(dtype=float)
    sin_psi = df["sin_psi"].to_numpy(dtype=float)
    cos_psi = df["cos_psi"].to_numpy(dtype=float)

    dra_total = np.zeros_like(t)
    ddec_total = np.zeros_like(t)
    al_total = np.zeros_like(t)
    per_dra: List[np.ndarray] = []
    per_ddec: List[np.ndarray] = []
    per_al: List[np.ndarray] = []

    for k in range(nplanet):
        b = 7 * k
        P_day = params[b + 0]
        e = params[b + 1]
        alpha = params[b + 2]
        tau = params[b + 3]
        omega = params[b + 4]
        cosi = params[b + 5]
        Omega = params[b + 6]
        dra_k, ddec_k = planet_reflex_offsets_mas(
            t_jd=t,
            t_ref_jd=t_ref_jd,
            P_day=P_day,
            e=e,
            alpha_ast_mas=alpha,
            tau_frac=tau,
            omega_deg=omega,
            cosi=cosi,
            Omega_deg=Omega,
        )
        al_k = dra_k * sin_psi + ddec_k * cos_psi
        dra_total += dra_k
        ddec_total += ddec_k
        al_total += al_k
        per_dra.append(dra_k)
        per_ddec.append(ddec_k)
        per_al.append(al_k)

    return dra_total, ddec_total, al_total, per_dra, per_ddec, per_al


# ============================================================
# 2. 数据读取与 profile 5p 最小二乘
# ============================================================


def sampled_parameter_names(nplanet: int) -> List[str]:
    """链文件中真正采样的参数名。"""
    names: List[str] = []
    for k in range(nplanet):
        p = k + 1
        names.extend([
            f"P{p}_days",
            f"e{p}",
            f"alpha_ast_mas{p}",
            f"tau{p}_frac",
            f"omega{p}_planet_deg",
            f"cosi{p}",
            f"Omega{p}_deg",
        ])
    names.append("sigma_jit_AL_mas")
    return names


def load_data_matrix(path: Path) -> Tuple[Dict[str, float], pd.DataFrame]:
    mat = np.loadtxt(path)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError(f"数据矩阵格式错误：{path}")
    if mat.shape[1] < 8:
        raise ValueError(f"数据矩阵列数不足，至少需要 8 列，当前 {mat.shape[1]} 列。")

    i_start = int(round(mat[0, 0]))
    n_ast = int(round(mat[0, 1]))
    ep1a = float(mat[0, 2])
    ep1b = float(mat[0, 3])
    t_ref = ep1a + ep1b
    nplanet_row0 = -1

    rows = mat[i_start:i_start + n_ast]
    if len(rows) != n_ast:
        raise ValueError(f"row0 N_ast={n_ast}，但实际可读数据行={len(rows)}")
    if rows.shape[1] < 11:
        padded = np.full((rows.shape[0], 11), np.nan, dtype=float)
        padded[:, :rows.shape[1]] = rows
        rows = padded

    df = pd.DataFrame({
        "obs_time_tcb": rows[:, 0],
        "centroid_pos_al_mas": rows[:, 1],
        "centroid_pos_error_al_mas": rows[:, 2],
        "scanAngle_rad": rows[:, 3],
        "sin_psi": rows[:, 4],
        "cos_psi": rows[:, 5],
        "parallaxFactorAlongScan": rows[:, 6],
        "outlier_flag": rows[:, 7],
        "synthetic_transit_id": rows[:, 8],
        "ccd_row": rows[:, 9],
        "fov_code": rows[:, 10],
    })
    info = {
        "i_start": float(i_start),
        "n_ast": float(n_ast),
        "ep1a": ep1a,
        "ep1b": ep1b,
        "t_ref_jd_tcb": t_ref,
        "nplanet_row0": float(nplanet_row0),
        "n_columns": float(mat.shape[1]),
    }
    return info, df


def load_chain(path: Path,
               npars: int,
               param_start_col: int,
               loglike_col: int,
               burnin_fraction: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    chain = np.loadtxt(path)
    if chain.ndim == 1:
        chain = chain.reshape(1, -1)
    if chain.shape[1] != param_start_col + npars + 3:
        raise ValueError(f"Expected {npars} parameters plus 3 chain metadata columns; got {chain.shape[1]} columns. Check chain format/version.")
    if loglike_col % chain.shape[1] in range(param_start_col, param_start_col + npars):
        raise ValueError("Likelihood column overlaps parameters")
    if chain.shape[1] < param_start_col + npars:
        raise ValueError(f"链文件列数不足：需要至少 {param_start_col+npars} 列参数，实际 {chain.shape[1]} 列。")
    loglike = chain[:, loglike_col]
    finite_ll = np.isfinite(loglike)
    finite_ll &= np.all(np.isfinite(chain[:, param_start_col:param_start_col+npars]), axis=1)
    if not np.any(finite_ll):
        raise ValueError("log-likelihood 列全是非有限值，请检查 LOGLIKE_COL。")

    n = chain.shape[0]
    i0 = int(np.floor(np.clip(burnin_fraction, 0.0, 0.95) * n))
    if not np.any(finite_ll[i0:]):
        raise ValueError("No finite likelihood after burn-in")
    best_idx = i0 + int(np.argmax(np.where(finite_ll[i0:], loglike[i0:], -np.inf)))
    params_post = chain[i0:, param_start_col:param_start_col + npars]
    params_post = params_post[np.all(np.isfinite(params_post), axis=1) & finite_ll[i0:]]
    if len(params_post) == 0:
        raise ValueError("去 burn-in 后没有有限参数样本。")
    return chain, params_post, loglike, best_idx


def read_truth_vector(truth_json: Optional[Path]) -> Optional[np.ndarray]:
    if truth_json is None or str(truth_json).strip() == "":
        return None
    if not truth_json.exists():
        print(f"[warning] 未找到 truth_json：{truth_json}；本次将不使用真值文件。")
        return None
    with open(truth_json, "r", encoding="utf-8") as f:
        obj = json.load(f)
    for key in ["truth_parameter_vector_for_c", "parameter_vector_for_c", "truth_param_vector_for_c"]:
        if key in obj:
            return np.asarray(obj[key], dtype=float)
    return None


def solve_profile_5p(params: np.ndarray,
                     df: pd.DataFrame,
                     t_ref_jd: float,
                     nplanet: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    对给定行星参数，最小二乘求解 5 个恒星线性参数。

    返回 x5：
        [dalpha0_star_mas, ddelta0_mas, pmra_star_masyr, pmdec_masyr, parallax_mas]
    """
    t = df["obs_time_tcb"].to_numpy(dtype=float)
    y = df["centroid_pos_al_mas"].to_numpy(dtype=float)
    sigma = df["centroid_pos_error_al_mas"].to_numpy(dtype=float)
    sin_psi = df["sin_psi"].to_numpy(dtype=float)
    cos_psi = df["cos_psi"].to_numpy(dtype=float)
    pal = df["parallaxFactorAlongScan"].to_numpy(dtype=float)
    outlier = df["outlier_flag"].to_numpy(dtype=float)

    sigma_jit = float(params[7 * nplanet])
    dt_yr = (t - t_ref_jd) / 365.25
    _, _, al_orbit, _, _, _ = compute_orbit_components(params, df, t_ref_jd, nplanet)

    used = np.isfinite(t) & np.isfinite(y) & np.isfinite(sigma) & (sigma > 0) & (outlier < 0.5)
    used &= np.isfinite(sin_psi) & np.isfinite(cos_psi) & np.isfinite(pal) & np.isfinite(al_orbit)
    if np.any((outlier < 0.5) & ~used) or not np.all(np.isfinite(outlier)):
        raise ValueError("Invalid unflagged AL observation")
    if used.sum() < 5:
        raise ValueError("可用于 profile 5p 的点少于 5 个。")

    yprime = y[used] - al_orbit[used]
    H = np.column_stack([
        sin_psi[used],
        cos_psi[used],
        dt_yr[used] * sin_psi[used],
        dt_yr[used] * cos_psi[used],
        pal[used],
    ])
    sigma_eff = np.sqrt(sigma[used] ** 2 + sigma_jit ** 2)
    w = 1.0 / sigma_eff ** 2
    sqrtw = np.sqrt(w)
    Hw = H * sqrtw[:, None]
    yw = yprime * sqrtw

    x5, residuals, rank, svals = np.linalg.lstsq(Hw, yw, rcond=None)
    if rank != 5:
        raise ValueError("Rank-deficient AL design matrix")
    logdet = float(2 * np.log(svals).sum())
    _, ss, vt = np.linalg.svd(Hw, full_matrices=False)
    covariance = (vt.T / ss**2) @ vt
    info_extra = {"logdet_AL_normal": logdet}
    for a in range(5):
        for b in range(5):
            info_extra[f"conditional_cov_{a}_{b}"] = float(covariance[a,b])
    info = {
        "n_used_for_profile5p": float(used.sum()),
        "rank_profile5p": float(rank),
        "cond_profile5p": float(svals[0] / svals[-1]) if len(svals) and svals[-1] > 0 else np.inf,
    }
    info.update(info_extra)
    return x5, info


def evaluate_model(params: np.ndarray,
                   df: pd.DataFrame,
                   t_ref_jd: float,
                   nplanet: int) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, float]]:
    """用 best-fit 采样参数 + profile 5p 计算完整模型。"""
    x5, ls_info = solve_profile_5p(params, df, t_ref_jd, nplanet)

    t = df["obs_time_tcb"].to_numpy(dtype=float)
    y = df["centroid_pos_al_mas"].to_numpy(dtype=float)
    sigma = df["centroid_pos_error_al_mas"].to_numpy(dtype=float)
    sin_psi = df["sin_psi"].to_numpy(dtype=float)
    cos_psi = df["cos_psi"].to_numpy(dtype=float)
    pal = df["parallaxFactorAlongScan"].to_numpy(dtype=float)
    outlier = df["outlier_flag"].to_numpy(dtype=float)
    sigma_jit = float(params[7 * nplanet])

    dt_yr = (t - t_ref_jd) / 365.25
    dra_orb, ddec_orb, al_orbit, per_dra, per_ddec, per_al = compute_orbit_components(params, df, t_ref_jd, nplanet)

    dalpha0, ddelta0, pmra, pmdec, plx = x5
    dra_single = dalpha0 + pmra * dt_yr
    ddec_single = ddelta0 + pmdec * dt_yr
    al_single = dra_single * sin_psi + ddec_single * cos_psi + plx * pal
    al_model = al_single + al_orbit
    sigma_eff = np.sqrt(sigma ** 2 + sigma_jit ** 2)
    residual = y - al_model

    out = df.copy()
    out["dt_yr"] = dt_yr
    out["al_single_model_mas"] = al_single
    out["al_orbit_model_mas"] = al_orbit
    out["al_model_mas"] = al_model
    out["al_obs_minus_single_mas"] = y - al_single
    out["al_residual_mas"] = residual
    out["al_residual_over_sigma"] = residual / sigma_eff
    out["sigma_eff_mas"] = sigma_eff
    out["dalpha_single_mas"] = dra_single
    out["ddelta_single_mas"] = ddec_single
    out["dalpha_orbit_total_mas"] = dra_orb
    out["ddelta_orbit_total_mas"] = ddec_orb
    out["dalpha_pseudopoint_mas"] = dra_orb + residual * sin_psi
    out["ddelta_pseudopoint_mas"] = ddec_orb + residual * cos_psi
    out["used_in_likelihood_like_C"] = (outlier < 0.5) & np.isfinite(t) & np.isfinite(y) & np.isfinite(sigma) & (sigma > 0) & np.isfinite(sin_psi) & np.isfinite(cos_psi) & np.isfinite(pal) & np.isfinite(al_orbit)

    for k in range(nplanet):
        p = k + 1
        out[f"al_orbit_model_p{p}_mas"] = per_al[k]
        out[f"dalpha_orbit_p{p}_mas"] = per_dra[k]
        out[f"ddelta_orbit_p{p}_mas"] = per_ddec[k]

    return out, x5, ls_info


# ============================================================
# 3. 参数表、派生量与统计量
# ============================================================


def mass_from_alpha_bisection(alpha_mas: float,
                              parallax_mas: float,
                              P_day: float,
                              mstar_msun: float) -> Tuple[float, float]:
    """由 alpha_ast_mas 反推 Mp。返回 (Mp_Msun, a_star_AU)。"""
    if not (alpha_mas > 0 and parallax_mas > 0 and P_day > 0 and mstar_msun > 0):
        return np.nan, np.nan
    a_star_AU = alpha_mas / parallax_mas
    P_yr = P_day / 365.25

    def f(q: float) -> float:
        # q = Mp/Mstar
        mtot = mstar_msun * (1.0 + q)
        a_rel = (mtot * P_yr * P_yr) ** (1.0 / 3.0)
        return a_rel * q / (1.0 + q) - a_star_AU

    lo, hi = 0.0, 1.0
    while f(hi) < 0.0 and hi < 1e6:
        hi *= 2.0
    if hi >= 1e6:
        return np.nan, a_star_AU
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    q = 0.5 * (lo + hi)
    return q * mstar_msun, a_star_AU


def k_from_a_star(P_day: float, e: float, cosi: float, a_star_AU: float) -> float:
    if not (P_day > 0 and 0 <= e < 1 and np.isfinite(cosi) and np.isfinite(a_star_AU)):
        return np.nan
    sini = np.sqrt(max(0.0, 1.0 - cosi * cosi))
    if sini <= 0:
        return 0.0
    K_AU_per_day = TWOPI * a_star_AU * sini / (P_day * np.sqrt(max(1e-300, 1.0 - e * e)))
    return K_AU_per_day * AU_M / DAY_S


def make_sampled_parameter_table(names: List[str],
                                 best_params: np.ndarray,
                                 samples: np.ndarray,
                                 truth: Optional[np.ndarray]) -> pd.DataFrame:
    q16, q50, q84 = posterior_quantiles(samples, best_params, (len(names)-1)//7)
    data = {"parameter": names, "best": best_params, "median": q50, "p16": q16, "p84": q84}
    if truth is not None and len(truth) >= len(best_params):
        # 兼容旧 truth：只取前 npars；若 truth 是旧 20 参数，前 14 个行星参数仍可对应。
        data["truth_or_first_columns"] = truth[:len(best_params)]
        data["best_minus_truth"] = best_params - truth[:len(best_params)]
    return pd.DataFrame(data)


def make_profile5p_table(x5: np.ndarray, ls_info: Dict[str, float]) -> pd.DataFrame:
    names = [
        "dalpha0_star_mas",
        "ddelta0_mas",
        "pmra_star_masyr",
        "pmdec_masyr",
        "parallax_mas",
    ]
    df = pd.DataFrame({"parameter": names, "profile_best": x5})
    for key, val in ls_info.items():
        df[key] = val
    return df


def make_derived_planet_table(params: np.ndarray,
                              x5: np.ndarray,
                              nplanet: int,
                              mstar_msun: float) -> pd.DataFrame:
    plx = float(x5[4])
    rows = []
    for k in range(nplanet):
        b = 7 * k
        P = float(params[b + 0])
        e = float(params[b + 1])
        alpha = float(params[b + 2])
        cosi = float(params[b + 5])
        Mp_Msun, a_star_AU = mass_from_alpha_bisection(alpha, plx, P, mstar_msun)
        K_mps = k_from_a_star(P, e, cosi, a_star_AU)
        rows.append({
            "planet": k + 1,
            "P_day": P,
            "e": e,
            "alpha_ast_mas": alpha,
            "cosi": cosi,
            "i_deg": math.degrees(math.acos(min(1.0, max(-1.0, cosi)))),
            "parallax_mas_profile": plx,
            "Mstar_Msun_used": mstar_msun,
            "a_star_AU_from_alpha": a_star_AU,
            "Mp_Msun_from_alpha": Mp_Msun,
            "Mp_Mjup_from_alpha": Mp_Msun / MJUP_TO_MSUN if np.isfinite(Mp_Msun) else np.nan,
            "K_mps_from_alpha": K_mps,
        })
    return pd.DataFrame(rows)


def fit_statistics(model: pd.DataFrame, n_sampled_pars: int, n_profile_pars: int = 5) -> Dict[str, float]:
    used = model["used_in_likelihood_like_C"].to_numpy(dtype=bool)
    r = model.loc[used, "al_residual_mas"].to_numpy(dtype=float)
    sig = model.loc[used, "sigma_eff_mas"].to_numpy(dtype=float)
    n = len(r)
    chi2 = float(np.sum((r / sig) ** 2)) if n else np.nan
    dof = max(1, n - n_sampled_pars - n_profile_pars)
    rms = float(np.sqrt(np.mean(r * r))) if n else np.nan
    wrms = float(np.sqrt(np.sum((r * r) / (sig * sig)) / np.sum(1.0 / (sig * sig)))) if n else np.nan
    return {
        "n_used": float(n),
        "n_total": float(len(model)),
        "n_sampled_parameters": float(n_sampled_pars),
        "n_profile_parameters": float(n_profile_pars),
        "chi2": chi2,
        "reduced_chi2": chi2 / dof if n else np.nan,
        "rms_mas": rms,
        "wrms_mas": wrms,
        "median_sigma_eff_mas": float(np.median(sig)) if n else np.nan,
        "max_abs_residual_mas": float(np.max(np.abs(r))) if n else np.nan,
    }


# ============================================================
# 4. 绘图函数
# ============================================================


def save_al_raw_time_series(model: pd.DataFrame, outdir: Path) -> None:
    t = model["obs_time_tcb"].to_numpy(dtype=float)
    y = model["centroid_pos_al_mas"].to_numpy(dtype=float)
    sig = model["centroid_pos_error_al_mas"].to_numpy(dtype=float)
    used = model["used_in_likelihood_like_C"].to_numpy(dtype=bool)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.errorbar(t[used], y[used], yerr=sig[used], fmt=".", ms=4, alpha=0.75, label="AL data")
    if np.any(~used):
        ax.scatter(t[~used], y[~used], marker="x", label="flagged/outlier")
    ax.plot(t, model["al_model_mas"], lw=1.4, label="profile5p + planets model")
    ax.plot(t, model["al_single_model_mas"], lw=1.0, alpha=0.8, label="profile 5p single-star part")
    ax.set_xlabel("JD(TCB)")
    format_jd_epoch_axis(ax)
    ax.set_ylabel("centroid_pos_al (mas)")
    ax.set_title("Raw Gaia-like AL time series")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(outdir / "01_al_raw_time_series.png", dpi=220)
    plt.close(fig)


def save_al_orbital_signal(model: pd.DataFrame, outdir: Path, nplanet: int) -> None:
    t = model["obs_time_tcb"].to_numpy(dtype=float)
    used = model["used_in_likelihood_like_C"].to_numpy(dtype=bool)
    y_orb = model["al_obs_minus_single_mas"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.scatter(t[used], y_orb[used], s=16, label="data - profile 5p")
    ax.plot(t, model["al_orbit_model_mas"], lw=1.5, label="combined planet AL model")
    for k in range(nplanet):
        ax.plot(t, model[f"al_orbit_model_p{k+1}_mas"], lw=1.0, alpha=0.8, label=f"planet {k+1}")
    ax.axhline(0.0, lw=0.8)
    ax.set_xlabel("JD(TCB)")
    format_jd_epoch_axis(ax)
    ax.set_ylabel("AL orbital signal (mas)")
    ax.set_title("AL orbital signal after subtracting profile 5p model")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(outdir / "02_al_orbital_signal_time_series.png", dpi=220)
    plt.close(fig)


def save_residual_plots(model: pd.DataFrame, outdir: Path) -> None:
    t = model["obs_time_tcb"].to_numpy(dtype=float)
    r = model["al_residual_mas"].to_numpy(dtype=float)
    sig = model["sigma_eff_mas"].to_numpy(dtype=float)
    used = model["used_in_likelihood_like_C"].to_numpy(dtype=bool)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.errorbar(t[used], r[used], yerr=sig[used], fmt=".", ms=4, alpha=0.8)
    ax.axhline(0.0, lw=0.8)
    ax.set_xlabel("JD(TCB)")
    format_jd_epoch_axis(ax)
    ax.set_ylabel("AL O-C (mas)")
    ax.set_title("AL residuals")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "03_al_residuals_time_series.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.hist(r[used], bins=30, alpha=0.8)
    ax.axvline(0.0, lw=0.8)
    ax.set_xlabel("AL residual (mas)")
    ax.set_ylabel("count")
    ax.set_title("Residual histogram")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "04_al_residual_histogram.png", dpi=220)
    plt.close(fig)

    # 额外诊断：残差 vs scan angle / CCD row / FoV
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(model.loc[used, "scanAngle_rad"], r[used], s=16, alpha=0.75)
    ax.axhline(0.0, lw=0.8)
    ax.set_xlabel("scanAngle_rad")
    ax.set_ylabel("AL residual (mas)")
    ax.set_title("Residual vs scan angle")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "07_residual_vs_scanAngle.png", dpi=220)
    plt.close(fig)

    if model["ccd_row"].notna().any():
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.scatter(model.loc[used, "ccd_row"], r[used], s=16, alpha=0.75)
        ax.axhline(0.0, lw=0.8)
        ax.set_xlabel("CcdRow[1-7]")
        ax.set_ylabel("AL residual (mas)")
        ax.set_title("Residual vs CCD row")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "08_residual_vs_ccd_row.png", dpi=220)
        plt.close(fig)

    if model["fov_code"].notna().any():
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.scatter(model.loc[used, "fov_code"], r[used], s=16, alpha=0.75)
        ax.axhline(0.0, lw=0.8)
        ax.set_xlabel("fov_code: FovP=-1, FovF=+1")
        ax.set_ylabel("AL residual (mas)")
        ax.set_title("Residual vs FoV")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "09_residual_vs_fov.png", dpi=220)
        plt.close(fig)


def dense_orbit_track(params: np.ndarray,
                      t_ref_jd: float,
                      nplanet: int,
                      t_min: float,
                      t_max: float,
                      ngrid: int = 2000) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    t_dense = np.linspace(t_min, t_max, ngrid)
    dra_total = np.zeros_like(t_dense)
    ddec_total = np.zeros_like(t_dense)
    per = []
    for k in range(nplanet):
        b = 7 * k
        P, e, alpha, tau, omega, cosi, Omega = params[b:b+7]
        # 画完整一圈轨道，用一周期采样，比观测跨度线更直观
        phase_t = t_ref_jd + np.linspace(0.0, P, ngrid)
        dra_one, ddec_one = planet_reflex_offsets_mas(phase_t, t_ref_jd, P, e, alpha, tau, omega, cosi, Omega)
        per.append((dra_one, ddec_one))
        dra_d, ddec_d = planet_reflex_offsets_mas(t_dense, t_ref_jd, P, e, alpha, tau, omega, cosi, Omega)
        dra_total += dra_d
        ddec_total += ddec_d
    return t_dense, dra_total, ddec_total, per


def save_skyplane_plot(model: pd.DataFrame,
                       params: np.ndarray,
                       t_ref_jd: float,
                       nplanet: int,
                       outdir: Path,
                       show_constraint_lines: bool,
                       line_half_length_mas: float) -> None:
    t = model["obs_time_tcb"].to_numpy(dtype=float)
    dra = model["dalpha_orbit_total_mas"].to_numpy(dtype=float)
    ddec = model["ddelta_orbit_total_mas"].to_numpy(dtype=float)
    xp = model["dalpha_pseudopoint_mas"].to_numpy(dtype=float)
    yp = model["ddelta_pseudopoint_mas"].to_numpy(dtype=float)
    psi = model["scanAngle_rad"].to_numpy(dtype=float)
    used = model["used_in_likelihood_like_C"].to_numpy(dtype=bool)

    _, dra_dense, ddec_dense, per_full = dense_orbit_track(params, t_ref_jd, nplanet, float(np.min(t)), float(np.max(t)))

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(dra_dense, ddec_dense, lw=1.5, label="combined reflex track over observed span")
    for k, (dra_one, ddec_one) in enumerate(per_full):
        ax.plot(dra_one, ddec_one, lw=1.0, alpha=0.7, label=f"planet {k+1} full reflex ellipse")
    ax.scatter(dra[used], ddec[used], s=20, label="best-fit epoch model points", zorder=3)
    ax.scatter(xp[used], yp[used], marker="x", s=25, label="AL pseudo-points around model", zorder=4)

    if show_constraint_lines:
        half = float(line_half_length_mas)
        n_ra = model["cos_psi"].to_numpy(dtype=float)
        n_dec = -model["sin_psi"].to_numpy(dtype=float)
        step = max(1, len(t) // 150)
        for i in range(0, len(t), step):
            if not used[i]:
                continue
            x0, y0 = xp[i], yp[i]
            dx, dy = half * n_ra[i], half * n_dec[i]
            ax.plot([x0 - dx, x0 + dx], [y0 - dy, y0 + dy], lw=0.7, alpha=0.25)

    ax.axhline(0.0, lw=0.8)
    ax.axvline(0.0, lw=0.8)
    ax.set_xlabel(r"$\Delta \alpha^\ast$ reflex (mas)")
    ax.set_ylabel(r"$\Delta \delta$ reflex (mas)")
    ax.set_title("Sky-plane stellar/photocentre reflex orbit from best-fit parameters")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=10, frameon=True)
    fig.tight_layout()
    fig.savefig(outdir / "05_skyplane_reflex_orbit.png", dpi=240)
    plt.close(fig)



def save_skyplane_and_residuals_combined_plot(model: pd.DataFrame,
                                              params: np.ndarray,
                                              t_ref_jd: float,
                                              nplanet: int,
                                              outdir: Path,
                                              show_constraint_lines: bool,
                                              line_half_length_mas: float) -> None:
    """
    Paper-style combined diagnostic figure.

    Output only:
      05_al_skyplane_reflex_orbit_with_residuals.png

    Layout:
      top    : sky-plane stellar/photocentre reflex orbit constrained by AL scans
      bottom : AL O-C residuals versus time

    This version intentionally removes titles, minimizes margins, and uses
    thicker lines/markers so that the figure remains clear after printing.
    """
    # ---------- Top panel: sky-plane reflex orbit ----------
    t = model["obs_time_tcb"].to_numpy(dtype=float)
    dra = model["dalpha_orbit_total_mas"].to_numpy(dtype=float)
    ddec = model["ddelta_orbit_total_mas"].to_numpy(dtype=float)
    xp = model["dalpha_pseudopoint_mas"].to_numpy(dtype=float)
    yp = model["ddelta_pseudopoint_mas"].to_numpy(dtype=float)
    psi = model["scanAngle_rad"].to_numpy(dtype=float)
    used = model["used_in_likelihood_like_C"].to_numpy(dtype=bool)

    _, dra_dense, ddec_dense, per_full = dense_orbit_track(
        params, t_ref_jd, nplanet, float(np.min(t)), float(np.max(t))
    )

    # ---------- Bottom panel: AL residual time series ----------
    r = model["al_residual_mas"].to_numpy(dtype=float)
    sig = model["sigma_eff_mas"].to_numpy(dtype=float)

    plt.rcParams.update({
        "font.size": 19,
        "axes.labelsize": 18,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 16,
        "axes.linewidth": 1.25,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "xtick.major.size": 5.5,
        "ytick.major.size": 5.5,
    })

    fig, (ax_sky, ax_res) = plt.subplots(
        2, 1,
        figsize=(9.2, 10.2),
        gridspec_kw={"height_ratios": [7, 2], "hspace": 0.08},
    )

    # Main orbit curves: deliberately thick for printed figures.
    ax_sky.plot(
        dra_dense, ddec_dense,
        lw=2.8,
        label="combined reflex track",
        zorder=2,
    )
    for k, (dra_one, ddec_one) in enumerate(per_full):
        ax_sky.plot(
            dra_one, ddec_one,
            lw=2.2,
            alpha=0.82,
            label=f"planet ${chr(98 + k)}$ full reflex ellipse",
            zorder=1,
        )

    # Epoch model points and AL pseudo-points.
    ax_sky.scatter(
        dra[used], ddec[used],
        s=42,
        linewidths=0.9,
        edgecolors="black",
        label="best-fit epoch model points",
        zorder=4,
    )
    ax_sky.scatter(
        xp[used], yp[used],
        marker="x",
        s=56,
        linewidths=1.8,
        label="AL pseudo-points around model",
        zorder=5,
    )

    if show_constraint_lines:
        half = float(line_half_length_mas)
        n_ra = model["cos_psi"].to_numpy(dtype=float)
        n_dec = -model["sin_psi"].to_numpy(dtype=float)
        step = max(1, len(t) // 150)
        for i in range(0, len(t), step):
            if not used[i]:
                continue
            x0, y0 = xp[i], yp[i]
            dx, dy = half * n_ra[i], half * n_dec[i]
            ax_sky.plot(
                [x0 - dx, x0 + dx],
                [y0 - dy, y0 + dy],
                lw=1.15,
                alpha=0.38,
                zorder=0,
            )

    ax_sky.axhline(0.0, lw=1.35, alpha=0.75)
    ax_sky.axvline(0.0, lw=1.35, alpha=0.75)
    ax_sky.set_xlabel(r"$\Delta \alpha^\ast$ reflex (mas)", labelpad=3)
    ax_sky.set_ylabel(r"$\Delta \delta$ reflex (mas)")
    ax_sky.set_aspect("equal", adjustable="box")
    ax_sky.grid(alpha=0.25, linewidth=0.8)
    ax_sky.legend(
        loc="upper right",
        frameon=True,
        fancybox=True,
        framealpha=0.92,
        borderpad=0.55,
        labelspacing=0.45,
        handlelength=2.0,
    )
    # 上方轨道图的显示范围，单位 mas
    ax_sky.set_xlim(-3, 4)
    ax_sky.set_ylim(-4, 4)

    # Residual panel: thicker error bars and clearer data points.
    ax_res.errorbar(
        t[used], r[used],
        yerr=sig[used],
        fmt="o",
        ms=4.8,
        capsize=2.3,
        elinewidth=1.05,
        markeredgewidth=0.8,
        alpha=0.90,
        zorder=3,
    )
    order = np.argsort(t[used])
    ax_res.plot(
        t[used][order], r[used][order],
        lw=1.35,
        alpha=0.55,
        zorder=2,
    )
    ax_res.axhline(0.0, lw=1.35, alpha=0.78)
    ax_res.set_xlabel("JD(TCB)", labelpad=3)
    format_jd_epoch_axis(ax_res)
    ax_res.set_ylabel("AL O-C (mas)")
    ax_res.grid(alpha=0.25, linewidth=0.8)
    # ax_res.legend(
    #     loc="best",
    #     frameon=True,
    #     fancybox=True,
    #     framealpha=0.92,
    #     borderpad=0.45,
    #     labelspacing=0.35,
    #     handlelength=1.8,
    # )

    # Make frame and ticks clearer in print.
    for ax in (ax_sky, ax_res):
        for spine in ax.spines.values():
            spine.set_linewidth(1.25)
        ax.tick_params(axis="both", which="both", width=1.2, length=5.5)
        ax.margins(x=0.01, y=0.04)

    # Tight page occupation for paper insertion.
    fig.subplots_adjust(
        left=0.085,
        right=0.995,
        bottom=0.070,
        top=0.995,
        hspace=0.075,
    )
    fig.savefig(
        outdir / "05_al_skyplane_reflex_orbit_with_residuals.png",
        dpi=320,
        bbox_inches="tight",
        pad_inches=0.01,
    )
    plt.close(fig)

def smooth_periodic_curve(phase: np.ndarray, value: np.ndarray, ngrid: int, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """对相位折叠后的模型点做周期平滑，仅用于展示。"""
    order = np.argsort(phase)
    ph = phase[order]
    val = value[order]
    ph_ext = np.concatenate([ph - 1.0, ph, ph + 1.0])
    val_ext = np.concatenate([val, val, val])
    grid = np.linspace(0.0, 1.0, ngrid)
    interp = np.interp(grid, ph_ext, val_ext)
    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    kernel = np.ones(w, dtype=float) / w
    pad = w // 2
    interp_pad = np.concatenate([interp[-pad:], interp, interp[:pad]])
    sm = np.convolve(interp_pad, kernel, mode="valid")
    return grid, sm[:len(grid)]


def save_phase_folded_plots(model: pd.DataFrame,
                            params: np.ndarray,
                            t_ref_jd: float,
                            nplanet: int,
                            outdir: Path) -> None:
    t = model["obs_time_tcb"].to_numpy(dtype=float)
    y_total = model["al_obs_minus_single_mas"].to_numpy(dtype=float)
    sig = model["centroid_pos_error_al_mas"].to_numpy(dtype=float)
    used = model["used_in_likelihood_like_C"].to_numpy(dtype=bool)

    for k in range(nplanet):
        b = 7 * k
        P = params[b + 0]
        tau = params[b + 3]
        phase = np.mod(tau + (t - t_ref_jd) / P, 1.0)
        model_k = model[f"al_orbit_model_p{k+1}_mas"].to_numpy(dtype=float)
        other = np.zeros_like(y_total)
        for j in range(nplanet):
            if j != k:
                other += model[f"al_orbit_model_p{j+1}_mas"].to_numpy(dtype=float)
        y_k = y_total - other


        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.errorbar(phase[used], y_k[used], yerr=sig[used], fmt=".", ms=4, alpha=0.75,
                    label="data - profile 5p - other planets")
        ax.scatter(phase[used], model_k[used], s=12, alpha=0.35, label="model at observed scan angles")
        ax.axhline(0.0, lw=0.8)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("mean-anomaly phase from tau at t_ref")
        ax.set_ylabel("AL signal (mas)")
        ax.set_title(f"Phase-folded AL signal for planet {k+1}")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()
        fig.savefig(outdir / f"06_phase_folded_planet_{k+1}.png", dpi=220)
        plt.close(fig)


# ============================================================
# 5. 主程序
# ============================================================


def read_input_ini_values(path: Path) -> Dict[str, str]:
    """Read simple key: value pairs from input.ini when available."""
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, val = line.split(":", 1)
        out[key.strip()] = val.strip()
    return out


def get_mstar_msun_from_ini_or_default(data_matrix: Path) -> float:
    """Use input.ini Mstar_Msun when present; otherwise keep the script default."""
    candidates = [data_matrix.parent / Path(INPUT_INI).name, Path(INPUT_INI)]
    for ini_path in candidates:
        ini = read_input_ini_values(ini_path)
        if "Mstar_in_g" in ini:
            value = float(ini["Mstar_in_g"].split(",")[0]) / 1.98847e33
            if np.isfinite(value) and value > 0:
                return value
            raise ValueError("Invalid Mstar_in_g")
        if "Mstar_Msun" in ini:
            try:
                return float(ini["Mstar_Msun"].split(",", 1)[0].strip())
            except ValueError:
                pass
    return float(MSTAR_MSUN)


def make_args_from_internal_config() -> argparse.Namespace:
    truth_json = None if TRUTH_JSON is None or str(TRUTH_JSON).strip() == "" else str(TRUTH_JSON)
    return argparse.Namespace(
        data_matrix=str(DATA_MATRIX),
        chain=str(CHAIN_FILE),
        nplanet=int(NPLANET) if NPLANET is not None else None,
        outdir=str(OUTDIR),
        loglike_col=int(LOGLIKE_COL),
        param_start_col=int(PARAM_START_COL),
        burnin_fraction=float(BURNIN_FRACTION),
        truth_json=truth_json,
        show_constraint_lines=bool(SHOW_CONSTRAINT_LINES),
        line_half_length_mas=float(LINE_HALF_LENGTH_MAS),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制 Gaia raw AL profile-5p 拟合结果。")
    parser.add_argument("--use_cli", action="store_true", help="使用命令行参数覆盖脚本顶部配置。")
    parser.add_argument("--data_matrix", default=DATA_MATRIX)
    parser.add_argument("--chain", default=CHAIN_FILE)
    parser.add_argument("--nplanet", type=int, default=NPLANET)
    parser.add_argument("--outdir", default=OUTDIR)
    parser.add_argument("--loglike_col", type=int, default=LOGLIKE_COL)
    parser.add_argument("--param_start_col", type=int, default=PARAM_START_COL)
    parser.add_argument("--burnin_fraction", type=float, default=BURNIN_FRACTION)
    parser.add_argument("--truth_json", default=TRUTH_JSON)
    parser.add_argument("--show_constraint_lines", action="store_true")
    parser.add_argument("--no_constraint_lines", action="store_true")
    parser.add_argument("--line_half_length_mas", type=float, default=LINE_HALF_LENGTH_MAS)

    import sys
    if USE_INTERNAL_CONFIG_BY_DEFAULT and len(sys.argv) == 1:
        return make_args_from_internal_config()
    args = parser.parse_args()
    if USE_INTERNAL_CONFIG_BY_DEFAULT and not args.use_cli:
        return make_args_from_internal_config()
    if args.no_constraint_lines:
        args.show_constraint_lines = False
    elif not args.show_constraint_lines:
        args.show_constraint_lines = bool(SHOW_CONSTRAINT_LINES)
    return args



def posterior_quantiles(samples, best, nplanet):
    """Unwrap periodic coordinates around best sample; intervals may cross nominal bounds."""
    result = np.percentile(samples, [16, 50, 84], axis=0)
    for k in range(nplanet):
        for offset, period in ((3, 1.0), (4, 360.0), (6, 360.0)):
            j = 7*k + offset
            center = best[j]
            unwrapped = center + (samples[:, j] - center + period/2) % period - period/2
            result[:, j] = np.percentile(unwrapped, [16, 50, 84])
            if result[2,j] - result[0,j] > period/2:
                warnings.warn(f"Broad periodic posterior in parameter {j}; quantiles may not summarize modes.")
    return result


def likelihood_diagnostics(model, info, k, img_ll, chain_ll):
    used = model["used_in_likelihood_like_C"].to_numpy(dtype=bool)
    r = model.loc[used, "al_residual_mas"].to_numpy(float)
    sig = model.loc[used, "sigma_eff_mas"].to_numpy(float)
    profile = float(-0.5 * np.sum((r/sig)**2 + np.log(2*np.pi*sig**2)))
    marginal = profile + 0.5 * (k*np.log(2*np.pi) - info["logdet_AL_normal"])
    total = marginal + img_ll
    delta = total - chain_ll
    if not np.isclose(total, chain_ll, rtol=0, atol=0.05):
        warnings.warn(f"Recomputed likelihood differs from chain by {delta:.6g}; verify chain precision, beta and C helper conventions.")
    return dict(loglike_AL_profile=profile, loglike_AL_marginal=marginal, loglike_IMG=img_ll, loglike_total_recomputed=total, loglike_chain=float(chain_ll), loglike_difference=delta)

def main() -> None:
    args = parse_args()
    data_matrix = Path(args.data_matrix)
    chain_path = Path(args.chain)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not data_matrix.exists():
        raise FileNotFoundError(f"找不到输入矩阵文件：{data_matrix.resolve()}")
    if not chain_path.exists():
        raise FileNotFoundError(f"找不到链文件：{chain_path.resolve()}")

    info, df = load_data_matrix(data_matrix)
    nplanet = args.nplanet if args.nplanet is not None else int(round(info["nplanet_row0"]))
    npars = 7 * nplanet + 1
    names = sampled_parameter_names(nplanet)
    ini = read_input_ini_values(data_matrix.parent / Path(INPUT_INI).name)
    if int(ini["N_parm"]) != npars or int(ini["ndim_data"]) != int(info["n_columns"]):
        raise ValueError("input.ini N_parm or ndim_data mismatch")

    chain, params_post, loglike, best_idx = load_chain(
        path=chain_path,
        npars=npars,
        param_start_col=args.param_start_col,
        loglike_col=args.loglike_col,
        burnin_fraction=args.burnin_fraction,
    )
    best_params = chain[best_idx, args.param_start_col:args.param_start_col + npars]
    t_ref = float(info["t_ref_jd_tcb"])

    truth_path = None if args.truth_json is None or str(args.truth_json).strip() == "" else Path(args.truth_json)
    truth = read_truth_vector(truth_path)

    model, x5, ls_info = evaluate_model(best_params, df, t_ref, nplanet)
    stats = fit_statistics(model, n_sampled_pars=npars, n_profile_pars=5)
    stats.update(likelihood_diagnostics(model, ls_info, 5, 0.0, loglike[best_idx]))

    sampled_table = make_sampled_parameter_table(names, best_params, params_post, truth)
    profile_table = make_profile5p_table(x5, ls_info)
    mstar_msun_for_derived = get_mstar_msun_from_ini_or_default(data_matrix)
    derived_table = make_derived_planet_table(best_params, x5, nplanet, mstar_msun_for_derived)

    sampled_table.to_csv(outdir / "bestfit_sampled_parameters.csv", index=False, encoding="utf-8-sig")
    profile_table.to_csv(outdir / "bestfit_profile5p_astrometry.csv", index=False, encoding="utf-8-sig")
    derived_table.to_csv(outdir / "bestfit_derived_planet_quantities.csv", index=False, encoding="utf-8-sig")
    model.to_csv(outdir / "bestfit_model_timeseries.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([stats]).to_csv(outdir / "fit_statistics.csv", index=False, encoding="utf-8-sig")

    # 兼容你旧的文件名习惯：把 sampled + profile + derived 合并成一个总参数表。
    combined_rows = []
    for _, r in sampled_table.iterrows():
        combined_rows.append({"section": "sampled", **r.to_dict()})
    for _, r in profile_table.iterrows():
        combined_rows.append({"section": "profile_5p", "parameter": r["parameter"], "best": r["profile_best"]})
    for _, r in derived_table.iterrows():
        for key, val in r.items():
            if key != "planet":
                combined_rows.append({"section": f"derived_planet_{int(r['planet'])}", "parameter": key, "best": val})
    pd.DataFrame(combined_rows).to_csv(outdir / "bestfit_parameters.csv", index=False, encoding="utf-8-sig")

    # Only generate the paper-style AL sky-plane + residual figure.
    save_skyplane_and_residuals_combined_plot(model, best_params, t_ref, nplanet, outdir,
                                              show_constraint_lines=bool(args.show_constraint_lines),
                                              line_half_length_mas=float(args.line_half_length_mas))

    print("=" * 78)
    print("Gaia raw AL profile-5p plotting finished")
    print(f"data_matrix       = {data_matrix}")
    print(f"chain             = {chain_path}")
    print(f"outdir            = {outdir}")
    print(f"nplanet           = {nplanet}")
    print(f"n_sampled_pars    = {npars}")
    print(f"Mstar_Msun used for derived Mp = {mstar_msun_for_derived:.12g}")
    print(f"t_ref_jd_tcb      = {t_ref:.12f}")
    print(f"best row index    = {best_idx}")
    print(f"best loglike      = {loglike[best_idx]:.8g}")
    print("profile 5p:")
    for name, val in zip(["dalpha0*", "ddelta0", "pmra*", "pmdec", "parallax"], x5):
        print(f"  {name:10s} = {val:+.12g}")
    print("derived companion masses from alpha_ast_mas:")
    for _, row in derived_table.iterrows():
        print(
            f"  planet {int(row['planet'])}: "
            f"alpha_ast_mas={row['alpha_ast_mas']:.12g}, "
            f"Mp_Mjup={row['Mp_Mjup_from_alpha']:.12g}"
        )
    print("saved files:")
    for fn in [
        "bestfit_sampled_parameters.csv",
        "bestfit_profile5p_astrometry.csv",
        "bestfit_derived_planet_quantities.csv",
        "bestfit_parameters.csv",
        "bestfit_model_timeseries.csv",
        "fit_statistics.csv",
        "05_al_skyplane_reflex_orbit_with_residuals.png",
    ]:
        print(f"  {outdir / fn}")
    print("=" * 78)


if __name__ == "__main__":
    main()
