# -*- coding: utf-8 -*-
"""
Gaia-like raw AL epoch astrometry simulator.

This script reads a GOST scanning-geometry CSV and generates the raw along-scan
quantity used by the AL likelihood model:

    AL = (alpha0 + mu_alpha* dt + orbital_alpha*) sin(psi)
       + (delta0 + mu_delta  dt + orbital_delta ) cos(psi)
       + parallax * parallaxFactorAlongScan
       + noise


    output:
    row0 = [AL_start_row, N_al, floor(t_ref_jd_tcb), fractional_t_ref_jd_tcb, ...]
    data row = [
        obs_time_tcb,
        centroid_pos_al_mas,
        centroid_pos_error_al_mas,
        scanAngle_rad,
        sin_psi,
        cos_psi,
        parallaxFactorAlongScan,
        outlier_flag,
        synthetic_transit_id,
        ccd_row,
        fov_code
    ]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# 01. USER CONFIGURATION
# =============================================================================

# Input scanning geometry from the Gaia Observation Forecast Tool (GOST).
GOST_CSV = r"D:\Software\Python\PythonFile\simulateALData\gost_HD206893.csv"

# Output directory and target identifier.
OUTPUT_DIR = r"D:\Software\Python\PythonFile\simulateALData\gaia_al_raw_output_HD206893_checked"
TARGET_NAME = "HD206893"

# Random seed for reproducible noise realizations.
RANDOM_SEED = 64

# Reference epoch: J2016.0 by default (JD 2457389.0, TCB).
USE_CUSTOM_T_REF_JD_TCB = False
REF_EPOCH_JYEAR_TCB = 2016.0
CUSTOM_T_REF_JD_TCB = 2457389.0
# Optional: reuse scan geometry and per-observation uncertainties from an existing input.dat.
GEOMETRY_DAT = None
GEOMETRY_KIND = "AL_IMG"
WRITE_JOINT_INPUT = True
REFERENCE_MODE = "img_consistent"

# -----------------------------------------------------------------------------
# Reference orbit and phase
# -----------------------------------------------------------------------------
# Orbital phase parameterization:
#   "tau": tau_fraction = ((t_ref - T0) / P) mod 1.
#   "T0": periastron epoch T0_jd, converted to tau_fraction.
# "literature_tau": published post-reference periastron phase, converted to GLEAM phase.
PHASE_PARAMETER = "literature_tau"

# Orbital scale parameterization:
#   "alpha_ast_mas": angular semimajor axis of the stellar reflex orbit [mas].
#   "K_mps": stellar RV semi-amplitude [m/s], converted to alpha_ast_mas.
#   "mass_mjup": companion mass [M_Jup], converted to alpha_ast_mas.
SCALE_PARAMETER = "mass_mjup"

# Host-star mass [M_sun], required for the mass-based scale.
MSTAR_MSUN = 1.32

# -----------------------------------------------------------------------------
# Host-star astrometry
# -----------------------------------------------------------------------------
# Injected single-star astrometric parameters at t_ref. pmra_star_masyr is mu_alpha*; do not apply cos(dec) again.
# For J2016.0, the Gaia Archive query template is:
# SELECT
#     'jyear' AS epoch_format,
#     g.ref_epoch AS epoch_value,
#     'tcb' AS epoch_scale,
#     g.ra AS ra_init,
#     g.dec AS dec_init,
#     g.pmra AS pm_ra_star_masyr,
#     g.pmdec AS pm_dec_masyr,
#     g.parallax AS parallax_mas,
#     g.radial_velocity AS rv_sys_kms,
#     g.phot_g_mean_mag AS Gmag,
#     ap.mass_flame AS Mstar_Msun
# FROM gaiadr3.gaia_source AS g
# LEFT JOIN gaiadr3.astrophysical_parameters AS ap
#     ON g.source_id = ap.source_id
# WHERE g.source_id =

STAR = dict(
    # ICRS reference position at t_ref [deg].
    # ra_ref_deg is right ascension alpha, not alpha cos(delta).
    ra_ref_deg=326.3417007918157,
    dec_ref_deg=-12.783352283336647,
    # Tangent-plane position offsets at t_ref [mas].
    dalpha0_star_mas=0.0,  # Initial Delta alpha* = Delta alpha cos(delta).
    ddelta0_mas=0.0,  # Initial Delta delta.
    # Zero offsets place the star at the adopted tangent-plane origin at t_ref.
    # Nonzero offsets displace the star relative to that origin.
    pmra_star_masyr=94.11170797027064,
    pmdec_masyr=-0.4633855782241898,
    parallax_mas=24.527534260182925,
)

# -----------------------------------------------------------------------------
# Companion orbital elements
# -----------------------------------------------------------------------------
# omega_deg is companion-relative; the negative reflex scale reverses the orbit for the star.
# For PHASE_PARAMETER="tau", supply tau_fraction.
# For PHASE_PARAMETER="T0", supply T0_jd.
# For SCALE_PARAMETER="alpha_ast_mas", supply alpha_ast_mas.
# For SCALE_PARAMETER="K_mps", supply K_mps.
# For SCALE_PARAMETER="mass_mjup", supply mass_mjup.
# Hinkley et al. (2023), Appendix A, Table A.1 (arXiv Table 4).
# https://arxiv.org/html/2208.04867 ; Jacobi orbital medians.
# Here the published relative-orbit angles are used directly, without a 180-degree shift.
# The simulator/GLEAM use independent astrocentric Keplerians; the literal medians
# therefore do not define an exact joint orbit, particularly at GRAVITY precision.
# The default proxy is a separate, explicitly documented IMG-compatible validation orbit.
# Masses and parallax are fixed to literature/catalog values. All original IMG rows retained.
# Select REFERENCE_MODE="literature" (or --mode literature) for the unadjusted medians.
LITERATURE_PLANETS = [
    dict(name="B", P_day=9350.0, e=0.14, mass_mjup=28.0, omega_deg=183.0,
         cosi=math.cos(math.radians(146.8)), Omega_deg=73.5,
         tau_literature=0.308, ref_mjd_literature=59000.0),
    dict(name="c", P_day=2090.0, e=0.41, mass_mjup=12.7, omega_deg=46.0,
         cosi=math.cos(math.radians(150.9)), Omega_deg=89.1,
         tau_literature=0.687, ref_mjd_literature=59000.0),
]
# Proxy obtained with scipy least_squares minimizing IMG standardized residuals
# plus independent Gaussian penalties in P,e,i,omega,Omega,tau about the published medians.
# Literature penalty scales: B=(440,.05,3.6,10,4.2,.025), c=(40.5,.03,2.95,8,6.95,.0115).
# This is NOT a posterior sample from Hinkley+ or an independent observational inference.
IMG_CONSISTENT_PLANETS = [
    dict(name="B", P_day=9366.158893449729, e=0.15486633657825466, mass_mjup=28.0,
         omega_deg=180.11803446517658, cosi=math.cos(math.radians(146.98313429326552)),
         Omega_deg=74.13927399618075, tau_literature=0.3009320925943436, ref_mjd_literature=59000.0),
    dict(name="c", P_day=2093.594916192741, e=0.40120261290926845, mass_mjup=12.7,
         omega_deg=45.02975758682553, cosi=math.cos(math.radians(152.09799133744585)),
         Omega_deg=89.51574634024539, tau_literature=0.6856849969403618, ref_mjd_literature=59000.0),
]
PLANETS = LITERATURE_PLANETS if REFERENCE_MODE == "literature" else IMG_CONSISTENT_PLANETS
# Input columns: JD, delta_RA*, delta_Dec, sigma_RA*, sigma_Dec, rho, ID, MJD, epoch ID.
# Original GRAVITY relative astrometry; rho is retained in the exported rows.
# The validation proxy above was constructed using diagonal IMG uncertainties.
IMG_ROWS = [
    [2458681.9, 130.73, 198.12, 0.06, 0.06, -0.77, 1.0, 58681.4, 1.0],
    [2458708.66, 127.06, 199.24, 0.08, 0.15, -0.93, 1.0, 58708.16, 2.0],
    [2459453.59, 20.08, 205.8, 0.08, 0.06, -0.87, 1.0, 59453.09, 3.0],
    [2459454.62, -76.56, -82.74, 0.14, 0.09, -0.88, 2.0, 59454.12, 4.0],
    [2459485.61, -72.06, -85.36, 0.06, 0.11, -0.83, 2.0, 59485.11, 5.0],
    [2459504.56, -69.27, -86.79, 0.06, 0.07, -0.7, 2.0, 59504.06, 6.0],
]


# -----------------------------------------------------------------------------
# Epoch uncertainty model
# -----------------------------------------------------------------------------
# Per-observation AL uncertainties: interpolate the empirical curve in Gaia G magnitude if enabled.
USE_FIG_A1_AL_ERROR = True
GAIA_ALSIG_CSV = r"D:\Software\Python\PythonFile\simulateALData\DR3_ALsig.csv"
FIGA1_GMAG_COL = "G magnitude"
FIGA1_SIGMA_COL = "Standard_deviation_of_AL_field_angle/mas"
TARGET_G_MAG = 6.586  # manuscript table; rounded Gaia G
SIGMA_AL_MAS = 0.20  # Constant AL uncertainty [mas] when the empirical curve is disabled.

# Gaia-like AL noise model
# Use the blue curve in Fig. A.1 of the Gaia EDR3 astrometric solution paper.
# The curve represents AL post-fit residual scatter (RSE).
# This is an empirical approximation to single-observation AL scatter,
# not a full Gaia noise model; CCD, gate, FoV, colour and time-dependent systematics are omitted.
#
# Treatment outside the tabulated magnitude range:
# The blue curve starts near G = 5; extrapolation for brighter stars is not recommended.
# Bright-end options (G < G_min):
#   "inflate": BRIGHT_G_FACTOR * sigma(G_min) (recommended default).
#   "clamp": sigma(G_min).
#   "error": require an explicitly specified uncertainty.
#   "extrapolate_log": extrapolate in log(sigma) (not recommended).
BRIGHT_G_MODE = "inflate"  # "inflate", "clamp", "error", "extrapolate_log"
BRIGHT_G_FACTOR = 2.0  # Bright-end uncertainty multiplier in inflate mode.
# Faint-end treatment (G > G_max); the curve extends to approximately G = 21.
FAINT_G_MODE = "clamp"  # "clamp", "error", "extrapolate_log"
AL_ERROR_FLOOR_MAS = 0.0  # Optional AL uncertainty floor [mas].

# Optional transit-to-transit G-magnitude scatter (e.g. source variability).
RANDOMIZE_G_MAG_PER_TRANSIT = True
G_MAG_TRANSIT_SCATTER = 0.02  # G-magnitude scatter [mag].

# Optional outlier injection; disabled for standard validation runs.
INJECT_OUTLIERS = False
OUTLIER_FRACTION = 0.02  # Fraction of randomly selected outliers.
OUTLIER_SIGMA_MAS = 5.0  # Additional outlier noise scale [mas].

# Injected AL jitter [mas], added in quadrature to measurement noise.
SIGMA_JIT_AL_TRUE_MAS = 0.0


# =============================================================================
# 02. CONSTANTS AND INPUT SCHEMA
# =============================================================================

PI = math.pi
TWOPI = 2.0 * math.pi
DEG2RAD = math.pi / 180.0
MJUP_TO_MSUN = 0.000954588
AU_M = 1.495978707e11

GOST_REQUIRED_COLUMNS = {
    "target": "Target",
    "ra_rad": "ra[rad]",
    "dec_rad": "dec[rad]",
    "obs_time_gaia_utc": "ObservationTimeAtGaia[UTC]",
    "ccd_row": "CcdRow[1-7]",
    "zeta_field_angle_rad": "zetaFieldAngle[rad]",
    "scan_angle_rad": "scanAngle[rad]",
    "fov": "Fov[FovP=preceding/FovF=following]",
    "parallax_factor_al": "parallaxFactorAlongScan",
    "parallax_factor_ac": "parallaxFactorAcrossScan",
    "obs_time_tcb": "ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]",
}

GOST_OPTIONAL_COLUMNS = {
    "ra_hms": "ra[h:m:s]",
    "dec_dms": "dec[d:m:s]",
}


# =============================================================================
# 03. NUMERICAL AND COORDINATE UTILITIES
# =============================================================================

def jyear_to_jd_tcb(jyear: float) -> float:
    return 2451545.0 + (float(jyear) - 2000.0) * 365.25


def get_t_ref_jd_tcb() -> float:
    if USE_CUSTOM_T_REF_JD_TCB:
        return float(CUSTOM_T_REF_JD_TCB)
    return jyear_to_jd_tcb(float(REF_EPOCH_JYEAR_TCB))


def wrap_to_2pi(x: float) -> float:
    y = math.fmod(float(x), TWOPI)
    if y < 0.0:
        y += TWOPI
    return y


def frac01(x: float) -> float:
    return float(x - math.floor(x))


def kepler_E(M: float, e: float) -> float:
    M = wrap_to_2pi(M)
    E = M if e < 0.8 else PI
    for _ in range(100):
        f = E - e * math.sin(E) - M
        fp = 1.0 - e * math.cos(E)
        if (not math.isfinite(f)) or (not math.isfinite(fp)) or abs(fp) < 1.0e-15:
            return float("nan")
        dE = -f / fp
        E += dE
        if abs(dE) < 1.0e-13:
            break
    return float(E)


def normalize_colname(name: str) -> str:
    return "".join(ch.lower() for ch in str(name).strip() if ch.isalnum())


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    new_cols = [str(c).strip() for c in df.columns]
    if len(set(new_cols)) != len(new_cols):
        raise ValueError(f"列名去掉首尾空格后出现重复：{new_cols}")
    df.columns = new_cols
    return df


def get_exact_or_normalized_column(df: pd.DataFrame, expected_name: str) -> str:
    expected = expected_name.strip()
    if expected in df.columns:
        return expected
    expected_norm = normalize_colname(expected)
    matches = [c for c in df.columns if normalize_colname(c) == expected_norm]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise KeyError(f"期望列 {expected_name!r} 匹配到多个列：{matches}")
    raise KeyError(f"未找到 GOST 必需列 {expected_name!r}。当前列名：{list(df.columns)}")


def fov_to_code(value) -> int:
    s = str(value).strip().lower()
    if ("fovp" in s) or ("preced" in s) or (s == "p"):
        return -1
    if ("fovf" in s) or ("follow" in s) or (s == "f"):
        return +1
    return 0


def safe_sini_from_cosi(cosi: float) -> float:
    s2 = 1.0 - float(cosi) * float(cosi)
    if s2 <= 0.0:
        return 1.0e-12
    return math.sqrt(s2)


def alpha_star_mas_from_K(K_mps: float, period_days: float, ecc: float, cosi: float, plx_mas: float) -> float:
    P_sec = float(period_days) * 86400.0
    sini = safe_sini_from_cosi(float(cosi))
    fac = math.sqrt(max(0.0, 1.0 - float(ecc) * float(ecc)))
    a_star_m = float(K_mps) * P_sec * fac / (TWOPI * sini)
    a_star_au = a_star_m / AU_M
    return float(a_star_au * float(plx_mas))


def alpha_star_mas_from_mass(mp_mjup: float, period_days: float, mstar_msun: float, plx_mas: float) -> float:
    mp_msun = float(mp_mjup) * MJUP_TO_MSUN
    mtot = float(mstar_msun) + mp_msun
    period_yr = float(period_days) / 365.25
    a_rel_au = (period_yr * period_yr * mtot) ** (1.0 / 3.0)
    a_star_au = a_rel_au * mp_msun / mtot
    return float(a_star_au * float(plx_mas))


# =============================================================================
# 04. NOISE MODEL
# =============================================================================

def read_figA1_al_sigma_curve(csv_path: str,
                              g_col: str = FIGA1_GMAG_COL,
                              sigma_col: str = FIGA1_SIGMA_COL) -> Tuple[np.ndarray, np.ndarray]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"未找到 AL 误差曲线文件：{csv_path}\n"
            "若不使用该文件，请将 USE_FIG_A1_AL_ERROR 改为 False。"
        )

    tab = pd.read_csv(path, sep=None, engine="python")
    tab = canonicalize_columns(tab)

    try:
        g_name = get_exact_or_normalized_column(tab, g_col)
    except KeyError:
        if tab.shape[1] >= 2:
            g_name = tab.columns[0]
        else:
            raise

    try:
        sig_name = get_exact_or_normalized_column(tab, sigma_col)
    except KeyError:
        if tab.shape[1] >= 2:
            sig_name = tab.columns[1]
        else:
            raise

    g = pd.to_numeric(tab[g_name], errors="coerce").to_numpy(dtype=float)
    sig = pd.to_numeric(tab[sig_name], errors="coerce").to_numpy(dtype=float)

    ok = np.isfinite(g) & np.isfinite(sig) & (sig > 0.0)
    if int(ok.sum()) < 2:
        raise ValueError("AL 误差曲线中的有效点少于 2 个。")

    g = g[ok]
    sig = sig[ok]
    idx = np.argsort(g)
    g = g[idx]
    sig = sig[idx]

    unique_g = []
    unique_sig = []
    for val in np.unique(g):
        m = g == val
        unique_g.append(float(val))
        unique_sig.append(float(np.median(sig[m])))

    g_grid = np.asarray(unique_g, dtype=float)
    sigma_grid = np.asarray(unique_sig, dtype=float)
    if g_grid.size < 2 or not np.all(np.diff(g_grid) > 0.0):
        raise ValueError("AL 误差曲线的 G 星等网格不合法。")
    return g_grid, sigma_grid


def interp_log_sigma_including_extrapolation(G: float, g_grid: np.ndarray, sigma_grid: np.ndarray) -> float:
    G = float(G)
    log_sig = np.log(np.asarray(sigma_grid, dtype=float))
    g = np.asarray(g_grid, dtype=float)

    if G <= g[0]:
        slope = (log_sig[1] - log_sig[0]) / (g[1] - g[0])
        return float(math.exp(log_sig[0] + slope * (G - g[0])))
    if G >= g[-1]:
        slope = (log_sig[-1] - log_sig[-2]) / (g[-1] - g[-2])
        return float(math.exp(log_sig[-1] + slope * (G - g[-1])))
    return float(math.exp(np.interp(G, g, log_sig)))


def sigma_al_from_figA1_gmag(G: float,
                             g_grid: np.ndarray,
                             sigma_grid: np.ndarray,
                             bright_mode: str = BRIGHT_G_MODE,
                             bright_factor: float = BRIGHT_G_FACTOR,
                             faint_mode: str = FAINT_G_MODE,
                             floor_mas: float = AL_ERROR_FLOOR_MAS) -> Tuple[float, str]:
    G = float(G)
    g_min = float(g_grid[0])
    g_max = float(g_grid[-1])
    bright_mode = str(bright_mode).strip().lower()
    faint_mode = str(faint_mode).strip().lower()

    if not math.isfinite(G):
        raise ValueError(f"TARGET_G_MAG 不是有限数值：{G}")

    if G < g_min:
        if bright_mode == "clamp":
            sigma = float(sigma_grid[0])
            source = f"bright_clamp_to_Gmin_{g_min:.3f}"
        elif bright_mode == "inflate":
            sigma = float(bright_factor) * float(sigma_grid[0])
            source = f"bright_inflate_{bright_factor:.3g}_times_sigma_Gmin_{g_min:.3f}"
        elif bright_mode == "error":
            raise ValueError(f"目标 G={G:.3f} 小于误差曲线最小 G={g_min:.3f}。")
        elif bright_mode == "extrapolate_log":
            sigma = interp_log_sigma_including_extrapolation(G, g_grid, sigma_grid)
            source = "bright_log_extrapolated"
        else:
            raise ValueError(f"未知 BRIGHT_G_MODE={bright_mode!r}")
    elif G > g_max:
        if faint_mode == "clamp":
            sigma = float(sigma_grid[-1])
            source = f"faint_clamp_to_Gmax_{g_max:.3f}"
        elif faint_mode == "error":
            raise ValueError(f"目标 G={G:.3f} 大于误差曲线最大 G={g_max:.3f}。")
        elif faint_mode == "extrapolate_log":
            sigma = interp_log_sigma_including_extrapolation(G, g_grid, sigma_grid)
            source = "faint_log_extrapolated"
        else:
            raise ValueError(f"未知 FAINT_G_MODE={faint_mode!r}")
    else:
        sigma = float(math.exp(np.interp(G, g_grid, np.log(sigma_grid))))
        source = "log_interpolated"

    floor_mas = float(floor_mas)
    if floor_mas < 0.0:
        raise ValueError("AL_ERROR_FLOOR_MAS 不能为负。")
    if floor_mas > 0.0:
        sigma = math.sqrt(sigma * sigma + floor_mas * floor_mas)
        source += f"_plus_floor_{floor_mas:.4g}mas"

    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"计算得到非法 AL sigma={sigma} mas。")
    return float(sigma), source


def make_sigma_al_array(n_al: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    if n_al <= 0:
        raise ValueError("N_al 必须为正。")

    if not USE_FIG_A1_AL_ERROR:
        sigma = float(SIGMA_AL_MAS)
        if sigma <= 0.0 or not math.isfinite(sigma):
            raise ValueError(f"SIGMA_AL_MAS 非法：{SIGMA_AL_MAS}")
        sigma_al = np.full(n_al, sigma, dtype=float)
        g_each = np.full(n_al, np.nan, dtype=float)
        info = dict(mode="constant_sigma", sigma_al_mas=sigma)
        return sigma_al, g_each, info

    g_grid, sigma_grid = read_figA1_al_sigma_curve(GAIA_ALSIG_CSV)

    if RANDOMIZE_G_MAG_PER_TRANSIT:
        if float(G_MAG_TRANSIT_SCATTER) < 0.0:
            raise ValueError("G_MAG_TRANSIT_SCATTER 不能为负。")
        g_each = rng.normal(float(TARGET_G_MAG), float(G_MAG_TRANSIT_SCATTER), size=n_al)
    else:
        g_each = np.full(n_al, float(TARGET_G_MAG), dtype=float)

    sigma_vals = []
    labels = []
    for gval in g_each:
        sig, label = sigma_al_from_figA1_gmag(
            float(gval),
            g_grid,
            sigma_grid,
            bright_mode=BRIGHT_G_MODE,
            bright_factor=BRIGHT_G_FACTOR,
            faint_mode=FAINT_G_MODE,
            floor_mas=AL_ERROR_FLOOR_MAS,
        )
        sigma_vals.append(sig)
        labels.append(label)

    sigma_al = np.asarray(sigma_vals, dtype=float)
    info = dict(
        mode="FigA1_blue_curve_sigma",
        csv_path=str(GAIA_ALSIG_CSV),
        target_g_mag=float(TARGET_G_MAG),
        randomize_g_mag_per_transit=bool(RANDOMIZE_G_MAG_PER_TRANSIT),
        g_mag_transit_scatter=float(G_MAG_TRANSIT_SCATTER),
        sigma_al_median_mas=float(np.median(sigma_al)),
        sigma_al_min_mas=float(np.min(sigma_al)),
        sigma_al_max_mas=float(np.max(sigma_al)),
        sigma_source_labels=sorted(set(labels)),
    )
    return sigma_al, g_each, info


# =============================================================================
# 05. SCANNING GEOMETRY
# =============================================================================

def read_gost_exact_columns(gost_csv: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    df = pd.read_csv(gost_csv, sep=None, engine="python")
    df = canonicalize_columns(df)

    matched: Dict[str, str] = {}
    for key, expected in GOST_REQUIRED_COLUMNS.items():
        matched[key] = get_exact_or_normalized_column(df, expected)

    optional_matched: Dict[str, str] = {}
    for key, expected in GOST_OPTIONAL_COLUMNS.items():
        try:
            optional_matched[key] = get_exact_or_normalized_column(df, expected)
        except KeyError:
            pass

    out = pd.DataFrame()
    out["target"] = df[matched["target"]].astype(str)
    out["ra_rad"] = pd.to_numeric(df[matched["ra_rad"]], errors="raise")
    out["dec_rad"] = pd.to_numeric(df[matched["dec_rad"]], errors="raise")
    out["ObservationTimeAtGaia_UTC"] = df[matched["obs_time_gaia_utc"]].astype(str)
    out["obs_time_tcb"] = pd.to_numeric(df[matched["obs_time_tcb"]], errors="raise")
    out["ccd_row"] = pd.to_numeric(df[matched["ccd_row"]], errors="raise").astype(int)
    out["zetaFieldAngle_rad"] = pd.to_numeric(df[matched["zeta_field_angle_rad"]], errors="raise")
    out["scanAngle_rad"] = pd.to_numeric(df[matched["scan_angle_rad"]], errors="raise")
    out["parallaxFactorAlongScan"] = pd.to_numeric(df[matched["parallax_factor_al"]], errors="raise")
    out["parallaxFactorAcrossScan"] = pd.to_numeric(df[matched["parallax_factor_ac"]], errors="raise")
    out["fov_label"] = df[matched["fov"]].astype(str).str.strip()
    out["fov_code"] = out["fov_label"].map(fov_to_code).astype(int)

    if "ra_hms" in optional_matched:
        out["ra_hms"] = df[optional_matched["ra_hms"]].astype(str)
    if "dec_dms" in optional_matched:
        out["dec_dms"] = df[optional_matched["dec_dms"]].astype(str)

    if not np.all(np.isfinite(out["obs_time_tcb"].to_numpy(dtype=float))):
        raise ValueError("obs_time_tcb 中存在非有限值。")
    if not np.all(np.isfinite(out["scanAngle_rad"].to_numpy(dtype=float))):
        raise ValueError("scanAngle_rad 中存在非有限值。")
    if not np.all(np.isfinite(out["parallaxFactorAlongScan"].to_numpy(dtype=float))):
        raise ValueError("parallaxFactorAlongScan 中存在非有限值。")

    bad_rows = sorted(set(out.loc[~out["ccd_row"].between(1, 7), "ccd_row"].tolist()))
    if bad_rows:
        raise ValueError(f"CcdRow[1-7] 出现非 1--7 值：{bad_rows}")

    out = out.sort_values("obs_time_tcb").reset_index(drop=True)
    out["synthetic_transit_id"] = np.arange(1, len(out) + 1, dtype=np.int64)

    matched.update(optional_matched)
    return out, matched


# =============================================================================
# 06. KEPLERIAN ORBIT MODEL
# =============================================================================
# Phase and sky-plane projection follow the AL_user_logll.c convention.

def literature_tau_to_t0(tau_after: float, ref_mjd: float, period_days: float) -> float:
    """orbitize!: periastron AFTER its reference epoch, expressed in periods.
    MJD to JD adds 2400000.5, not 2400000. Numerical JD convention retained
    because the literature does not specify a time scale for all epochs.
    """
    return 2400000.5 + float(ref_mjd) + float(tau_after) * float(period_days)


def tau_from_planet_input(planet: Dict[str, float], t_ref_jd: float) -> float:
    mode = str(PHASE_PARAMETER).strip().lower()
    P_day = float(planet["P_day"])
    if mode == "literature_tau":
        t0 = literature_tau_to_t0(planet["tau_literature"], planet["ref_mjd_literature"], P_day)
        return frac01((float(t_ref_jd) - t0) / P_day)
    if mode == "tau":
        if "tau_fraction" not in planet:
            raise KeyError(f"行星 {planet.get('name', '')} 缺少 tau_fraction。")
        return frac01(float(planet["tau_fraction"]))
    if mode == "t0":
        if "T0_jd" not in planet:
            raise KeyError(f"行星 {planet.get('name', '')} 缺少 T0_jd。")
        return frac01((float(t_ref_jd) - float(planet["T0_jd"])) / P_day)
    raise ValueError("PHASE_PARAMETER 只能为 'tau'、'T0' 或 'literature_tau'。")


def alpha_from_planet_input(planet: Dict[str, float]) -> float:
    mode = str(SCALE_PARAMETER).strip().lower()
    P_day = float(planet["P_day"])
    e = float(planet["e"])
    cosi = float(planet["cosi"])
    plx_mas = float(STAR["parallax_mas"])

    if mode == "alpha_ast_mas":
        if "alpha_ast_mas" not in planet:
            raise KeyError(f"行星 {planet.get('name', '')} 缺少 alpha_ast_mas。")
        alpha = float(planet["alpha_ast_mas"])
    elif mode == "k_mps":
        if "K_mps" not in planet:
            raise KeyError(f"行星 {planet.get('name', '')} 缺少 K_mps。")
        alpha = alpha_star_mas_from_K(float(planet["K_mps"]), P_day, e, cosi, plx_mas)
    elif mode == "mass_mjup":
        if "mass_mjup" not in planet:
            raise KeyError(f"行星 {planet.get('name', '')} 缺少 mass_mjup。")
        alpha = alpha_star_mas_from_mass(float(planet["mass_mjup"]), P_day, float(MSTAR_MSUN), plx_mas)
    else:
        raise ValueError("SCALE_PARAMETER 只能为 'alpha_ast_mas', 'K_mps' 或 'mass_mjup'。")

    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"行星 {planet.get('name', '')} 的 alpha_ast_mas 非法：{alpha}")
    return float(alpha)


def validate_planet(planet: Dict[str, float]) -> None:
    name = planet.get("name", "")
    P_day = float(planet["P_day"])
    e = float(planet["e"])
    cosi = float(planet["cosi"])
    if not (P_day > 0.0 and math.isfinite(P_day)):
        raise ValueError(f"行星 {name} 的 P_day 非法。")
    if not (0.0 <= e < 1.0 and math.isfinite(e)):
        raise ValueError(f"行星 {name} 的 e 非法。")
    if not (-1.0 <= cosi <= 1.0 and math.isfinite(cosi)):
        raise ValueError(f"行星 {name} 的 cosi 非法。")


def calc_M_tau(t_jd: float, t_ref_jd: float, period_days: float, tau_fraction: float) -> float:
    return wrap_to_2pi(TWOPI * float(tau_fraction) + TWOPI * (float(t_jd) - float(t_ref_jd)) / float(period_days))


def thiele_innes(rho_mas: float,
                 omega_deg: float,
                 Omega_deg: float,
                 cosi: float) -> Tuple[float, float, float, float]:
    omega = float(omega_deg) * DEG2RAD
    Omega = float(Omega_deg) * DEG2RAD
    cO, sO = math.cos(Omega), math.sin(Omega)
    cw, sw = math.cos(omega), math.sin(omega)
    ci = float(cosi)

    A = rho_mas * (cw * cO - sw * sO * ci)
    B = rho_mas * (cw * sO + sw * cO * ci)
    F = rho_mas * (-sw * cO - cw * sO * ci)
    G = rho_mas * (-sw * sO + cw * cO * ci)
    return float(A), float(B), float(F), float(G)


def planet_reflex_offsets_mas(t_jd: float,
                              t_ref_jd: float,
                              planet: Dict[str, float],
                              tau_fraction: float,
                              alpha_ast_mas: float) -> Tuple[float, float]:
    M = calc_M_tau(t_jd, t_ref_jd, float(planet["P_day"]), tau_fraction)
    E = kepler_E(M, float(planet["e"]))
    if not math.isfinite(E):
        raise RuntimeError(f"Kepler 方程求解失败：planet={planet.get('name', '')}, t={t_jd}")

    e = float(planet["e"])
    X = math.cos(E) - e
    Y = math.sqrt(max(0.0, 1.0 - e * e)) * math.sin(E)

    A, B, F, G = thiele_innes(
        rho_mas=-float(alpha_ast_mas),
        omega_deg=float(planet["omega_deg"]),
        Omega_deg=float(planet["Omega_deg"]),
        cosi=float(planet["cosi"]),
    )

    dalpha_star_mas = B * X + G * Y
    ddelta_mas = A * X + F * Y
    return float(dalpha_star_mas), float(ddelta_mas)


def prepared_planets(t_ref_jd: float) -> List[Dict[str, float]]:
    out = []
    for planet in PLANETS:
        validate_planet(planet)
        tau = tau_from_planet_input(planet, t_ref_jd)
        alpha = alpha_from_planet_input(planet)
        item = dict(planet)
        if PHASE_PARAMETER.lower() == "literature_tau":
            item["T0_jd"] = literature_tau_to_t0(item["tau_literature"], item["ref_mjd_literature"], item["P_day"])
        item["tau_fraction_for_C"] = float(tau)
        item["alpha_ast_mas_for_C"] = float(alpha)
        out.append(item)
    return out


def truth_parameter_vector_for_c(prepared: List[Dict[str, float]]) -> List[float]:
    vec: List[float] = []
    for pl in prepared:
        vec.extend([
            float(pl["P_day"]),
            float(pl["e"]),
            float(pl["alpha_ast_mas_for_C"]),
            float(pl["tau_fraction_for_C"]),
            float(pl["omega_deg"]),
            float(pl["cosi"]),
            float(pl["Omega_deg"]),
        ])
    vec.append(float(SIGMA_JIT_AL_TRUE_MAS))
    return vec


# =============================================================================
# 07. SIMULATION AND OUTPUT
# =============================================================================

def read_geometry_dat(path: str, kind: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Reuse scan geometry and uncertainties, never reuse the old AL values."""
    mat = np.loadtxt(path, ndmin=2)
    start = int(round(mat[0, 0]))
    if kind == "AL":
        stop = start + int(round(mat[0, 1]))
        old_ref = mat[0, 2] + mat[0, 3]
    elif kind == "AL_IMG":
        stop = int(round(mat[0, 1]))
        old_ref = mat[0, 3] + mat[0, 4]
    else:
        raise ValueError("GEOMETRY_KIND must be AL or AL_IMG")
    if not (1 <= start < stop <= len(mat)) or mat.shape[1] < 11:
        raise ValueError("Invalid GLEAM AL geometry input")
    if abs(old_ref - get_t_ref_jd_tcb()) > 1e-8:
        raise ValueError(f"Existing reference epoch {old_ref} differs from the configured epoch")
    a = mat[start:stop]
    if not np.all(np.isfinite(a[:, :11])) or np.any(a[:, 2] <= 0):
        raise ValueError("Invalid AL geometry or errors")
    if not (np.allclose(np.sin(a[:,3]), a[:,4], atol=1e-7, rtol=0) and
            np.allclose(np.cos(a[:,3]), a[:,5], atol=1e-7, rtol=0)):
        raise ValueError("Inconsistent scan angles and sine/cosine columns")
    frame = pd.DataFrame(dict(target=TARGET_NAME, ra_rad=np.nan, dec_rad=np.nan,
        ObservationTimeAtGaia_UTC="", obs_time_tcb=a[:,0], ccd_row=a[:,9].astype(int),
        zetaFieldAngle_rad=np.nan, scanAngle_rad=a[:,3], parallaxFactorAlongScan=a[:,6],
        parallaxFactorAcrossScan=np.nan, fov_label=np.where(a[:,10]<0,"FovP","FovF"),
        fov_code=a[:,10].astype(int), synthetic_transit_id=a[:,8].astype(int),
        existing_sigma_al_mas=a[:,2], existing_outlier_flag=a[:,7].astype(int)))
    return frame.reset_index(drop=True), {"geometry_source":str(path), "sigma_source":"existing AL column 3"}


def simulate() -> None:
    rng = np.random.default_rng(int(RANDOM_SEED))

    t_ref = get_t_ref_jd_tcb()
    planets = prepared_planets(t_ref)

    if GEOMETRY_DAT:
        gost, matched_cols = read_geometry_dat(GEOMETRY_DAT, GEOMETRY_KIND)
    else:
        gost, matched_cols = read_gost_exact_columns(GOST_CSV)
    n_al = len(gost)
    if n_al <= 0:
        raise RuntimeError("GOST 文件没有有效观测点。")

    times = gost["obs_time_tcb"].to_numpy(dtype=float)
    scan_angle = gost["scanAngle_rad"].to_numpy(dtype=float)
    sin_psi = np.sin(scan_angle)
    cos_psi = np.cos(scan_angle)
    pal = gost["parallaxFactorAlongScan"].to_numpy(dtype=float)
    dt_yr = (times - t_ref) / 365.25

    dra_5p = float(STAR["dalpha0_star_mas"]) + float(STAR["pmra_star_masyr"]) * dt_yr
    ddec_5p = float(STAR["ddelta0_mas"]) + float(STAR["pmdec_masyr"]) * dt_yr

    dra_orb_total = np.zeros(n_al, dtype=float)
    ddec_orb_total = np.zeros(n_al, dtype=float)
    per_planet_debug: Dict[str, Dict[str, np.ndarray]] = {}

    for pl in planets:
        dra_list = []
        ddec_list = []
        for t in times:
            da, dd = planet_reflex_offsets_mas(
                float(t),
                t_ref,
                pl,
                float(pl["tau_fraction_for_C"]),
                float(pl["alpha_ast_mas_for_C"]),
            )
            dra_list.append(da)
            ddec_list.append(dd)
        dra_arr = np.asarray(dra_list, dtype=float)
        ddec_arr = np.asarray(ddec_list, dtype=float)
        dra_orb_total += dra_arr
        ddec_orb_total += ddec_arr
        name = str(pl.get("name", f"planet{len(per_planet_debug) + 1}"))
        per_planet_debug[name] = {"dra": dra_arr, "ddec": ddec_arr}

    al_5p_true = dra_5p * sin_psi + ddec_5p * cos_psi + float(STAR["parallax_mas"]) * pal
    al_orbit_true = dra_orb_total * sin_psi + ddec_orb_total * cos_psi
    al_true = al_5p_true + al_orbit_true

    if GEOMETRY_DAT:
        sigma_al = gost["existing_sigma_al_mas"].to_numpy(dtype=float)
        # Preserve the RNG sequence of the original GOST simulation when it draws
        # per-transit magnitudes before the measurement noise.
        if USE_FIG_A1_AL_ERROR and RANDOMIZE_G_MAG_PER_TRANSIT:
            g_mag_for_error_model = rng.normal(float(TARGET_G_MAG), float(G_MAG_TRANSIT_SCATTER), n_al)
        else:
            g_mag_for_error_model = np.full(n_al, float(TARGET_G_MAG))
        error_model_info = dict(mode="reuse_existing_sigma", source=str(GEOMETRY_DAT))
    else:
        sigma_al, g_mag_for_error_model, error_model_info = make_sigma_al_array(n_al, rng)
    noise = rng.normal(0.0, np.hypot(sigma_al, float(SIGMA_JIT_AL_TRUE_MAS)))
    outlier_flag = (gost["existing_outlier_flag"].to_numpy(dtype=int).copy()
                    if GEOMETRY_DAT else np.zeros(n_al, dtype=int))
    outlier_noise = np.zeros(n_al, dtype=float)

    if INJECT_OUTLIERS and float(OUTLIER_FRACTION) > 0.0:
        mask = rng.random(n_al) < float(OUTLIER_FRACTION)
        outlier_flag[mask] = 1
        outlier_noise[mask] = rng.normal(0.0, float(OUTLIER_SIGMA_MAS), size=int(mask.sum()))

    al_obs = al_true + noise + outlier_noise

    df_out = pd.DataFrame({
        "target_name": TARGET_NAME,
        "gost_target": gost["target"].to_numpy(),
        "synthetic_transit_id": gost["synthetic_transit_id"].to_numpy(),
        "ccd_row": gost["ccd_row"].to_numpy(dtype=int),
        "fov_label": gost["fov_label"].to_numpy(),
        "fov_code": gost["fov_code"].to_numpy(dtype=int),
        "obs_time_tcb": times,
        "obs_time_tcb_jyear": 2000.0 + (times - 2451545.0) / 365.25,
        "dt_yr_from_ref_epoch": dt_yr,
        "ObservationTimeAtGaia_UTC": gost["ObservationTimeAtGaia_UTC"].to_numpy(),
        "ra_rad_from_gost": gost["ra_rad"].to_numpy(dtype=float),
        "dec_rad_from_gost": gost["dec_rad"].to_numpy(dtype=float),
        "zetaFieldAngle_rad": gost["zetaFieldAngle_rad"].to_numpy(dtype=float),
        "scanAngle_rad": scan_angle,
        "scanAngle_deg": np.rad2deg(scan_angle),
        "sin_psi": sin_psi,
        "cos_psi": cos_psi,
        "parallaxFactorAlongScan": pal,
        "parallaxFactorAcrossScan": gost["parallaxFactorAcrossScan"].to_numpy(dtype=float),
        "centroid_pos_al_mas": al_obs,
        "centroid_pos_error_al_mas": sigma_al,
        "g_mag_for_al_error_model": g_mag_for_error_model,
        "outlier_flag": outlier_flag,
        "al_true_mas": al_true,
        "al_5p_true_mas": al_5p_true,
        "al_orbit_true_mas": al_orbit_true,
        "noise_mas": noise,
        "outlier_noise_mas": outlier_noise,
        "dalpha_5p_mas": dra_5p,
        "ddelta_5p_mas": ddec_5p,
        "dalpha_star_orbit_total_mas": dra_orb_total,
        "ddelta_orbit_total_mas": ddec_orb_total,
    })

    for name, comp in per_planet_debug.items():
        df_out[f"dalpha_star_orbit_{name}_mas"] = comp["dra"]
        df_out[f"ddelta_orbit_{name}_mas"] = comp["ddec"]

    if "ra_hms" in gost.columns:
        df_out["ra_hms_from_gost"] = gost["ra_hms"].to_numpy()
    if "dec_dms" in gost.columns:
        df_out["dec_dms_from_gost"] = gost["dec_dms"].to_numpy()

    ncol = 11
    mat = np.zeros((1 + n_al, ncol), dtype=float)
    t_ref_floor = math.floor(t_ref)
    t_ref_frac = t_ref - t_ref_floor

    mat[0, 0] = 1.0
    mat[0, 1] = float(n_al)
    mat[0, 2] = float(t_ref_floor)
    mat[0, 3] = float(t_ref_frac)

    for i in range(n_al):
        mat[1 + i, 0] = times[i]
        mat[1 + i, 1] = al_obs[i]
        mat[1 + i, 2] = sigma_al[i]
        mat[1 + i, 3] = scan_angle[i]
        mat[1 + i, 4] = sin_psi[i]
        mat[1 + i, 5] = cos_psi[i]
        mat[1 + i, 6] = pal[i]
        mat[1 + i, 7] = float(outlier_flag[i])
        mat[1 + i, 8] = float(gost.loc[i, "synthetic_transit_id"])
        mat[1 + i, 9] = float(gost.loc[i, "ccd_row"])
        mat[1 + i, 10] = float(gost.loc[i, "fov_code"])

    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    debug_csv_path = outdir / f"{TARGET_NAME}_gaia_al_raw_debug_j2016.csv"
    matrix_txt_path = outdir / f"{TARGET_NAME}_gaia_al_raw_matrix_j2016.txt"
    matrix_dat_path = outdir / f"{TARGET_NAME}_gaia_al_raw_matrix_j2016.dat"
    matrix_csv_path = outdir / f"{TARGET_NAME}_gaia_al_raw_matrix_j2016.csv"
    truth_path = outdir / f"{TARGET_NAME}_truth_j2016.json"

    # Write diagnostic columns separately from the numerical fitting matrices.
    df_out.to_csv(debug_csv_path, index=False, encoding="utf-8-sig")
    np.savetxt(matrix_txt_path, mat, fmt="%.18e")
    np.savetxt(matrix_dat_path, mat, fmt="%.18e")
    np.savetxt(matrix_csv_path, mat, fmt="%.18e", delimiter=",")

    joint_path = None
    if WRITE_JOINT_INPUT:
        # Original GRAVITY relative astrometry, with one detection per epoch.
        # Only the AL section is regenerated; IMG values and uncertainties are unchanged.
        img = np.asarray(IMG_ROWS, dtype=float)
        counts = [1] * len(img)
        ncol_joint = max(13, 5 + len(counts), img.shape[1], mat.shape[1])
        joint = np.zeros((1 + n_al + len(img), ncol_joint))
        joint[0, :5] = [1, 1+n_al, len(counts), t_ref_floor, t_ref_frac]
        joint[0, 5:5+len(counts)] = counts
        joint[1:1+n_al,:mat.shape[1]] = mat[1:]
        joint[1+n_al:,:img.shape[1]] = img
        joint_path = outdir / f"{TARGET_NAME}_AL_IMG_input.dat"
        np.savetxt(joint_path, joint, fmt="%.18e")
        print(f"Saved joint AL+IMG DAT  = {joint_path}")

    truth_vec = truth_parameter_vector_for_c(planets)
    truth = {
        "target_name": TARGET_NAME,
        "data_type": "raw local-plane along-scan astrometry for AL_user_logll.c",
        "reference_epoch_jyear_tcb": None if USE_CUSTOM_T_REF_JD_TCB else float(REF_EPOCH_JYEAR_TCB),
        "t_ref_jd_tcb": float(t_ref),
        "t_ref_row0_split": [float(t_ref_floor), float(t_ref_frac)],
        "N_al": int(n_al),
        "N_planet_in_simulator": int(len(planets)),
        "phase_parameter": str(PHASE_PARAMETER),
        "scale_parameter": str(SCALE_PARAMETER),
        "reference_mode": REFERENCE_MODE,
        "epoch_note": "AL times and reference epoch are TCB; literature/IMG numerical JD values retained where publication time scale is not specified (sub-minute approximation).",
        "joint_input_path": str(joint_path) if joint_path is not None else None,
        "star_parameters": STAR,
        "planet_parameters_user_input": PLANETS,
        "planet_parameters_for_C": planets,
        "sigma_jit_AL_true_mas": float(SIGMA_JIT_AL_TRUE_MAS),
        "parameter_vector_for_AL_user_logll": truth_vec,
        "parameter_order_for_AL_user_logll": [
            "P_day", "e", "alpha_ast_mas", "tau_fraction", "omega_rel_deg", "cosi", "Omega_deg",
            "... repeated for each planet ...",
            "sigma_jit_AL_mas",
        ],
        "al_error_model": error_model_info,
        "gost_column_mapping_used": matched_cols,
        "matrix_files": {
            "txt": str(matrix_txt_path),
            "dat": str(matrix_dat_path),
            "csv": str(matrix_csv_path),
        },
        "matrix_format": {
            "row0": ["AL_start_row", "N_al", "floor(t_ref_jd_tcb)", "fractional_t_ref_jd_tcb"],
            "data_row": [
                "obs_time_tcb",
                "centroid_pos_al_mas",
                "centroid_pos_error_al_mas",
                "scanAngle_rad",
                "sin_psi",
                "cos_psi",
                "parallaxFactorAlongScan",
                "outlier_flag",
                "synthetic_transit_id",
                "ccd_row",
                "fov_code",
            ],
        },
    }
    if WRITE_JOINT_INPUT:
        vjoint = []
        for pl in planets:
            vjoint.extend([pl["P_day"], pl["e"], pl["mass_mjup"], pl["tau_fraction_for_C"], pl["omega_deg"], pl["cosi"], pl["Omega_deg"]])
        vjoint.extend([STAR["parallax_mas"], SIGMA_JIT_AL_TRUE_MAS])
        truth["parameter_vector_for_AL_IMG_user_logll"] = vjoint
        truth["parameter_order_for_AL_IMG_user_logll"] = ["P_day,e,mass_mjup,tau_fraction,omega_rel_deg,cosi,Omega_deg (each companion in PLANETS order)", "plx_mas", "sigma_jit_AL_mas"]
        truth["literature_planets"] = LITERATURE_PLANETS
        truth["img_consistent_proxy_planets"] = IMG_CONSISTENT_PLANETS
        truth["img_proxy_note"] = "Fixed literature masses and stellar mass/parallax; orbital elements adjusted jointly per companion to match the six supplied GRAVITY rows with diagonal measurement errors and independent literature-scale Gaussian regularization. Not a published posterior sample or a new scientific orbit determination."
    with open(truth_path, "w", encoding="utf-8") as f:
        json.dump(truth, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Gaia-like raw AL simulation finished")
    print(f"target                  = {TARGET_NAME}")
    print(f"N_al                    = {n_al}")
    print(f"N_planet                = {len(planets)}")
    print(f"t_ref_jd_tcb            = {t_ref:.12f}")
    print(f"row0 t_ref split        = {t_ref_floor:.0f} + {t_ref_frac:.12f}")
    print(f"phase parameter         = {PHASE_PARAMETER}")
    print(f"scale parameter         = {SCALE_PARAMETER}")
    print(f"AL error model          = {error_model_info.get('mode')}")
    print(f"sigma_AL median/min/max = {np.median(sigma_al):.6f} / {np.min(sigma_al):.6f} / {np.max(sigma_al):.6f} mas")
    print("Truth parameter vector for AL_user_logll.c:")
    for idx, val in enumerate(truth_vec):
        print(f"  para{idx:02d} = {val:.16e}")
    print(f"Saved debug CSV         = {debug_csv_path}")
    print(f"Saved matrix TXT        = {matrix_txt_path}")
    print(f"Saved matrix DAT        = {matrix_dat_path}")
    print(f"Saved matrix CSV        = {matrix_csv_path}")
    print(f"Saved truth JSON        = {truth_path}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate target-specific Gaia-like AL input")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gost", help="GOST CSV path")
    group.add_argument("--geometry-dat", help="Existing target-specific GLEAM input.dat; reuse AL epochs, scan angles and sigma")
    parser.add_argument("--sigma-curve", help="Fig. A.1 AL uncertainty curve CSV")
    parser.add_argument("--output-dir", help="Output directory")
    parser.add_argument("--mode", choices=["literature", "img_consistent"], help="HD206893 only: literal literature elements or IMG-compatible proxy")
    args = parser.parse_args()
    if args.gost:
        GOST_CSV, GEOMETRY_DAT = args.gost, None
    if args.geometry_dat:
        GEOMETRY_DAT = args.geometry_dat
    if args.sigma_curve:
        GAIA_ALSIG_CSV = args.sigma_curve
    if args.output_dir:
        OUTPUT_DIR = args.output_dir
    if args.mode:
        if not WRITE_JOINT_INPUT and args.mode != "literature":
            parser.error("--mode img_consistent is only available for HD206893")
        REFERENCE_MODE = args.mode
    if WRITE_JOINT_INPUT:
        PLANETS = LITERATURE_PLANETS if REFERENCE_MODE == "literature" else IMG_CONSISTENT_PLANETS
        if not args.output_dir:
            OUTPUT_DIR += "_" + REFERENCE_MODE
    simulate()
