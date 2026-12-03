#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AST + IMG joint-fit diagnostic plotting script

Matched to the updated C likelihood:
  - two planets only
  - AST + IMG only
  - Mass mode only: para2/para9 are Mp in Mjup
  - fitted stellar astrometric parameters:
        dra0_star_mas, ddec0_mas, pmra_star_masyr, pmdec_masyr, plx_mas
  - omega parameters are planet/companion relative-to-star arguments of periastron

Input row0 format expected by the current C likelihood:
  col0 = AST_start_row
  col1 = IMG_start_row
  col2 = N_img_epoch
  col3 = ep1a = floor(t_ref_jd)
  col4 = ep1b = t_ref_jd - ep1a
  col5 = ra00_rad
  col6 = dec00_rad
  col7 = use_aberration_model
  col8... = Mi for each IMG epoch, Mi = 0/1/2

AST rows:
  tJD, dalpha*_obs_rad, ddelta_obs_rad, sigma_dalpha*_mas, sigma_ddelta_mas,
  pob_x, pob_y, pob_z, vob_x, vob_y, vob_z, ...

IMG rows:
  tJD, dalpha*_mas, ddelta_mas, sigma_dalpha*_mas, sigma_ddelta_mas, ...

Note on astrometric propagation:
  The C likelihood uses SOFA iauPmsafe. This plotting script uses a lightweight
  linear proper-motion propagation plus the same parallax-vector and optional
  first-order aberration terms. It is intended for diagnostic plotting and should
  be very close for small local offsets, but the C likelihood remains the source
  of truth for final log-likelihood values.
"""

import glob
import math
import os
import re
from typing import Dict, Iterable, Tuple

import numpy as np

# ===== matplotlib backend fix (no GUI needed) =====
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# =========================
# User settings
# =========================
INPUT_FILE = "input.dat"
INPUT_INI = "input.ini"

# Recommended:
#   - If beta=1 is written to one known chain, use that chain for posterior plots.
#   - If you only want the global best row for diagnostics, chain*.dat is acceptable.
# After the suggested reordered Beta_Values, beta=1 is usually chain0.dat.
CHAIN_GLOB = "chains/chain7.dat"

OUT_FIG = "1img_relative_orbits_large.png"
OUT_PARAM_TXT = "1ast_img_joint_bestfit_mass5p.txt"

# Chain-processing settings
NPAR = 19
BURNIN_FRAC = 0.9
THIN = 1
STAT_MODE = "loglike"          # your chain convention: column -3 is log-likelihood
PLOT_PARAM_SOURCE = "bestfit"  # "bestfit" or "median"
N_SAMPLES_ORBIT = 2000

# IMG diagnostic threshold: d^2 = (dx/sx)^2 + (dy/sy)^2
LIKELY_THRESH = 9.0

# Plot controls
PLOT_AST_TIME_SERIES = True
OUT_FIG_TIMESERIES = "2ast_planet_skyplane_with_OC_wide.png"

# -------------------------
# Constants
# -------------------------
G_SI = 6.67430e-11
MSUN_KG = 1.988409870e30
MJUP_KG = 1.8981246e27
AU_M = 149597870700.0
C_KMS = 299792.458
DAY_TO_YEAR = 1.0 / 365.25
DAS2R = np.deg2rad(1.0 / 3600.0)
MAS_TO_RAD = 1.0e-3 * DAS2R
RAD_TO_MAS = 1.0 / MAS_TO_RAD
TWOPI = 2.0 * np.pi

PARAM_NAMES = [
    "P1_days", "e1", "Mp1_Mjup", "tau1_frac", "omega1_planet_deg", "cosi1", "Omega1_deg",
    "P2_days", "e2", "Mp2_Mjup", "tau2_frac", "omega2_planet_deg", "cosi2", "Omega2_deg",
    "dra0_star_mas", "ddec0_mas", "pmra_star_masyr", "pmdec_masyr", "plx_mas",
]


# -------------------------
# INI / data IO helpers
# -------------------------
def read_input_ini_values(path: str) -> Dict[str, str]:
    """Read simple 'key: value' pairs. Inline comments after # are ignored."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find input ini file: {path}")

    out: Dict[str, str] = {}
    key_re = re.compile(r"^\s*([^:#]+?)\s*:\s*(.*?)\s*$")
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            m = key_re.match(line)
            if not m:
                continue
            key = m.group(1).strip()
            val = m.group(2).strip()
            out[key] = val
    return out


def ini_float(ini: Dict[str, str], key: str, default=None) -> float:
    if key not in ini:
        if default is None:
            raise KeyError(f"Required key '{key}' not found in {INPUT_INI}")
        return float(default)
    return float(ini[key].split(",")[0].strip())


def ini_int(ini: Dict[str, str], key: str, default=None) -> int:
    if key not in ini:
        if default is None:
            raise KeyError(f"Required key '{key}' not found in {INPUT_INI}")
        return int(default)
    return int(float(ini[key].split(",")[0].strip()))


def read_table_whitespace(path: str) -> np.ndarray:
    rows = []
    maxlen = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if (not s) or s.startswith("#"):
                continue
            vals = [float(x) for x in s.split()]
            maxlen = max(maxlen, len(vals))
            rows.append(vals)

    if not rows:
        raise ValueError(f"No numeric rows found in {path}")

    arr = np.zeros((len(rows), maxlen), dtype=float)
    for i, r in enumerate(rows):
        arr[i, :len(r)] = r
    return arr


def load_chain_samples(chain_glob: str, npar: int = 19):
    """
    Assume each chain row is:
      [p0, ..., pN-1, stat, total_step, accepted_step]
    where stat is the 3rd column from the end.
    """
    files = sorted(glob.glob(chain_glob))
    if not files:
        raise FileNotFoundError(f"No chain files matched: {chain_glob}")

    all_data = []
    all_labels = []
    for path in files:
        data = np.loadtxt(path)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.shape[1] < npar + 3:
            raise ValueError(
                f"Chain file {path} has only {data.shape[1]} cols, need at least {npar + 3}. "
                f"This usually means the plotting script parameter count does not match "
                f"the current AST+IMG chain layout."
            )
        all_data.append(data)
        all_labels += [path] * len(data)

    data = np.vstack(all_data)
    all_labels = np.asarray(all_labels, dtype=object)

    print(f"[INFO] Loaded {len(files)} chain file(s)")
    for f in files:
        print(f"       {f}")
    print(f"[INFO] Total chain rows before burn-in: {len(data)}")

    params_all = data[:, :npar]
    stat_all = data[:, -3]
    step_all = data[:, -2]
    accept_all = data[:, -1]

    iburn = int(len(data) * BURNIN_FRAC)
    if iburn >= len(data):
        raise ValueError("Burn-in fraction too large; no samples left.")

    params = params_all[iburn::THIN]
    stat = stat_all[iburn::THIN]
    step = step_all[iburn::THIN]
    accept = accept_all[iburn::THIN]
    labels = all_labels[iburn::THIN]

    print(f"[INFO] Burn-in removed: first {iburn} stacked rows")
    print(f"[INFO] Samples after burn-in/thinning: {len(params)}")

    valid = np.all(np.isfinite(params), axis=1) & np.isfinite(stat)
    n_invalid = int(np.sum(~valid))
    if n_invalid > 0:
        print(f"[INFO] Found {n_invalid} invalid rows, removed.")

    params = params[valid]
    stat = stat[valid]
    step = step[valid]
    accept = accept[valid]
    labels = labels[valid]

    if len(params) == 0:
        raise ValueError("No valid samples left after filtering.")

    mode = STAT_MODE.lower()
    if mode == "loglike":
        ibest = int(np.argmax(stat))
        stat_name = "loglike"
        better_text = "maximum"
    elif mode == "chi2":
        ibest = int(np.argmin(stat))
        stat_name = "chi2"
        better_text = "minimum"
    else:
        raise ValueError("STAT_MODE must be 'loglike' or 'chi2'")

    best_fit = params[ibest]
    best_stat = float(stat[ibest])
    best_chain_file = str(labels[ibest])

    p16 = np.percentile(params, 16, axis=0)
    p50 = np.percentile(params, 50, axis=0)
    p84 = np.percentile(params, 84, axis=0)

    # This final acceptance rate is meaningful mainly when one file is loaded.
    final_accept_rate = np.nan
    if len(step_all) > 0 and step_all[-1] != 0:
        final_accept_rate = accept_all[-1] / step_all[-1]

    print(f"[INFO] Best-fit chosen by {better_text} {stat_name}: {best_stat:.10g}")
    print(f"[INFO] Best-fit came from: {best_chain_file}")
    print(f"[INFO] Approx final acceptance rate of last loaded file: {final_accept_rate:.6f}")

    return {
        "best_fit": best_fit,
        "best_stat": best_stat,
        "best_chain_file": best_chain_file,
        "median": p50,
        "p16": p16,
        "p84": p84,
        "params": params,
        "stat": stat,
        "step": step,
        "accept": accept,
        "accept_rate": final_accept_rate,
    }


# -------------------------
# Geometry / math helpers
# -------------------------
def wrap_to_2pi(x):
    return np.mod(x, TWOPI)


def anpm(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def normalize_vec3(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.where(n > 0.0, n, 1.0)
    return v / n


def s2c(ra, dec):
    cdec = np.cos(dec)
    return np.stack([
        cdec * np.cos(ra),
        cdec * np.sin(ra),
        np.sin(dec),
    ], axis=-1)


def c2s(vec):
    vec = normalize_vec3(vec)
    x = vec[..., 0]
    y = vec[..., 1]
    z = vec[..., 2]
    ra = np.arctan2(y, x)
    dec = np.arctan2(z, np.sqrt(np.maximum(0.0, x * x + y * y)))
    return ra, dec


def apply_first_order_aberration(p_xyz, v_xyz_kms):
    p_xyz = np.asarray(p_xyz, dtype=float)
    v_xyz_kms = np.asarray(v_xyz_kms, dtype=float)
    beta = v_xyz_kms / C_KMS
    pdotb = np.sum(p_xyz * beta, axis=-1, keepdims=True)
    q = p_xyz + beta - pdotb * p_xyz
    return normalize_vec3(q)


# -------------------------
# Orbit helpers
# -------------------------
def kepler_E(M, e, tol=1e-12, itmax=100):
    M = wrap_to_2pi(M)
    E = np.where(e < 0.8, M, np.pi * np.ones_like(M))
    for _ in range(itmax):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = -f / fp
        E = E + dE
        if np.max(np.abs(dE)) < tol:
            break
    return E


def mean_anomaly_from_tau(t_jd, t_ref, P_days, tau_frac):
    tau_frac = tau_frac - np.floor(tau_frac)
    M_ref = TWOPI * tau_frac
    return wrap_to_2pi(M_ref + TWOPI * (np.asarray(t_jd) - t_ref) / P_days)


def orbit_xy_from_tau(t_jd, t_ref, P_days, e, tau_frac):
    M = mean_anomaly_from_tau(t_jd, t_ref, P_days, tau_frac)
    E = kepler_E(M, e)
    X = np.cos(E) - e
    Y = np.sqrt(np.maximum(0.0, 1.0 - e * e)) * np.sin(E)
    return X, Y


def period_to_a_rel_AU(P_days, Mstar_Msun, Mp_Mjup):
    P_sec = P_days * 86400.0
    Mtot = Mstar_Msun * MSUN_KG + Mp_Mjup * MJUP_KG
    a_m = (G_SI * Mtot * (P_sec / TWOPI) ** 2) ** (1.0 / 3.0)
    return a_m / AU_M


def thiele_innes(alpha_mas, omega_rad, Omega_rad, cosi):
    cO, sO = np.cos(Omega_rad), np.sin(Omega_rad)
    cw, sw = np.cos(omega_rad), np.sin(omega_rad)
    A = alpha_mas * (cw * cO - sw * sO * cosi)
    B = alpha_mas * (cw * sO + sw * cO * cosi)
    F = alpha_mas * (-sw * cO - cw * sO * cosi)
    G = alpha_mas * (-sw * sO + cw * cO * cosi)
    return A, B, F, G


def relative_orbit_xy_mas_from_tau(
    t_jd, t_ref, P_days, e, tau_frac,
    omega_planet_deg, cosi, Omega_deg, plx_mas, Mstar_Msun, Mp_Mjup,
):
    """Planet/companion relative-to-star orbit in mas; omega is planet-relative convention."""
    omega = np.deg2rad(omega_planet_deg)
    Omega = np.deg2rad(Omega_deg)
    a_rel_AU = period_to_a_rel_AU(P_days, Mstar_Msun, Mp_Mjup)
    alpha_rel_mas = a_rel_AU * plx_mas
    A, B, F, G = thiele_innes(alpha_rel_mas, omega, Omega, cosi)
    X, Y = orbit_xy_from_tau(t_jd, t_ref, P_days, e, tau_frac)
    da = B * X + G * Y
    dd = A * X + F * Y
    return da, dd


def stellar_reflex_xy_mas_from_tau(
    t_jd, t_ref, P_days, e, tau_frac,
    omega_planet_deg, cosi, Omega_deg, plx_mas, Mstar_Msun, Mp_Mjup,
):
    """
    Stellar reflex orbit in mas.

    Since input omega is the planet-relative omega, the stellar reflex is exactly
    the negative mass-ratio-scaled relative orbit. This is equivalent to using
    omega_reflex = omega_planet + 180 deg with a positive stellar semimajor axis.
    """
    da_rel, dd_rel = relative_orbit_xy_mas_from_tau(
        t_jd, t_ref, P_days, e, tau_frac,
        omega_planet_deg, cosi, Omega_deg, plx_mas, Mstar_Msun, Mp_Mjup,
    )
    Mstar_kg = Mstar_Msun * MSUN_KG
    Mp_kg = Mp_Mjup * MJUP_KG
    q = Mp_kg / (Mstar_kg + Mp_kg)
    return -q * da_rel, -q * dd_rel


# -------------------------
# AST model helpers
# -------------------------
def propagate_simple_pm(ra0, dec0, dt_year, pmra_muastar_masyr, pmdec_masyr):
    """Linear PM propagation. pmra_muastar_masyr is mu_alpha* in mas/yr."""
    pm_ra = pmra_muastar_masyr * MAS_TO_RAD
    pm_dec = pmdec_masyr * MAS_TO_RAD
    cdec = np.cos(dec0)
    if abs(cdec) < 1e-12:
        raise ValueError("cos(dec0) too small when converting mu_alpha* to dRA/dt")
    pm_ra = pm_ra / cdec
    ra_pm = ra0 + pm_ra * dt_year
    dec_pm = dec0 + pm_dec * dt_year
    return ra_pm, dec_pm


def astrometry_model_rad(
    t_jd, pob_xyz_au, vob_xyz_kms,
    t_ref, ra00_rad, dec00_rad,
    use_aberration, Mstar_Msun,
    dra0_star_mas, ddec0_mas, pmra_star_masyr, pmdec_masyr, plx_mas,
    planet_terms: Iterable[Tuple[float, float, float, float, float, float, float]],
):
    """
    Return model (dalpha*, ddelta) in rad relative to row0 (ra00, dec00).

    planet_terms entries:
      (P_days, e, Mp_Mjup, tau_frac, omega_planet_deg, cosi, Omega_deg)
    """
    t_jd = np.asarray(t_jd, dtype=float)
    pob_xyz_au = np.asarray(pob_xyz_au, dtype=float)
    vob_xyz_kms = np.asarray(vob_xyz_kms, dtype=float)

    # Fitted stellar position at t_ref. dra0 is delta-alpha-star, so convert to delta-alpha.
    cdec00 = np.cos(dec00_rad)
    if abs(cdec00) < 1e-12:
        raise ValueError("cos(dec00) too small when applying dra0_star_mas")
    ra0_fit = ra00_rad + (dra0_star_mas * MAS_TO_RAD) / cdec00
    dec0_fit = dec00_rad + ddec0_mas * MAS_TO_RAD

    dt_yr = (t_jd - t_ref) * DAY_TO_YEAR
    ra_pm, dec_pm = propagate_simple_pm(ra0_fit, dec0_fit, dt_yr, pmra_star_masyr, pmdec_masyr)

    da_planet_mas = np.zeros_like(t_jd, dtype=float)
    dd_planet_mas = np.zeros_like(t_jd, dtype=float)

    for (P_days, e, Mp_Mjup, tau_frac, omega_deg, cosi, Omega_deg) in planet_terms:
        da_i, dd_i = stellar_reflex_xy_mas_from_tau(
            t_jd, t_ref, P_days, e, tau_frac,
            omega_deg, cosi, Omega_deg, plx_mas, Mstar_Msun, Mp_Mjup,
        )
        da_planet_mas += da_i
        dd_planet_mas += dd_i

    cdec_pm = np.cos(dec_pm)
    cdec_pm = np.where(
        np.abs(cdec_pm) < 1e-12,
        np.where(cdec_pm >= 0.0, 1e-12, -1e-12),
        cdec_pm,
    )

    # Add stellar reflex offset: delta-alpha-star -> delta-alpha.
    ra_pm_pl = ra_pm + (da_planet_mas * MAS_TO_RAD) / cdec_pm
    dec_pm_pl = dec_pm + dd_planet_mas * MAS_TO_RAD

    p_pm_pl = s2c(ra_pm_pl, dec_pm_pl)

    # Parallax vector term, matching the C sign convention.
    plx_rad = plx_mas * MAS_TO_RAD
    p_all = np.empty_like(p_pm_pl)
    p_all[:, 0] = p_pm_pl[:, 0] - plx_rad * pob_xyz_au[:, 0]
    p_all[:, 1] = p_pm_pl[:, 1] - plx_rad * pob_xyz_au[:, 1]
    p_all[:, 2] = p_pm_pl[:, 2] - plx_rad * pob_xyz_au[:, 2]
    p_all = normalize_vec3(p_all)

    if use_aberration:
        vnorm = np.linalg.norm(vob_xyz_kms, axis=1)
        idx = np.isfinite(vnorm) & (vnorm > 0.0)
        if np.any(idx):
            p_all[idx] = apply_first_order_aberration(p_all[idx], vob_xyz_kms[idx])

    ra_final, dec_final = c2s(p_all)
    dRA = anpm(ra_final - ra00_rad)
    da_model = dRA * np.cos(dec_final)
    dd_model = dec_final - dec00_rad
    return da_model, dd_model


def main():
    # -------------------------
    # Read input.ini
    # -------------------------
    ini = read_input_ini_values(INPUT_INI)
    mstar_msun = ini_float(ini, "Mstar_Msun")
    rv_sys_kms = ini_float(ini, "rv_sys_kms", default=0.0)

    # The current row0 no longer stores NPLANET.  Infer it from input.ini::N_parm.
    # For AST+IMG mass+5p, the parameter count is 7*NPLANET + 5.
    npar_ini = ini_int(ini, "N_parm", default=NPAR)
    if (npar_ini - 5) % 7 != 0 or npar_ini < 12:
        raise ValueError(
            f"For the current AST+IMG mass+5p layout, N_parm must be 7*NPLANET+5. "
            f"Got N_parm={npar_ini}."
        )
    NPLANET = (npar_ini - 5) // 7

    if npar_ini != NPAR:
        print(f"[WARNING] input.ini says N_parm={npar_ini}, but this script expects {NPAR}.")
        print("          This plotting template is written for the two-companion 19-parameter AST+IMG run.")

    # -------------------------
    # Parse input.dat
    # -------------------------
    arr = read_table_whitespace(INPUT_FILE)
    info = arr[0]

    AST_start = int(round(info[0]))
    IMG_start = int(round(info[1]))
    N_epoch = int(round(info[2]))
    if N_epoch < 0:
        raise ValueError(f"N_img_epoch must be non-negative, got {N_epoch}")
    if len(info) < 8 + N_epoch:
        raise ValueError(
            f"row0 does not contain enough Mi entries: expected {N_epoch} values "
            f"starting at col8, but row0 has only {len(info)} columns."
        )

    ep1a = info[3]
    ep1b = info[4]
    ra00 = info[5]
    dec00 = info[6]
    use_aberration_model = int(round(info[7]))
    Mi = [int(round(info[8 + i])) for i in range(N_epoch)]
    if any((m < 0 or m > NPLANET) for m in Mi):
        raise ValueError(f"Each Mi must be between 0 and NPLANET={NPLANET}, got {Mi}")

    t_ref = ep1a + ep1b

    if AST_start < 1:
        AST_start = 1
    if IMG_start < AST_start:
        raise ValueError("IMG_start must be >= AST_start")

    ast = arr[AST_start:IMG_start, :] if IMG_start > AST_start else np.zeros((0, arr.shape[1]), dtype=float)
    N_ast = len(ast)
    if N_ast > 0:
        t_ast = ast[:, 0]
        da_ast_obs_rad = ast[:, 1]
        dd_ast_obs_rad = ast[:, 2]
        da_ast_obs_mas = da_ast_obs_rad * RAD_TO_MAS
        dd_ast_obs_mas = dd_ast_obs_rad * RAD_TO_MAS
        sda_ast_mas = np.where(ast[:, 3] > 0, ast[:, 3], 1e-12)
        sdd_ast_mas = np.where(ast[:, 4] > 0, ast[:, 4], 1e-12)
        pob_ast = ast[:, 5:8]
        vob_ast = ast[:, 8:11]
    else:
        t_ast = np.array([])
        da_ast_obs_rad = np.array([])
        dd_ast_obs_rad = np.array([])
        da_ast_obs_mas = np.array([])
        dd_ast_obs_mas = np.array([])
        sda_ast_mas = np.array([])
        sdd_ast_mas = np.array([])
        pob_ast = np.zeros((0, 3))
        vob_ast = np.zeros((0, 3))

    img = arr[IMG_start:, :5]
    N_img_total = len(img)
    if sum(Mi) != N_img_total:
        raise ValueError(f"sum(Mi)={sum(Mi)} != IMG_rows={N_img_total}. Check row0 Mi values.")

    epoch_start_idx = np.zeros(N_epoch, dtype=int)
    for i in range(1, N_epoch):
        epoch_start_idx[i] = epoch_start_idx[i - 1] + Mi[i - 1]

    if N_img_total > 0:
        t_img = img[:, 0]
        da_img = img[:, 1]
        dd_img = img[:, 2]
        sda_img = np.where(img[:, 3] > 0, img[:, 3], 1e-12)
        sdd_img = np.where(img[:, 4] > 0, img[:, 4], 1e-12)
    else:
        t_img = np.array([])
        da_img = np.array([])
        dd_img = np.array([])
        sda_img = np.array([])
        sdd_img = np.array([])

    print("[INFO] Parsed info row:")
    print(f"       AST_start              = {AST_start}")
    print(f"       IMG_start              = {IMG_start}")
    print(f"       N_epoch                = {N_epoch}")
    print(f"       t_ref_jd               = {t_ref:.12f}")
    print(f"       ra00_rad               = {ra00:.12e}")
    print(f"       dec00_rad              = {dec00:.12e}")
    print(f"       use_aberration_model   = {use_aberration_model}")
    print(f"       Mi                     = {Mi}")
    print(f"[INFO] N_ast rows = {N_ast}")
    print(f"[INFO] N_img rows = {N_img_total}")
    print(f"[INFO] input.ini: Mstar_Msun={mstar_msun:.12g}, rv_sys_kms={rv_sys_kms:.12g}")

    # -------------------------
    # Load chain solution
    # -------------------------
    chain_res = load_chain_samples(CHAIN_GLOB, npar=NPAR)

    best_fit = chain_res["best_fit"]
    median_fit = chain_res["median"]
    p16 = chain_res["p16"]
    p84 = chain_res["p84"]

    if PLOT_PARAM_SOURCE.lower() == "bestfit":
        p = best_fit
        fit_label = "best-fit"
    elif PLOT_PARAM_SOURCE.lower() == "median":
        p = median_fit
        fit_label = "posterior median"
    else:
        raise ValueError("PLOT_PARAM_SOURCE must be 'bestfit' or 'median'")

    # Parameter unpacking: 19-param Mass+5p model
    P1, e1, Mp1, tau1, w1, cosi1, Om1 = p[0:7]
    P2, e2, Mp2, tau2, w2, cosi2, Om2 = p[7:14]
    dra0_star_mas, ddec0_mas, pmra_star_masyr, pmdec_masyr, plx_mas = p[14:19]

    planet1 = (P1, e1, Mp1, tau1, w1, cosi1, Om1)
    planet2 = (P2, e2, Mp2, tau2, w2, cosi2, Om2)

    # -------------------------
    # Model curves / epoch values
    # -------------------------
    t_orb1 = t_ref + np.linspace(0.0, max(P1, 1e-12), N_SAMPLES_ORBIT)
    t_orb2 = t_ref + np.linspace(0.0, max(P2, 1e-12), N_SAMPLES_ORBIT)

    da1_orb, dd1_orb = relative_orbit_xy_mas_from_tau(
        t_orb1, t_ref, P1, e1, tau1, w1, cosi1, Om1, plx_mas, mstar_msun, Mp1,
    )
    da2_orb, dd2_orb = relative_orbit_xy_mas_from_tau(
        t_orb2, t_ref, P2, e2, tau2, w2, cosi2, Om2, plx_mas, mstar_msun, Mp2,
    )

    da1_star_orb, dd1_star_orb = stellar_reflex_xy_mas_from_tau(
        t_orb1, t_ref, P1, e1, tau1, w1, cosi1, Om1, plx_mas, mstar_msun, Mp1,
    )
    da2_star_orb, dd2_star_orb = stellar_reflex_xy_mas_from_tau(
        t_orb2, t_ref, P2, e2, tau2, w2, cosi2, Om2, plx_mas, mstar_msun, Mp2,
    )

    if N_img_total > 0:
        da1_det, dd1_det = relative_orbit_xy_mas_from_tau(
            t_img, t_ref, P1, e1, tau1, w1, cosi1, Om1, plx_mas, mstar_msun, Mp1,
        )
        da2_det, dd2_det = relative_orbit_xy_mas_from_tau(
            t_img, t_ref, P2, e2, tau2, w2, cosi2, Om2, plx_mas, mstar_msun, Mp2,
        )
        d2_1 = ((da_img - da1_det) / sda_img) ** 2 + ((dd_img - dd1_det) / sdd_img) ** 2
        d2_2 = ((da_img - da2_det) / sda_img) ** 2 + ((dd_img - dd2_det) / sdd_img) ** 2
        d2_min = np.minimum(d2_1, d2_2)
        likely = d2_min < LIKELY_THRESH
    else:
        da1_det = dd1_det = da2_det = dd2_det = np.array([])
        d2_1 = d2_2 = d2_min = np.array([])
        likely = np.array([], dtype=bool)

    # Best per-epoch assignment diagnostics
    best_idx = []
    epoch_assignments = []
    for ie in range(N_epoch):
        m = Mi[ie]
        if m <= 0:
            best_idx.append(None)
            epoch_assignments.append((ie, None, None, None))
            continue

        k0 = int(epoch_start_idx[ie])
        if m == 1:
            idx = k0
            assign = 1 if d2_1[idx] <= d2_2[idx] else 2
            best_idx.append(idx)
            epoch_assignments.append((ie, 1, idx, assign))
        elif m == 2:
            iA, iB = k0, k0 + 1
            L12 = ((da_img[iA] - da1_det[iA]) / sda_img[iA]) ** 2 + ((dd_img[iA] - dd1_det[iA]) / sdd_img[iA]) ** 2 \
                + ((da_img[iB] - da2_det[iB]) / sda_img[iB]) ** 2 + ((dd_img[iB] - dd2_det[iB]) / sdd_img[iB]) ** 2
            L21 = ((da_img[iA] - da2_det[iA]) / sda_img[iA]) ** 2 + ((dd_img[iA] - dd2_det[iA]) / sdd_img[iA]) ** 2 \
                + ((da_img[iB] - da1_det[iB]) / sda_img[iB]) ** 2 + ((dd_img[iB] - dd1_det[iB]) / sdd_img[iB]) ** 2
            perm = "A->1,B->2" if L12 <= L21 else "A->2,B->1"
            best_idx.append(iA)
            epoch_assignments.append((ie, 2, (iA, iB), perm))
        else:
            raise ValueError("Each IMG epoch must have 0, 1, or 2 detections")

    best_idx_flat = np.array(
        [i for i in best_idx if isinstance(i, (int, np.integer))], dtype=int,
    ) if len(best_idx) else np.array([], dtype=int)

    # -------------------------
    # AST model / residual decomposition
    # -------------------------
    if N_ast > 0:
        model_kwargs = dict(
            t_ref=t_ref,
            ra00_rad=ra00,
            dec00_rad=dec00,
            use_aberration=bool(use_aberration_model),
            Mstar_Msun=mstar_msun,
            dra0_star_mas=dra0_star_mas,
            ddec0_mas=ddec0_mas,
            pmra_star_masyr=pmra_star_masyr,
            pmdec_masyr=pmdec_masyr,
            plx_mas=plx_mas,
        )
        base_da_rad, base_dd_rad = astrometry_model_rad(
            t_ast, pob_ast, vob_ast, planet_terms=[], **model_kwargs,
        )
        p1_only_da_rad, p1_only_dd_rad = astrometry_model_rad(
            t_ast, pob_ast, vob_ast, planet_terms=[planet1], **model_kwargs,
        )
        p2_only_da_rad, p2_only_dd_rad = astrometry_model_rad(
            t_ast, pob_ast, vob_ast, planet_terms=[planet2], **model_kwargs,
        )
        both_da_rad, both_dd_rad = astrometry_model_rad(
            t_ast, pob_ast, vob_ast, planet_terms=[planet1, planet2], **model_kwargs,
        )

        base_da_mas = base_da_rad * RAD_TO_MAS
        base_dd_mas = base_dd_rad * RAD_TO_MAS
        p1_only_da_mas = p1_only_da_rad * RAD_TO_MAS
        p1_only_dd_mas = p1_only_dd_rad * RAD_TO_MAS
        p2_only_da_mas = p2_only_da_rad * RAD_TO_MAS
        p2_only_dd_mas = p2_only_dd_rad * RAD_TO_MAS
        both_da_mas = both_da_rad * RAD_TO_MAS
        both_dd_mas = both_dd_rad * RAD_TO_MAS

        sig1_da_mas = p1_only_da_mas - base_da_mas
        sig1_dd_mas = p1_only_dd_mas - base_dd_mas
        sig2_da_mas = p2_only_da_mas - base_da_mas
        sig2_dd_mas = p2_only_dd_mas - base_dd_mas

        ast_resid_both_da = da_ast_obs_mas - both_da_mas
        ast_resid_both_dd = dd_ast_obs_mas - both_dd_mas

        # Isolated single-planet residuals: observed minus the other planet's full model.
        ast_resid_p1_da = da_ast_obs_mas - p2_only_da_mas
        ast_resid_p1_dd = dd_ast_obs_mas - p2_only_dd_mas
        ast_resid_p2_da = da_ast_obs_mas - p1_only_da_mas
        ast_resid_p2_dd = dd_ast_obs_mas - p1_only_dd_mas

        chi2_ast = float(np.sum(((ast_resid_both_da / sda_ast_mas) ** 2) + ((ast_resid_both_dd / sdd_ast_mas) ** 2)))
        rms_ast_da = float(np.sqrt(np.mean(ast_resid_both_da ** 2)))
        rms_ast_dd = float(np.sqrt(np.mean(ast_resid_both_dd ** 2)))
    else:
        base_da_mas = base_dd_mas = np.array([])
        p1_only_da_mas = p1_only_dd_mas = np.array([])
        p2_only_da_mas = p2_only_dd_mas = np.array([])
        both_da_mas = both_dd_mas = np.array([])
        sig1_da_mas = sig1_dd_mas = np.array([])
        sig2_da_mas = sig2_dd_mas = np.array([])
        ast_resid_both_da = ast_resid_both_dd = np.array([])
        ast_resid_p1_da = ast_resid_p1_dd = np.array([])
        ast_resid_p2_da = ast_resid_p2_dd = np.array([])
        chi2_ast = np.nan
        rms_ast_da = np.nan
        rms_ast_dd = np.nan

    # -------------------------
    # Plot 1: IMG relative orbit only, large paper-style figure
    # -------------------------
    plt.rcParams.update({
        "font.size": 22,
        "axes.labelsize": 24,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 17,
        "axes.linewidth": 1.7,
        "xtick.major.width": 1.6,
        "ytick.major.width": 1.6,
        "xtick.major.size": 6.0,
        "ytick.major.size": 6.0,
    })

    fig, ax = plt.subplots(figsize=(10.6, 10.0))
    ax.plot(da1_orb, dd1_orb, '--', lw=3.2, label=f"Planet b {fit_label} relative orbit")
    ax.plot(da2_orb, dd2_orb, '-',  lw=3.2, label=f"Planet c {fit_label} relative orbit")
    if N_img_total > 0:
        ax.errorbar(
            da_img, dd_img,
            xerr=sda_img, yerr=sdd_img,
            fmt='o', ms=7.0, capsize=3.8, capthick=1.7,
            elinewidth=1.7, markeredgewidth=1.2, alpha=0.92,
            label="IMG detections",
        )
        if len(best_idx_flat) > 0:
            ax.scatter(
                da_img[best_idx_flat], dd_img[best_idx_flat],
                facecolors='none', edgecolors='k', s=175, linewidths=2.4,
                label="Per-epoch chosen point", zorder=5,
            )
    ax.scatter([0.0], [0.0], marker='+', s=310, linewidths=2.4, label="Star", zorder=6)
    ax.set_xlabel(r"relative $\Delta\alpha^\ast$ (mas, East +)")
    ax.set_ylabel(r"relative $\Delta\delta$ (mas, North +)")
    ax.grid(True, alpha=0.25, lw=1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-400, 500) 
    ax.legend(loc="best", frameon=False, fancybox=True, framealpha=0.92,
              borderpad=0.6, labelspacing=0.45, handlelength=2.2)
    for spine in ax.spines.values():
        spine.set_linewidth(1.7)
    fig.subplots_adjust(left=0.095, right=0.992, top=0.992, bottom=0.095)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_FIG}")

    # -------------------------
    # Plot 2: wide 2x2 figure: P1/P2 sky-plane signal + corresponding O-C
    # -------------------------
    if PLOT_AST_TIME_SERIES and N_ast > 0:
        # Isolated planet O-C definitions:
        #   P1 O-C = [obs - (5p + planet 2)] - planet 1 model
        #   P2 O-C = [obs - (5p + planet 1)] - planet 2 model
        p1_oc_da = ast_resid_p1_da - sig1_da_mas
        p1_oc_dd = ast_resid_p1_dd - sig1_dd_mas
        p2_oc_da = ast_resid_p2_da - sig2_da_mas
        p2_oc_dd = ast_resid_p2_dd - sig2_dd_mas

        ast_order = np.argsort(t_ast)

        plt.rcParams.update({
            "font.size": 20,
            "axes.labelsize": 22,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 16,
            "axes.linewidth": 1.6,
            "xtick.major.width": 1.5,
            "ytick.major.width": 1.5,
            "xtick.major.size": 5.5,
            "ytick.major.size": 5.5,
        })

        fig2 = plt.figure(figsize=(20.0, 10.0))
        gs2 = fig2.add_gridspec(
            2, 2,
            height_ratios=[2.65, 1.08],
            wspace=0.19,
            hspace=0.3,
        )
        ax_p1_sky = fig2.add_subplot(gs2[0, 0])
        ax_p2_sky = fig2.add_subplot(gs2[0, 1])
        ax_oc = fig2.add_subplot(gs2[1, :])

        # The isolated P1/P2 O-C definitions above reduce to the same full-model
        # post-fit residuals. Therefore only one O-C panel is plotted here.
        full_oc_da = ast_resid_both_da
        full_oc_dd = ast_resid_both_dd

        # ----- top-left: planet 1 sky-plane stellar-reflex signal -----
        ax_p1_sky.plot(
            sig1_da_mas[ast_order], sig1_dd_mas[ast_order],
            '-', lw=3.1, label="Planet b stellar-reflex model", zorder=3,
        )
        ax_p1_sky.errorbar(
            ast_resid_p1_da, ast_resid_p1_dd,
            xerr=sda_ast_mas, yerr=sdd_ast_mas,
            fmt='s', ms=6.2, capsize=3.5, capthick=1.55,
            elinewidth=1.55, markeredgewidth=1.1, alpha=0.88,
            label="Obs - 5p - planet c", zorder=4,
        )
        ax_p1_sky.scatter([0.0], [0.0], marker='+', s=260, linewidths=2.2,
                          label="Origin", zorder=5)
        ax_p1_sky.set_xlabel(r"stellar reflex $\Delta\alpha^\ast$ (mas)")
        ax_p1_sky.set_ylabel(r"stellar reflex $\Delta\delta$ (mas)", labelpad=10)
        ax_p1_sky.set_aspect("equal", adjustable="datalim")
        ax_p1_sky.grid(True, alpha=0.25, lw=0.95)
        ax_p1_sky.legend(loc="best", frameon=False, fancybox=True, framealpha=0.92)

        # ----- top-right: planet 2 sky-plane stellar-reflex signal -----
        ax_p2_sky.plot(
            sig2_da_mas[ast_order], sig2_dd_mas[ast_order],
            '-', lw=3.1, label="Planet c stellar-reflex model", zorder=3,
        )
        ax_p2_sky.errorbar(
            ast_resid_p2_da, ast_resid_p2_dd,
            xerr=sda_ast_mas, yerr=sdd_ast_mas,
            fmt='s', ms=6.2, capsize=3.5, capthick=1.55,
            elinewidth=1.55, markeredgewidth=1.1, alpha=0.88,
            label="Obs - 5p - planet b", zorder=4,
        )
        ax_p2_sky.scatter([0.0], [0.0], marker='+', s=260, linewidths=2.2,
                          label="Origin", zorder=5)
        ax_p2_sky.set_xlabel(r"stellar reflex $\Delta\alpha^\ast$ (mas)")
        ax_p2_sky.set_ylabel(r"stellar reflex $\Delta\delta$ (mas)", labelpad=10)
        ax_p2_sky.set_aspect("equal", adjustable="datalim")
        ax_p2_sky.grid(True, alpha=0.25, lw=0.95)
        ax_p2_sky.legend(loc="best", frameon=False, fancybox=True, framealpha=0.92)

        # ----- bottom: one full-model O-C time series spanning both columns -----
        ax_oc.errorbar(
            t_ast, full_oc_da, yerr=sda_ast_mas,
            fmt='o', ms=5.3, capsize=3.0, capthick=1.45,
            elinewidth=1.5, markeredgewidth=1.0, alpha=0.88,
            label=r"$\Delta\alpha^\ast$",
        )
        ax_oc.errorbar(
            t_ast, full_oc_dd, yerr=sdd_ast_mas,
            fmt='s', ms=5.3, capsize=3.0, capthick=1.45,
            elinewidth=1.5, markeredgewidth=1.0, alpha=0.88,
            label=r"$\Delta\delta$",
        )
        ax_oc.axhline(0.0, lw=1.35, alpha=0.65)
        ax_oc.set_xlabel("JD")
        ax_oc.set_ylabel("O-C (mas)", labelpad=10)
        ax_oc.grid(True, alpha=0.25, lw=0.95)
        ax_oc.legend(loc="best", frameon=False, fancybox=True, framealpha=0.92,
                     ncol=2, handlelength=1.5, columnspacing=0.8)

        # Keep the O-C x-axis labels readable in the wide layout.
        # Increase nbins slightly if you want more JD labels; decrease it if labels overlap.
        ax_oc.xaxis.set_major_locator(MaxNLocator(nbins=7, prune=None))
        ax_oc.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax_oc.tick_params(axis="x", labelrotation=18, pad=4)
        for label in ax_oc.get_xticklabels():
            label.set_horizontalalignment("right")

        for ax in [ax_p1_sky, ax_p2_sky, ax_oc]:
            for spine in ax.spines.values():
                spine.set_linewidth(1.6)
            ax.tick_params(width=1.5, length=5.5)

        fig2.align_ylabels([ax_p1_sky, ax_oc])
        fig2.align_ylabels([ax_p2_sky])
        fig2.subplots_adjust(left=0.078, right=0.994, top=0.992, bottom=0.105,
                             wspace=0.17, hspace=0.3)
        fig2.savefig(OUT_FIG_TIMESERIES, dpi=300)
        plt.close(fig2)
        print(f"Saved: {OUT_FIG_TIMESERIES}")

    # -------------------------
    # Text diagnostics
    # -------------------------
    lines = []
    def add(s=""):
        print(s)
        lines.append(s)

    add("\n================ BEST-FIT / PLOTTING PARAMETERS ================")
    add(f"Parameter source used for plot: {fit_label}")
    add("Model convention: Mass mode only; omega is planet/companion relative-to-star")
    add(f"Selected best-fit chain file = {chain_res['best_chain_file']}")
    add(f"Best statistic ({STAT_MODE}) = {chain_res['best_stat']:.12g}")
    add(f"Approx acceptance rate of last loaded file = {chain_res['accept_rate']:.8f}")
    add(f"Mstar_Msun from input.ini = {mstar_msun:.12g}")
    add(f"rv_sys_kms from input.ini = {rv_sys_kms:.12g}  [not used by lightweight plotting propagation]")
    add(f"Input use_aberration_model = {use_aberration_model}")
    add(f"t_ref_jd = {t_ref:.12f}")

    for i, name in enumerate(PARAM_NAMES):
        med = median_fit[i]
        err_minus = med - p16[i]
        err_plus = p84[i] - med
        add(f"{i:02d}. {name:20s}: plot={p[i]: .12g}    median={med: .12g}   -{err_minus:.6g}   +{err_plus:.6g}")

    add("\n================ DERIVED ORBIT SCALES ================")
    a1_AU = period_to_a_rel_AU(P1, mstar_msun, Mp1)
    a2_AU = period_to_a_rel_AU(P2, mstar_msun, Mp2)
    q1 = (Mp1 * MJUP_KG) / (mstar_msun * MSUN_KG + Mp1 * MJUP_KG)
    q2 = (Mp2 * MJUP_KG) / (mstar_msun * MSUN_KG + Mp2 * MJUP_KG)
    add(f"a1_rel_AU = {a1_AU:.12g}; alpha1_rel_mas = {a1_AU * plx_mas:.12g}; alpha1_star_mas = {a1_AU * plx_mas * q1:.12g}")
    add(f"a2_rel_AU = {a2_AU:.12g}; alpha2_rel_mas = {a2_AU * plx_mas:.12g}; alpha2_star_mas = {a2_AU * plx_mas * q2:.12g}")

    if N_ast > 0:
        add("\n================ AST DIAGNOSTICS ================")
        add(f"N_ast = {N_ast}")
        add(f"AST chi2_like sum = {chi2_ast:.12g}")
        add(f"AST RMS residual Δα* (mas) = {rms_ast_da:.12g}")
        add(f"AST RMS residual Δδ  (mas) = {rms_ast_dd:.12g}")
        add(f"AST residual Δα* range (mas) = [{np.min(ast_resid_both_da):.6g}, {np.max(ast_resid_both_da):.6g}]")
        add(f"AST residual Δδ  range (mas) = [{np.min(ast_resid_both_dd):.6g}, {np.max(ast_resid_both_dd):.6g}]")
        add(f"max |full model - obs| Δα* (mas) = {np.max(np.abs(both_da_mas - da_ast_obs_mas)):.12g}")
        add(f"max |full model - obs| Δδ  (mas) = {np.max(np.abs(both_dd_mas - dd_ast_obs_mas)):.12g}")
        add(f"max |full model - 5p-only| Δα* (mas) = {np.max(np.abs(both_da_mas - base_da_mas)):.12g}")
        add(f"max |full model - 5p-only| Δδ  (mas) = {np.max(np.abs(both_dd_mas - base_dd_mas)):.12g}")
        p1_oc_da_diag = ast_resid_p1_da - sig1_da_mas
        p1_oc_dd_diag = ast_resid_p1_dd - sig1_dd_mas
        p2_oc_da_diag = ast_resid_p2_da - sig2_da_mas
        p2_oc_dd_diag = ast_resid_p2_dd - sig2_dd_mas
        add(f"RMS P1 O-C Δα* (mas) = {np.sqrt(np.mean(p1_oc_da_diag**2)):.12g}")
        add(f"RMS P1 O-C Δδ  (mas) = {np.sqrt(np.mean(p1_oc_dd_diag**2)):.12g}")
        add(f"RMS P2 O-C Δα* (mas) = {np.sqrt(np.mean(p2_oc_da_diag**2)):.12g}")
        add(f"RMS P2 O-C Δδ  (mas) = {np.sqrt(np.mean(p2_oc_dd_diag**2)):.12g}")

    if N_img_total > 0:
        add("\n================ IMG DIAGNOSTICS ================")
        add(f"N_img_total = {N_img_total}")
        add(f"min(d2_min) = {np.min(d2_min):.12g}")
        add(f"max(d2_min) = {np.max(d2_min):.12g}")
        add(f"count(d2_min < {LIKELY_THRESH}) = {int(np.sum(likely))}")
        add("\nPer-epoch assignment summary:")
        for item in epoch_assignments:
            ie, m, idxinfo, assign = item
            if m is None:
                add(f"epoch {ie:3d}: no detections")
            elif m == 1:
                idx = idxinfo
                add(
                    f"epoch {ie:3d}: 1 detection, row={idx}, tJD={t_img[idx]:.6f}, "
                    f"obs=({da_img[idx]:.4f},{dd_img[idx]:.4f}) mas, "
                    f"best planet={assign}, d2_1={d2_1[idx]:.4f}, d2_2={d2_2[idx]:.4f}"
                )
            else:
                iA, iB = idxinfo
                add(
                    f"epoch {ie:3d}: 2 detections, rows=({iA},{iB}), tJD={t_img[iA]:.6f}, "
                    f"perm={assign}"
                )

    with open(OUT_PARAM_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved: {OUT_PARAM_TXT}")


if __name__ == "__main__":
    main()
