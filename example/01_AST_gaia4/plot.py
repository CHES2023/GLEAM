#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AST-only single-planet diagnostic plotting script

Matched to the latest single-planet AST-only likelihood:
  - one planet only
  - Mass mode only: Mp is sampled directly in Mjup
  - fitted parameters:
        0  P1_days
        1  e1
        2  Mp1_Mjup
        3  tau1_frac
        4  omega1_planet_deg
        5  cosi1
        6  Omega1_deg
        7  dra0_star_mas
        8  ddec0_mas
        9  pmra_star_masyr
        10 pmdec_masyr
        11 plx_mas

This version is intentionally AST-only for diagnostic plotting and follows the README row0 layout.

Generated figure:
  A single horizontal 2x2 paper-style figure:
    Top-left:     Delta-alpha* stellar-reflex signal vs. time
    Bottom-left:  Delta-alpha* O-C residuals vs. time
    Top-right:    Delta-delta stellar-reflex signal vs. time
    Bottom-right: Delta-delta O-C residuals vs. time

  The top and bottom rows use a 2:1 height ratio.

  The signal points in the top two panels are:
      observed AST - fitted 5p baseline
  where the 5p baseline includes position offset, proper motion, parallax,
  and optional first-order aberration.

  The O-C residuals in the bottom panel are:
      observed AST - (5p baseline + single-planet reflex model)

Important:
  The C likelihood uses SOFA iauPmsafe. This script uses a lightweight linear
  proper-motion propagation plus the same parallax-vector and optional first-order
  aberration terms. It is meant for plotting diagnostics. The C likelihood remains
  the source of truth for exact likelihood values.
"""

import glob
import math
import os
import re
from typing import Dict, Iterable, Tuple

import numpy as np

# Use a non-GUI backend so the script works on Linux servers / SSH.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# User settings
# ============================================================
INPUT_FILE = "input.dat"
INPUT_INI = "input.ini"

# Use the beta=1 chain if you know which one it is.
# For your current convention, chain4.dat is often the cold/best chain.
CHAIN_GLOB = "chains/chain7.dat"

OUT_FIG = "ast_only_single_planet_ast_ra_dec_2x2_paper.png"
OUT_PARAM_TXT = "ast_only_single_planet_bestfit.txt"

# Chain-processing settings
NPAR = 12
BURNIN_FRAC = 0.6
THIN = 1

# Your chain convention:
#   columns = p0 ... p11, loglike, total_step, accepted_step
# If your third-last column is chi2 instead, set STAT_MODE = "chi2".
STAT_MODE = "loglike"          # "loglike" or "chi2"

# Choose which parameter vector is used for plotting:
#   "bestfit" = row with max loglike / min chi2
#   "median"  = posterior median after burn-in
PLOT_PARAM_SOURCE = "bestfit"  # "bestfit" or "median"

# Number of points used to draw the full stellar-reflex orbit.
N_SAMPLES_ORBIT = 2000


# ============================================================
# Constants
# ============================================================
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
    "P1_days",
    "e1",
    "Mp1_Mjup",
    "tau1_frac",
    "omega1_planet_deg",
    "cosi1",
    "Omega1_deg",
    "dra0_star_mas",
    "ddec0_mas",
    "pmra_star_masyr",
    "pmdec_masyr",
    "plx_mas",
]


# ============================================================
# INI / data IO helpers
# ============================================================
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
    """Read a whitespace numeric table with uneven row lengths padded by zeros."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find input data file: {path}")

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


def load_chain_samples(chain_glob: str, npar: int = NPAR):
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
                f"Chain file {path} has only {data.shape[1]} columns, "
                f"but this AST-only single-planet script needs at least {npar + 3}. "
                f"Check that the chain was produced by the 12-parameter single-planet run."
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

    # AST-only: resolve the equivalent (Omega, omega) branches for
    # posterior summaries only. Keep the original chain and best-fit intact.
    params_stat = params.copy()
    omega = params_stat[:, 4] % 360.0
    Omega = params_stat[:, 6] % 360.0

    # A 180-degree-wide node interval represents the same projected orbits.
    # Use [90, 270) to keep the Gaia-4 node away from the 0/180 boundary.
    mask = (Omega < 90.0) | (Omega >= 270.0)
    Omega[mask] = (Omega[mask] + 180.0) % 360.0
    omega[mask] = (omega[mask] + 180.0) % 360.0
    params_stat[:, 6] = Omega

    # Unwrap omega around the equivalent best-fit angle, not the literature value.
    Omega_best = best_fit[6] % 360.0
    omega_center = best_fit[4] % 360.0
    if not (90.0 <= Omega_best < 270.0):
        omega_center = (omega_center + 180.0) % 360.0
    params_stat[:, 4] = omega_center + (omega - omega_center + 180.0) % 360.0 - 180.0

    p16 = np.percentile(params_stat, 16, axis=0)
    p50 = np.percentile(params_stat, 50, axis=0)
    p84 = np.percentile(params_stat, 84, axis=0)

    # Report omega's median in [0, 360), shifting the interval by the
    # same amount so that its asymmetric uncertainties are preserved.
    shift = (p50[4] % 360.0) - p50[4]
    p16[4] += shift
    p50[4] += shift
    p84[4] += shift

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


# ============================================================
# Geometry / math helpers
# ============================================================
def wrap_to_2pi(x):
    return np.mod(x, TWOPI)


def anpm(angle):
    """Normalize angle to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def normalize_vec3(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.where(n > 0.0, n, 1.0)
    return v / n


def s2c(ra, dec):
    cdec = np.cos(dec)
    return np.stack(
        [
            cdec * np.cos(ra),
            cdec * np.sin(ra),
            np.sin(dec),
        ],
        axis=-1,
    )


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


# ============================================================
# Orbit helpers
# ============================================================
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
    """Relative companion-star semimajor axis from Kepler's third law."""
    P_sec = P_days * 86400.0
    Mtot = Mstar_Msun * MSUN_KG + Mp_Mjup * MJUP_KG

    if not np.isfinite(P_sec) or not np.isfinite(Mtot) or P_sec <= 0.0 or Mtot <= 0.0:
        return np.nan

    a_m = (G_SI * Mtot * (P_sec / TWOPI) ** 2) ** (1.0 / 3.0)
    return a_m / AU_M


def thiele_innes(alpha_mas, omega_rad, Omega_rad, cosi):
    """
    Same sky-plane convention as the C code:
      Delta alpha* = B X + G Y
      Delta delta  = A X + F Y
    """
    cO, sO = np.cos(Omega_rad), np.sin(Omega_rad)
    cw, sw = np.cos(omega_rad), np.sin(omega_rad)

    A = alpha_mas * (cw * cO - sw * sO * cosi)
    B = alpha_mas * (cw * sO + sw * cO * cosi)
    F = alpha_mas * (-sw * cO - cw * sO * cosi)
    G = alpha_mas * (-sw * sO + cw * cO * cosi)
    return A, B, F, G


def relative_orbit_xy_mas_from_tau(
    t_jd,
    t_ref,
    P_days,
    e,
    tau_frac,
    omega_planet_deg,
    cosi,
    Omega_deg,
    plx_mas,
    Mstar_Msun,
    Mp_Mjup,
):
    """
    Planet/companion relative-to-star orbit in mas.
    omega_planet_deg follows the planet-relative convention.
    """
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
    t_jd,
    t_ref,
    P_days,
    e,
    tau_frac,
    omega_planet_deg,
    cosi,
    Omega_deg,
    plx_mas,
    Mstar_Msun,
    Mp_Mjup,
):
    """
    Stellar reflex orbit in mas.

    Since omega is the planet-relative argument of periastron, the stellar
    reflex is the negative mass-ratio-scaled relative orbit. This is equivalent
    to omega_reflex = omega_planet + 180 deg with a positive stellar semimajor
    axis.
    """
    da_rel, dd_rel = relative_orbit_xy_mas_from_tau(
        t_jd,
        t_ref,
        P_days,
        e,
        tau_frac,
        omega_planet_deg,
        cosi,
        Omega_deg,
        plx_mas,
        Mstar_Msun,
        Mp_Mjup,
    )

    Mstar_kg = Mstar_Msun * MSUN_KG
    Mp_kg = Mp_Mjup * MJUP_KG
    q = Mp_kg / (Mstar_kg + Mp_kg)

    return -q * da_rel, -q * dd_rel


# ============================================================
# AST model helpers
# ============================================================
def propagate_simple_pm(ra0, dec0, dt_year, pmra_muastar_masyr, pmdec_masyr):
    """
    Lightweight linear PM propagation.
    pmra_muastar_masyr is mu_alpha* in mas/yr.
    """
    pm_ra = pmra_muastar_masyr * MAS_TO_RAD
    pm_dec = pmdec_masyr * MAS_TO_RAD

    cdec = np.cos(dec0)
    if abs(cdec) < 1e-12:
        raise ValueError("cos(dec0) too small when converting mu_alpha* to dRA/dt")

    # Convert mu_alpha* to dRA/dt.
    pm_ra = pm_ra / cdec

    ra_pm = ra0 + pm_ra * dt_year
    dec_pm = dec0 + pm_dec * dt_year
    return ra_pm, dec_pm


def astrometry_model_rad(
    t_jd,
    pob_xyz_au,
    vob_xyz_kms,
    t_ref,
    ra00_rad,
    dec00_rad,
    use_aberration,
    Mstar_Msun,
    dra0_star_mas,
    ddec0_mas,
    pmra_star_masyr,
    pmdec_masyr,
    plx_mas,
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

    if t_jd.ndim == 0:
        t_jd = t_jd.reshape(1)

    # Fitted stellar position at t_ref.
    # dra0 is delta-alpha-star, so convert to delta-alpha before adding to RA.
    cdec00 = np.cos(dec00_rad)
    if abs(cdec00) < 1e-12:
        raise ValueError("cos(dec00) too small when applying dra0_star_mas")

    ra0_fit = ra00_rad + (dra0_star_mas * MAS_TO_RAD) / cdec00
    dec0_fit = dec00_rad + ddec0_mas * MAS_TO_RAD

    dt_yr = (t_jd - t_ref) * DAY_TO_YEAR
    ra_pm, dec_pm = propagate_simple_pm(
        ra0_fit,
        dec0_fit,
        dt_yr,
        pmra_star_masyr,
        pmdec_masyr,
    )

    da_planet_mas = np.zeros_like(t_jd, dtype=float)
    dd_planet_mas = np.zeros_like(t_jd, dtype=float)

    for (P_days, e, Mp_Mjup, tau_frac, omega_deg, cosi, Omega_deg) in planet_terms:
        da_i, dd_i = stellar_reflex_xy_mas_from_tau(
            t_jd,
            t_ref,
            P_days,
            e,
            tau_frac,
            omega_deg,
            cosi,
            Omega_deg,
            plx_mas,
            Mstar_Msun,
            Mp_Mjup,
        )
        da_planet_mas += da_i
        dd_planet_mas += dd_i

    cdec_pm = np.cos(dec_pm)
    cdec_pm = np.where(
        np.abs(cdec_pm) < 1e-12,
        np.where(cdec_pm >= 0.0, 1e-12, -1e-12),
        cdec_pm,
    )

    # Add stellar reflex offset:
    #   delta-alpha-star -> delta-alpha before adding to RA.
    ra_pm_pl = ra_pm + (da_planet_mas * MAS_TO_RAD) / cdec_pm
    dec_pm_pl = dec_pm + dd_planet_mas * MAS_TO_RAD

    p_pm_pl = s2c(ra_pm_pl, dec_pm_pl)

    # Observer-dependent parallax term, matching the C sign convention.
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
    da_model = dRA * np.cos(dec_final)  # Delta alpha*
    dd_model = dec_final - dec00_rad

    return da_model, dd_model


# ============================================================
# Main workflow
# ============================================================
def main():
    # --------------------------------------------------------
    # Read input.ini
    # --------------------------------------------------------
    ini = read_input_ini_values(INPUT_INI)

    mstar_msun = ini_float(ini, "Mstar_Msun")
    rv_sys_kms = ini_float(ini, "rv_sys_kms", default=0.0)

    npar_ini = ini_int(ini, "N_parm", default=NPAR)
    if npar_ini != NPAR:
        print(f"[WARNING] input.ini says N_parm={npar_ini}, but this script expects NPAR={NPAR}.")
        print("          If the chain is still from an old 19-parameter run, this script will not match it.")

    # --------------------------------------------------------
    # Parse input.dat
    # --------------------------------------------------------
    arr = read_table_whitespace(INPUT_FILE)
    info = arr[0]

    # Latest AST-only row0 layout:
    #   col0 AST_start_row
    #   col1 N_AST
    #   col2 ep1a
    #   col3 ep1b
    #   col4 ra00_rad
    #   col5 dec00_rad
    #   col6 use_aberration
    AST_start = int(round(info[0]))
    N_ast_row0 = int(round(info[1]))

    ep1a = info[2]
    ep1b = info[3]
    ra00 = info[4]
    dec00 = info[5]
    use_aberration_model = int(round(info[6]))

    t_ref = ep1a + ep1b

    if AST_start < 1:
        AST_start = 1
    if N_ast_row0 <= 0:
        raise ValueError("N_AST in row0 col1 must be positive.")

    AST_end = AST_start + N_ast_row0
    if AST_end > arr.shape[0]:
        raise ValueError(
            f"AST block points beyond the input table: AST_start={AST_start}, "
            f"N_AST={N_ast_row0}, total rows={arr.shape[0]}."
        )

    ast = arr[AST_start:AST_end, :]
    N_ast = len(ast)
    if N_ast <= 0:
        raise ValueError(
            "No AST rows were found. Check row0 col0=AST_start_row and col1=N_AST in input.dat."
        )

    if ast.shape[1] < 11:
        raise ValueError(
            f"AST rows need at least 11 columns, but the table has only {ast.shape[1]} columns."
        )

    t_ast = ast[:, 0]
    da_ast_obs_rad = ast[:, 1]
    dd_ast_obs_rad = ast[:, 2]
    da_ast_obs_mas = da_ast_obs_rad * RAD_TO_MAS
    dd_ast_obs_mas = dd_ast_obs_rad * RAD_TO_MAS

    sda_ast_mas = np.where(ast[:, 3] > 0.0, ast[:, 3], 1e-12)
    sdd_ast_mas = np.where(ast[:, 4] > 0.0, ast[:, 4], 1e-12)

    pob_ast = ast[:, 5:8]
    vob_ast = ast[:, 8:11]

    print("[INFO] Parsed info row:")
    print(f"       AST_start_row          = {AST_start}")
    print(f"       N_AST from row0        = {N_ast_row0}")
    print(f"       AST_end_row_exclusive  = {AST_end}")
    print(f"       t_ref_jd               = {t_ref:.12f}")
    print(f"       ra00_rad               = {ra00:.12e}")
    print(f"       dec00_rad              = {dec00:.12e}")
    print(f"       use_aberration_model   = {use_aberration_model}")
    print(f"[INFO] N_ast rows = {N_ast}")
    print(f"[INFO] input.ini: Mstar_Msun={mstar_msun:.12g}, rv_sys_kms={rv_sys_kms:.12g}")
    print("[INFO] This plotting script produces AST-only diagnostics.")

    # --------------------------------------------------------
    # Load chain solution
    # --------------------------------------------------------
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

    # 12-parameter single-planet model
    P1, e1, Mp1, tau1, w1, cosi1, Om1 = p[0:7]
    dra0_star_mas, ddec0_mas, pmra_star_masyr, pmdec_masyr, plx_mas = p[7:12]

    planet1 = (P1, e1, Mp1, tau1, w1, cosi1, Om1)

    if not np.isfinite(P1) or P1 <= 0.0:
        raise ValueError(f"Invalid period P1={P1}")

    # --------------------------------------------------------
    # Build AST model
    # --------------------------------------------------------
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

    # 5p-only baseline: position offset + proper motion + parallax + optional aberration.
    base_da_rad, base_dd_rad = astrometry_model_rad(
        t_ast,
        pob_ast,
        vob_ast,
        planet_terms=[],
        **model_kwargs,
    )

    # Full model: 5p baseline + one planet.
    full_da_rad, full_dd_rad = astrometry_model_rad(
        t_ast,
        pob_ast,
        vob_ast,
        planet_terms=[planet1],
        **model_kwargs,
    )

    base_da_mas = base_da_rad * RAD_TO_MAS
    base_dd_mas = base_dd_rad * RAD_TO_MAS
    full_da_mas = full_da_rad * RAD_TO_MAS
    full_dd_mas = full_dd_rad * RAD_TO_MAS

    # AST planet-signal points for the sky-plane plot:
    #   observed - fitted 5p baseline.
    ast_signal_da_mas = da_ast_obs_mas - base_da_mas
    ast_signal_dd_mas = dd_ast_obs_mas - base_dd_mas

    # Model signal sampled at AST epochs:
    #   full model - fitted 5p baseline.
    # This is slightly more consistent with the plotted AST points than using
    # the pure reflex formula after parallax/aberration projection.
    model_signal_da_mas = full_da_mas - base_da_mas
    model_signal_dd_mas = full_dd_mas - base_dd_mas

    # O-C residuals:
    #   observed - full model.
    oc_da_mas = da_ast_obs_mas - full_da_mas
    oc_dd_mas = dd_ast_obs_mas - full_dd_mas

    chi2_ast = float(np.sum((oc_da_mas / sda_ast_mas) ** 2 + (oc_dd_mas / sdd_ast_mas) ** 2))
    rms_da = float(np.sqrt(np.mean(oc_da_mas ** 2)))
    rms_dd = float(np.sqrt(np.mean(oc_dd_mas ** 2)))

    # --------------------------------------------------------
    # Full stellar-reflex orbit over one period
    # --------------------------------------------------------
    t_orb = t_ref + np.linspace(0.0, P1, N_SAMPLES_ORBIT)
    da_reflex_orb_mas, dd_reflex_orb_mas = stellar_reflex_xy_mas_from_tau(
        t_orb,
        t_ref,
        P1,
        e1,
        tau1,
        w1,
        cosi1,
        Om1,
        plx_mas,
        mstar_msun,
        Mp1,
    )
    plt.rcParams.update({
        'font.size': 19,
        'axes.titlesize': 21,
        'axes.labelsize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14,
        # --- 打印级加粗参数 ---
        'lines.linewidth': 3.0,    # 折线默认加粗到 3.0
        'axes.linewidth': 2.5,     # 坐标轴外框加粗到 2.5
        'grid.linewidth': 0.5,     # 网格线加粗到 1.5
        'errorbar.capsize': 2.5,   # 误差棒两端的小横线默认加大
    })
    # --------------------------------------------------------
    # Plot: one horizontal paper-style figure, 2 columns x 2 rows
    #   left column : Delta alpha* signal + its O-C residual
    #   right column: Delta delta  signal + its O-C residual
    #   top:bottom height ratio = 2:1
    # --------------------------------------------------------
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(17.6, 7.2),
        sharex="col",
        gridspec_kw={"height_ratios": [2.0, 1.0], "wspace": 0.13, "hspace": 0.04},
    )

    ax_ra, ax_dec = axes[0, 0], axes[0, 1]
    ax_ra_oc, ax_dec_oc = axes[1, 0], axes[1, 1]

    order = np.argsort(t_ast)
    tt = t_ast[order]

    # Smooth pure stellar-reflex model over the observed time span.
    # The model evaluated at the AST epochs is computed as full_model - 5p_baseline,
    # so it follows the same projection path as the diagnostic data points.
    t_grid = np.linspace(np.min(t_ast), np.max(t_ast), max(N_SAMPLES_ORBIT, 1000))
    da_reflex_grid_mas, dd_reflex_grid_mas = stellar_reflex_xy_mas_from_tau(
        t_grid,
        t_ref,
        P1,
        e1,
        tau1,
        w1,
        cosi1,
        Om1,
        plx_mas,
        mstar_msun,
        Mp1,
    )

    # ---------------- Left-top: Delta alpha* fitted signal ----------------
    ax_ra.errorbar(
        t_ast,
        ast_signal_da_mas,
        yerr=sda_ast_mas,
        fmt="o",
        ms=4.5,               # 标记大小从 3.6 增加到 8.0
        capsize=3.0,          # 误差棒横线长度从 1.6 增加到 5.0
        alpha=0.85,
        elinewidth=1.0,       # 误差棒线条从 0.45 增加到 2.0 (显著加粗)
        markeredgewidth=1.0,  # 新增：标记边缘线宽加粗
        label=r"AST data $-$ 5p baseline",
    )
    ax_ra.plot(
        t_grid,
        da_reflex_grid_mas,
        "-",
        lw=2.0,
        label=r"stellar-reflex model",
    )
    ax_ra.scatter(
        t_ast,
        model_signal_da_mas,
        marker="x",
        s=50,                # 标记面积从 24 增加到 100 (打印出来才显眼)
        linewidths=1.5,       # 新增：x 标记的线条加粗
        alpha=0.80,
        label=r"model at AST epochs",
    )
    ax_ra.axhline(0.0, lw=1.5, alpha=0.55)
    ax_ra.set_ylabel(r"$\Delta\alpha^\ast$ signal (mas)")
    ax_ra.grid(True, alpha=0.25)
    ax_ra.legend(loc="best", frameon=False, fancybox=True, framealpha=0.90)

    # ---------------- Right-top: Delta delta fitted signal ----------------
    ax_dec.errorbar(
        t_ast,
        ast_signal_dd_mas,
        yerr=sdd_ast_mas,
        fmt="o",
        ms=4.5,               # 标记大小从 3.6 增加到 8.0
        capsize=3.0,          # 误差棒横线长度从 1.6 增加到 5.0
        alpha=0.85,
        elinewidth=1.0,       # 误差棒线条从 0.45 增加到 2.0 (显著加粗)
        markeredgewidth=1.0,  # 新增：标记边缘线宽加粗
        label=r"AST data $-$ 5p baseline",
    )
    ax_dec.plot(
        t_grid,
        dd_reflex_grid_mas,
        "-",
        lw=2.0,
        label=r"stellar-reflex model",
    )
    ax_dec.scatter(
        t_ast,
        model_signal_dd_mas,
        marker="x",
        s=50,                # 标记面积从 24 增加到 100 (打印出来才显眼)
        linewidths=1.5,       # 新增：x 标记的线条加粗
        alpha=0.80,
        label=r"model at AST epochs",
    )
    ax_dec.axhline(0.0, lw=1.5, alpha=0.55)
    ax_dec.set_ylabel(r"$\Delta\delta$ signal (mas)")
    ax_dec.grid(True, alpha=0.25)
    ax_dec.legend(loc="best", frameon=False, fancybox=True, framealpha=0.90)

    # Hide top-row x tick labels to keep the horizontal figure compact.
    ax_ra.tick_params(labelbottom=False)
    ax_dec.tick_params(labelbottom=False)

    # ---------------- Left-bottom: Delta alpha* O-C residual ----------------
    ax_ra_oc.errorbar(
        t_ast,
        oc_da_mas,
        yerr=sda_ast_mas,
        fmt="o",
        ms=4.5,               # 标记大小从 3.6 增加到 8.0
        capsize=3.0,          # 误差棒横线长度从 1.6 增加到 5.0
        alpha=0.85,
        elinewidth=1.0,       # 误差棒线条从 0.45 增加到 2.0 (显著加粗)
        markeredgewidth=1.0,  # 新增：标记边缘线宽
    )
    ax_ra_oc.plot(tt, oc_da_mas[order], "-", lw=1.2, alpha=0.45)
    ax_ra_oc.axhline(0.0, lw=1.4, alpha=0.65)
    ax_ra_oc.set_xlabel("JD")
    ax_ra_oc.set_ylabel(r"O$-$C $\Delta\alpha^\ast$ (mas)")
    ax_ra_oc.grid(True, alpha=0.25)
    # ---------------- Right-bottom: Delta delta O-C residual ----------------
    ax_dec_oc.errorbar(
        t_ast,
        oc_dd_mas,
        yerr=sdd_ast_mas,
        fmt="o",
        ms=4.5,               # 标记大小从 3.6 增加到 8.0
        capsize=3.0,          # 误差棒横线长度从 1.6 增加到 5.0
        alpha=0.85,
        elinewidth=1.0,       # 误差棒线条从 0.45 增加到 2.0 (显著加粗)
        markeredgewidth=1.0,  # 新增：标记边缘线宽加粗
    )
    ax_dec_oc.plot(tt, oc_dd_mas[order], "-", lw=1.2, alpha=0.45)
    ax_dec_oc.axhline(0.0, lw=1.4, alpha=0.65)
    ax_dec_oc.set_xlabel("JD")
    ax_dec_oc.set_ylabel(r"O$-$C $\Delta\delta$ (mas)")
    ax_dec_oc.grid(True, alpha=0.25)

    # Use the same x range in both columns and minimize all outer margins.
    for ax in (ax_ra, ax_dec, ax_ra_oc, ax_dec_oc):
        ax.margins(x=0.01)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        # 将刻度线宽度改为 2.0，长度改为 7.0
        ax.tick_params(width=2.0, length=7.0) 

    fig.subplots_adjust(
        left=0.055,
        right=0.995,
        bottom=0.095,
        top=0.995,
        wspace=0.13,
        hspace=0.04,
    )
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight", pad_inches=0.01)
    print(f"Saved: {OUT_FIG}")

    # --------------------------------------------------------
    # Text diagnostics
    # --------------------------------------------------------
    lines = []

    def add(s=""):
        print(s)
        lines.append(s)

    add("\n================ AST-ONLY SINGLE-PLANET DIAGNOSTICS ================")
    add(f"Parameter source used for plot: {fit_label}")
    add("Model convention: Mass mode only; omega is planet/companion relative-to-star")
    add(f"Selected best-fit chain file = {chain_res['best_chain_file']}")
    add(f"Best statistic ({STAT_MODE}) = {chain_res['best_stat']:.12g}")
    add(f"Approx acceptance rate of last loaded file = {chain_res['accept_rate']:.8f}")
    add(f"Mstar_Msun from input.ini = {mstar_msun:.12g}")
    add(f"rv_sys_kms from input.ini = {rv_sys_kms:.12g}  [not used by lightweight plotting propagation]")
    add(f"Input use_aberration_model = {use_aberration_model}")
    add(f"t_ref_jd = {t_ref:.12f}")
    add(f"N_ast = {N_ast}")

    add("\n================ PARAMETERS ================")
    add("Angular summaries: equivalent (Omega, omega) mapped to Omega in [90, 270) deg;")
    add("omega unwrapped around the mapped best-fit angle before percentile calculation.")
    add("Best-fit plot values retain the original chain convention. Broad or multimodal")
    add("angular posteriors may not be adequately summarized by a single interval.")
    for i, name in enumerate(PARAM_NAMES):
        med = median_fit[i]
        err_minus = med - p16[i]
        err_plus = p84[i] - med
        add(
            f"{i:02d}. {name:20s}: "
            f"plot={p[i]: .12g}    "
            f"median={med: .12g}   "
            f"-{err_minus:.6g}   +{err_plus:.6g}"
        )

    add("\n================ DERIVED ORBIT SCALES ================")
    a1_AU = period_to_a_rel_AU(P1, mstar_msun, Mp1)
    q1 = (Mp1 * MJUP_KG) / (mstar_msun * MSUN_KG + Mp1 * MJUP_KG)
    alpha_rel_mas = a1_AU * plx_mas
    alpha_star_mas = alpha_rel_mas * q1

    add(f"a1_rel_AU = {a1_AU:.12g}")
    add(f"mass ratio Mp/(Mstar+Mp) = {q1:.12g}")
    add(f"alpha1_rel_mas = {alpha_rel_mas:.12g}")
    add(f"alpha1_star_mas = {alpha_star_mas:.12g}")

    add("\n================ AST FIT QUALITY ================")
    add(f"AST chi2_like sum = {chi2_ast:.12g}")
    add(f"AST RMS O-C Δα* (mas) = {rms_da:.12g}")
    add(f"AST RMS O-C Δδ  (mas) = {rms_dd:.12g}")
    add(f"AST O-C Δα* range (mas) = [{np.min(oc_da_mas):.6g}, {np.max(oc_da_mas):.6g}]")
    add(f"AST O-C Δδ  range (mas) = [{np.min(oc_dd_mas):.6g}, {np.max(oc_dd_mas):.6g}]")
    add(f"max |observed - 5p baseline| Δα* (mas) = {np.max(np.abs(ast_signal_da_mas)):.12g}")
    add(f"max |observed - 5p baseline| Δδ  (mas) = {np.max(np.abs(ast_signal_dd_mas)):.12g}")
    add(f"max |model planet signal| Δα* (mas) = {np.max(np.abs(model_signal_da_mas)):.12g}")
    add(f"max |model planet signal| Δδ  (mas) = {np.max(np.abs(model_signal_dd_mas)):.12g}")

    with open(OUT_PARAM_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved: {OUT_PARAM_TXT}")


if __name__ == "__main__":
    main()
