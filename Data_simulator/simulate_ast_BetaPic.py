# -*- coding: utf-8 -*-
"""
simulate_gaia_ast.py

User-oriented Gaia-like 2D astrometric simulator for GLEAM AST fitting.

Main output observable:
    Delta alpha* = Delta alpha cos(delta)   [rad]
    Delta delta                              [rad]

Output matrix format:
    row0:
        col0  AST_start_row
        col1  N_AST
        col2  ep1a = floor(t_ref)
        col3  ep1b = t_ref - ep1a
        col4  ra00_rad at t_ref
        col5  dec00_rad at t_ref
        col6  use_aberration
        col7+ reserved, filled with 0

    AST rows:
        col0  observing time JD, in OUTPUT_TIME_SCALE
        col1  Delta alpha* [rad]
        col2  Delta delta  [rad]
        col3  sigma_alpha* [mas]
        col4  sigma_delta  [mas]
        col5  pob_x [AU]
        col6  pob_y [AU]
        col7  pob_z [AU]
        col8  vob_x [km/s]
        col9  vob_y [km/s]
        col10 vob_z [km/s]

Notes:
    1. The observer position/velocity is obtained from SPICE kernels. If a Gaia
       kernel is present, the code tries GAIA first. Otherwise it falls back to
       EARTH BARYCENTER or EARTH.
    2. Stellar parameters can be provided directly at t_ref, or propagated from
       a catalog epoch such as Gaia J2016.0 using Astropy/ERFA, which follows
       the standard SOFA-style space-motion treatment.
    3. Planet phase can be specified by either T0_jd or tau_frac.
    4. Planet scale can be specified by either Mp_jup or K_mps.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import spiceypy as sp
from astropy import units as u
from astropy.coordinates import Distance, SkyCoord
from astropy.time import Time


# =============================================================================
# 01. USER CONFIGURATION
# =============================================================================

# Target identifier used in output filenames.
TARGET_NAME = "BetaPic"

# SPICE kernel directory (searched recursively).
# Accepted suffixes: .bsp, .tpc, .tls, .tf, .tm, .bc, .bpc.
GAIA_ROOT = r"D:\Software\Python\PythonFile\simulateAstData\Gaia"

# GOST observing epochs; a barycentric TCB time column is required.
# https://gaia.esac.esa.int/gost/
# The time-column name must contain both:
#     ObservationTimeAtBarycentre
#     TCB
# The supplied gost_GJ219.csv contains beta Pictoris observing epochs.
GOST_CSV = r"D:\Software\Python\PythonFile\simulateAstData\gost_GJ219.csv"

# Output directory:
#     OUTPUT_ROOT / f"{TARGET_NAME}_simulated_ast"
OUTPUT_ROOT = r"D:\Software\Python\PythonFile\simulateAstData"

# Random seed for reproducible noise realizations.
RANDOM_SEED = 60
# Disable noise injection to retain noiseless observables and their uncertainties.
ADD_RANDOM_NOISE = True

# Time scale of the output epochs and t_ref.
# Use "tcb" for Gaia barycentric epochs or "tdb" as required by the fit.
# SPICE ephemerides are evaluated in TDB/ET.
OUTPUT_TIME_SCALE = "tcb"

# Astrometric reference epoch.
# Specify a JD to fix t_ref.
# None selects the midpoint of the GOST epochs in OUTPUT_TIME_SCALE.
T_REF_JD = None  # midpoint of the new GOST observing window
T_REF_SCALE = "tcb"

# Reference-epoch stellar astrometry:
#   True: use STAR_TREF, which must be defined at t_ref.
#   False: propagate INIT_STAR from its catalog epoch to t_ref.
USE_DIRECT_STAR_AT_TREF = False

# Observer-velocity aberration (first-order approximation).
#   True includes aberration; False omits it.
# Use the same aberration setting in the fitting model.
USE_VOB_ABERRATION = True

# -----------------------------------------------------------------------------
# Stellar astrometry at the reference epoch
# Used only when USE_DIRECT_STAR_AT_TREF = True.
# -----------------------------------------------------------------------------
# Original Beta Pic reference position from the previous AST+IMG input.dat.
# These coordinates belong to the OLD reference epoch, not the new midpoint.
BETA_PIC_ORIGINAL_REF_JD = 2457891.753636003
STAR_TREF = {
    "ra00_rad": 1.515316469710733,
    "dec00_rad": -0.8912716820995399,
    "mu_alpha_star_masyr": 5.16,
    "mu_delta_masyr": 84.041,
    "parallax_mas": 50.9307,
    "rv_sys_kms": 16.84,
    "Gmag": 3.82,
    "Mstar_Msun": 1.795,
}
# -----------------------------------------------------------------------------
# Catalog astrometry for propagation to the reference epoch
# -----------------------------------------------------------------------------
# Propagate the supplied old reference position to the new GOST midpoint.
# Use direct mode only if T_REF_JD is set to the original reference epoch.
INIT_STAR = {
    "epoch_format": "jd",
    "epoch_value": BETA_PIC_ORIGINAL_REF_JD,
    "epoch_scale": "tcb",  # assumed consistent with the original simulator
    "ra_init": np.rad2deg(STAR_TREF["ra00_rad"]),
    "dec_init": np.rad2deg(STAR_TREF["dec00_rad"]),
    "pm_ra_star_masyr": STAR_TREF["mu_alpha_star_masyr"],
    "pm_dec_masyr": STAR_TREF["mu_delta_masyr"],
    "parallax_mas": STAR_TREF["parallax_mas"],
    "rv_sys_kms": STAR_TREF["rv_sys_kms"],
    "Gmag": STAR_TREF["Gmag"],
    "Mstar_Msun": STAR_TREF["Mstar_Msun"],
}

# -----------------------------------------------------------------------------
# Companion orbital elements
# -----------------------------------------------------------------------------
# Required orbital elements for each companion:
#   name      : companion identifier for diagnostic output.
#   P_day     : orbital period [d].
#   e         : eccentricity, 0 <= e < 1.
#   omega_deg : companion-relative argument of periastron [deg].
#   cosi      : cosine of the orbital inclination.
#   Omega_deg : longitude of the ascending node [deg].
#
# Orbital phase (specify exactly one):
#   T0_jd     : periastron passage epoch [JD, PHASE_TIME_SCALE].
#   tau_frac  : ((t_ref - T0) / P) mod 1.
#
# Orbital scale (specify exactly one):
#   Mp_jup    : true companion mass [M_Jup].
#   K_mps     : stellar RV semi-amplitude [m/s]; solve for Mp using K, P, e and i.
#
# Argument-of-periastron convention:
#   omega_deg refers to the companion orbit relative to the host star,
#   not to the stellar reflex orbit about the barycentre.
#
#   Compute the relative orbit
#       r_rel = r_companion - r_star,
#   and obtain the stellar reflex orbit from
#       r_star = - Mp / (Mstar + Mp) * r_rel.
#
#   For a published stellar-reflex/RV argument of periastron, use
#       omega_planet = omega_star + 180 deg   (mod 360 deg).
PHASE_TIME_SCALE = OUTPUT_TIME_SCALE

PLANETS = [
    dict(
        name="b",
        P_day=8617.50952,
        e=0.106,
        omega_deg=201.835,  # 21.835 + 180: match previous IMG sky orientation
        T0_jd=2448022.339,
        K_mps=78.791,
        cosi=np.cos(np.deg2rad(89.0)),
        Omega_deg=31.0,
    ),
    dict(
        name="c",
        P_day=1192.77951,
        e=0.314,
        omega_deg=243.890,  # unchanged; orientation not independently verified
        T0_jd=2452696.565,
        K_mps=137.999,
        cosi=np.cos(np.deg2rad(88.95)),
        Omega_deg=31.0,
    ),
]

# -----------------------------------------------------------------------------
# Epoch uncertainty model
# -----------------------------------------------------------------------------
# Gaia-like uncertainty mode:
#   ERROR_MODE = "perryman2014"
#   Perryman et al. (2014)-style Gaia single-field uncertainty estimate.
#   Nccd, sigma_att_uas and sigma_cal_uas determine the epoch precision.
#
# Direct uncertainty mode:
#   ERROR_MODE = "direct_gaussian"
#   Draw sigma_alpha* and sigma_delta independently from the specified ranges,
#   then inject Gaussian noise with those standard deviations.
#   Useful for non-Gaia instruments or published uncertainty ranges.
ERROR_MODE = "perryman2014"  # "perryman2014" or "direct_gaussian"

PERRYMAN_ERROR = {
    "Nccd": 9,
    "sigma_att_uas": 15.0,
    "sigma_cal_uas": 15.0,
}

DIRECT_GAUSSIAN_ERROR = {
    # Uncertainty ranges [mas]; equal endpoints give a fixed uncertainty.
    "sigma_alpha_mas_range": (0.030, 0.050),
    "sigma_delta_mas_range": (0.030, 0.050),
}

# Output precision: retain small astrometric signals in DAT/CSV files.
OUTPUT_FLOAT_FORMAT = "%.18e"


# =============================================================================
# 02. PHYSICAL CONSTANTS
# =============================================================================

ARCSEC_TO_RAD = np.deg2rad(1.0 / 3600.0)
MAS_TO_RAD = 1.0e-3 * ARCSEC_TO_RAD
UAS_TO_RAD = 1.0e-6 * ARCSEC_TO_RAD
C_KMS = 299792.458
AU_KM = 149597870.7
AU_M = 149597870700.0
DAY_S = 86400.0
G_SI = 6.67430e-11
MSUN_KG = 1.98847e30
MJUP_KG = 1.89813e27
MJUP_TO_MSUN = MJUP_KG / MSUN_KG
G_AU3_MSUN_DAY2 = 2.9591220828559093e-4


# =============================================================================
# 03. NUMERICAL AND COORDINATE UTILITIES
# =============================================================================

def wrap_to_pi(x: float) -> float:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def frac01(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return x - np.floor(x)


def s2c(ra: float, dec: float) -> np.ndarray:
    cdec = np.cos(dec)
    return np.array([cdec * np.cos(ra), cdec * np.sin(ra), np.sin(dec)], dtype=float)


def c2s(v: np.ndarray) -> Tuple[float, float]:
    x, y, z = v
    rxy = np.hypot(x, y)
    ra = math.atan2(y, x)
    if ra < 0.0:
        ra += 2.0 * np.pi
    dec = math.atan2(z, rxy)
    return ra, dec


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n <= 0.0:
        raise ValueError("cannot normalize a zero or non-finite vector")
    return v / n


def apply_first_order_aberration(p_unit: np.ndarray, v_kms: np.ndarray) -> np.ndarray:
    beta = np.asarray(v_kms, dtype=float) / C_KMS
    q = p_unit + beta - np.dot(p_unit, beta) * p_unit
    return normalize(q)


def kepler_E(M: float, e: float) -> float:
    M = np.mod(M, 2.0 * np.pi)
    E = M if e < 0.8 else np.pi
    for _ in range(100):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = -f / fp
        E += dE
        if abs(dE) < 1.0e-13:
            break
    return float(E)


def parse_icrs_coord(ra_input, dec_input) -> SkyCoord:
    if isinstance(ra_input, str) or isinstance(dec_input, str):
        return SkyCoord(ra=ra_input, dec=dec_input, unit=(u.hourangle, u.deg), frame="icrs")
    return SkyCoord(ra=float(ra_input) * u.deg, dec=float(dec_input) * u.deg, frame="icrs")


def time_to_jd_in_scale(t: Time, scale: str) -> np.ndarray:
    return np.asarray(getattr(t, scale).jd, dtype=float)


def make_time(jd: float, scale: str) -> Time:
    return Time(float(jd), format="jd", scale=str(scale).lower())


def convert_jd_scale(jd: float, from_scale: str, to_scale: str) -> float:
    t = make_time(jd, from_scale)
    return float(getattr(t, to_scale.lower()).jd)


def jd_to_et_seconds(jd: float, scale: str) -> float:
    t = make_time(jd, scale)
    jd_tdb = float(t.tdb.jd)
    return (jd_tdb - 2451545.0) * DAY_S


# =============================================================================
# 04. OBSERVING EPOCHS AND EPHEMERIDES
# =============================================================================

def find_gost_tcb_col(df: pd.DataFrame) -> str:
    for col in df.columns:
        name = str(col)
        if "ObservationTimeAtBarycentre" in name and "TCB" in name:
            return col
    raise KeyError(
        "Could not find the GOST barycentric observing-time column. "
        "Expected a column name containing both 'ObservationTimeAtBarycentre' and 'TCB'."
    )


def read_gost_times(gost_csv: str, output_scale: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.read_csv(gost_csv)
    col = find_gost_tcb_col(df)
    t_tcb_jd = df[col].to_numpy(dtype=float)
    t = Time(t_tcb_jd, format="jd", scale="tcb")
    t_out_jd = time_to_jd_in_scale(t, output_scale.lower())
    return t_out_jd, t_tcb_jd, df


def load_spice_kernels(gaia_root: str) -> List[str]:
    root = Path(gaia_root)
    if not root.exists():
        raise FileNotFoundError(f"SPICE kernel folder does not exist: {root}")

    suffixes = {".bsp", ".tpc", ".tls", ".tf", ".tm", ".bc", ".bpc"}
    kernels = [str(p) for p in root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
    if not kernels:
        raise FileNotFoundError(f"No SPICE kernels were found under: {root}")

    loaded = []
    for kernel in sorted(kernels):
        try:
            sp.furnsh(kernel)
            loaded.append(kernel)
        except Exception:
            # Some auxiliary kernels may be incompatible with the local SPICE installation.
            # A valid observer state is required for the simulation.
            pass

    if not loaded:
        raise RuntimeError("SPICE kernels were found, but none could be loaded.")
    return loaded


def observer_state_ssb(et_seconds: float) -> Tuple[np.ndarray, np.ndarray, str]:
    candidates = [
        ("GAIA", "SSB"),
        ("EARTH BARYCENTER", "SSB"),
        ("EARTH", "SSB"),
    ]
    for target, center in candidates:
        try:
            state, _lt = sp.spkezr(target, et_seconds, "J2000", "NONE", center)
            r_km = np.array(state[:3], dtype=float)
            v_kms = np.array(state[3:], dtype=float)
            return r_km / AU_KM, v_kms, target
        except Exception:
            continue
    raise RuntimeError(
        "Could not obtain observer state from SPICE. Check the kernels and target names."
    )


# =============================================================================
# 05. STELLAR ASTROMETRY
# =============================================================================

def choose_t_ref(times_out_jd: np.ndarray) -> float:
    if T_REF_JD is None:
        return float(0.5 * (np.min(times_out_jd) + np.max(times_out_jd)))
    return convert_jd_scale(float(T_REF_JD), T_REF_SCALE, OUTPUT_TIME_SCALE)


def propagate_star_to_tref(t_ref_jd: float) -> Dict[str, float]:
    """Propagate catalog parameters to t_ref using Astropy/ERFA/SOFA machinery."""
    t_init = Time(
        INIT_STAR["epoch_value"],
        format=INIT_STAR["epoch_format"],
        scale=str(INIT_STAR["epoch_scale"]).lower(),
    )
    t_ref = make_time(t_ref_jd, OUTPUT_TIME_SCALE)
    c0 = parse_icrs_coord(INIT_STAR["ra_init"], INIT_STAR["dec_init"])

    sc0 = SkyCoord(
        ra=c0.ra,
        dec=c0.dec,
        frame="icrs",
        obstime=t_init,
        pm_ra_cosdec=float(INIT_STAR["pm_ra_star_masyr"]) * u.mas / u.yr,
        pm_dec=float(INIT_STAR["pm_dec_masyr"]) * u.mas / u.yr,
        distance=Distance(parallax=float(INIT_STAR["parallax_mas"]) * u.mas),
        radial_velocity=float(INIT_STAR["rv_sys_kms"]) * u.km / u.s,
    )
    sc_ref = sc0.apply_space_motion(new_obstime=t_ref)

    return dict(
        ra00_rad=float(sc_ref.ra.rad),
        dec00_rad=float(sc_ref.dec.rad),
        mu_alpha_star_masyr=float(INIT_STAR["pm_ra_star_masyr"]),
        mu_delta_masyr=float(INIT_STAR["pm_dec_masyr"]),
        parallax_mas=float(INIT_STAR["parallax_mas"]),
        rv_sys_kms=float(INIT_STAR["rv_sys_kms"]),
        Gmag=float(INIT_STAR["Gmag"]),
        Mstar_Msun=float(INIT_STAR["Mstar_Msun"]),
        source_mode="propagated_from_catalog_epoch",
        catalog_epoch_value=float(INIT_STAR["epoch_value"]),
    )


def get_star_at_tref(t_ref_jd: float) -> Dict[str, float]:
    if USE_DIRECT_STAR_AT_TREF:
        if abs(t_ref_jd - BETA_PIC_ORIGINAL_REF_JD) > 1e-6:
            raise ValueError("STAR_TREF belongs to the original Beta Pic epoch; use propagation for a new t_ref.")
        star = dict(STAR_TREF)
        star["source_mode"] = "direct_tref"
        star["catalog_epoch_value"] = np.nan
        return star
    return propagate_star_to_tref(t_ref_jd)


# =============================================================================
# 06. KEPLERIAN ORBIT MODEL
# =============================================================================

def validate_planet(planet: Dict) -> None:
    phase_keys = [k for k in ("T0_jd", "tau_frac") if k in planet]
    mass_keys = [k for k in ("Mp_jup", "K_mps") if k in planet]
    if len(phase_keys) != 1:
        raise ValueError(
            f"Planet {planet.get('name', '?')} must define exactly one of T0_jd or tau_frac."
        )
    if len(mass_keys) != 1:
        raise ValueError(
            f"Planet {planet.get('name', '?')} must define exactly one of Mp_jup or K_mps."
        )
    if not (0.0 <= float(planet["e"]) < 1.0):
        raise ValueError(f"Planet {planet.get('name', '?')} has invalid eccentricity.")


def mass_from_K_bisection(K_mps: float, P_day: float, e: float, sin_i: float, Mstar_Msun: float) -> float:
    if K_mps <= 0.0 or P_day <= 0.0 or not (0.0 <= e < 1.0) or sin_i <= 0.0 or Mstar_Msun <= 0.0:
        raise ValueError("invalid inputs for K-to-mass conversion")

    P_sec = P_day * DAY_S
    Mstar_kg = Mstar_Msun * MSUN_KG

    def f(mp_kg: float) -> float:
        mtot = Mstar_kg + mp_kg
        rhs = ((2.0 * np.pi * G_SI) / P_sec) ** (1.0 / 3.0)
        rhs *= (mp_kg * sin_i) / (mtot ** (2.0 / 3.0))
        rhs /= np.sqrt(1.0 - e * e)
        return float(rhs - K_mps)

    lo = 1.0e20
    hi = 2.0e29
    flo = f(lo)
    fhi = f(hi)
    if flo > 0.0:
        return lo / MJUP_KG
    if fhi < 0.0:
        raise ValueError("K-to-mass solver upper bound is too small")

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm == 0.0 or (hi - lo) / hi < 1.0e-12:
            return mid / MJUP_KG
        if flo * fm <= 0.0:
            hi = mid
            fhi = fm
        else:
            lo = mid
            flo = fm
    return 0.5 * (lo + hi) / MJUP_KG


def planet_tau_at_tref(planet: Dict, t_ref_jd: float) -> float:
    P = float(planet["P_day"])
    if "tau_frac" in planet:
        return float(frac01(float(planet["tau_frac"])))

    T0_jd = float(planet["T0_jd"])
    if PHASE_TIME_SCALE.lower() != OUTPUT_TIME_SCALE.lower():
        T0_jd = convert_jd_scale(T0_jd, PHASE_TIME_SCALE, OUTPUT_TIME_SCALE)
    return float(frac01((t_ref_jd - T0_jd) / P))


def planet_scale(planet: Dict, Mstar_Msun: float) -> Dict[str, float]:
    P = float(planet["P_day"])
    e = float(planet["e"])
    cosi = float(planet["cosi"])
    sin_i = float(np.sqrt(max(0.0, 1.0 - cosi * cosi)))

    if "Mp_jup" in planet:
        Mp_jup = float(planet["Mp_jup"])
    else:
        if sin_i < 1.0e-12:
            raise ValueError(f"Planet {planet.get('name', '?')} has sin(i) too small for K_mps mode.")
        Mp_jup = mass_from_K_bisection(float(planet["K_mps"]), P, e, sin_i, Mstar_Msun)

    Mp_Msun = Mp_jup * MJUP_TO_MSUN
    Mtot_Msun = Mstar_Msun + Mp_Msun
    a_rel_au = (G_AU3_MSUN_DAY2 * Mtot_Msun * P * P / (4.0 * np.pi * np.pi)) ** (1.0 / 3.0)
    q = Mp_Msun / Mtot_Msun
    a_star_au = a_rel_au * q

    return dict(
        Mp_jup=Mp_jup,
        Mp_Msun=Mp_Msun,
        Mtot_Msun=Mtot_Msun,
        q=q,
        a_rel_au=a_rel_au,
        a_star_au=a_star_au,
        sin_i=sin_i,
    )


def orbit_offsets_for_planet(
    t_jd: float,
    t_ref_jd: float,
    plx_mas: float,
    Mstar_Msun: float,
    planet: Dict,
    cached_scale: Optional[Dict[str, float]] = None,
    cached_tau: Optional[float] = None,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    P = float(planet["P_day"])
    e = float(planet["e"])
    omega = np.deg2rad(float(planet["omega_deg"]))
    Omega = np.deg2rad(float(planet["Omega_deg"]))
    cosi = float(planet["cosi"])

    scale = planet_scale(planet, Mstar_Msun) if cached_scale is None else cached_scale
    tau = planet_tau_at_tref(planet, t_ref_jd) if cached_tau is None else float(cached_tau)

    a_rel_mas = scale["a_rel_au"] * plx_mas
    q = scale["q"]

    M = 2.0 * np.pi * frac01(tau + (t_jd - t_ref_jd) / P)
    E = kepler_E(float(M), e)
    X = np.cos(E) - e
    Y = np.sqrt(max(0.0, 1.0 - e * e)) * np.sin(E)

    cO, sO = np.cos(Omega), np.sin(Omega)
    co, so = np.cos(omega), np.sin(omega)
    ci = cosi

    # Thiele-Innes constants for the companion-relative orbit.
    Arel = a_rel_mas * (co * cO - so * sO * ci)
    Brel = a_rel_mas * (co * sO + so * cO * ci)
    Frel = a_rel_mas * (-so * cO - co * sO * ci)
    Grel = a_rel_mas * (-so * sO + co * cO * ci)

    # Sky-plane convention:
    #   dx = Delta alpha*  [mas], positive east
    #   dy = Delta delta   [mas], positive north
    dx_rel = Brel * X + Grel * Y
    dy_rel = Arel * X + Frel * Y

    # Convert the relative orbit to stellar reflex motion.
    dx_star = -q * dx_rel
    dy_star = -q * dy_rel

    return float(dx_star), float(dy_star), float(dx_rel), float(dy_rel), scale


# =============================================================================
# 07. NOISE MODEL
# =============================================================================

def perryman_sigma_fov_uas(Gmag: float, Nccd: int = 9, sigma_att_uas: float = 15.0, sigma_cal_uas: float = 15.0) -> float:
    # Retain the adopted bright-star saturation floor.
    G_eff = max(float(Gmag), 12.09)
    z = 10.0 ** (0.4 * (13.0 - G_eff))
    term = (-1.631 + 680.766 / z + 32.732 / (z * z)) * 1000.0
    term = max(term, 0.0)
    sigma_eta_uas = np.sqrt(term)
    sigma_fov = np.sqrt(
        (sigma_eta_uas / np.sqrt(int(Nccd))) ** 2
        + float(sigma_att_uas) ** 2
        + float(sigma_cal_uas) ** 2
    )
    return float(sigma_fov)


def make_epoch_errors(n_ast: int, Gmag: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    mode = ERROR_MODE.lower()

    if mode == "perryman2014":
        sigma_uas = perryman_sigma_fov_uas(
            Gmag=Gmag,
            Nccd=int(PERRYMAN_ERROR["Nccd"]),
            sigma_att_uas=float(PERRYMAN_ERROR["sigma_att_uas"]),
            sigma_cal_uas=float(PERRYMAN_ERROR["sigma_cal_uas"]),
        )
        sigma_mas = sigma_uas * 1.0e-3
        sig_a = np.full(n_ast, sigma_mas, dtype=float)
        sig_d = np.full(n_ast, sigma_mas, dtype=float)
        info = dict(error_mode="perryman2014", sigma_fov_uas=sigma_uas, sigma_coord_mas=sigma_mas)
        return sig_a, sig_d, info

    if mode == "direct_gaussian":
        a_min, a_max = DIRECT_GAUSSIAN_ERROR["sigma_alpha_mas_range"]
        d_min, d_max = DIRECT_GAUSSIAN_ERROR["sigma_delta_mas_range"]
        sig_a = rng.uniform(float(a_min), float(a_max), n_ast)
        sig_d = rng.uniform(float(d_min), float(d_max), n_ast)
        info = dict(
            error_mode="direct_gaussian",
            sigma_alpha_mean_mas=float(np.mean(sig_a)),
            sigma_delta_mean_mas=float(np.mean(sig_d)),
        )
        return sig_a, sig_d, info

    raise ValueError("ERROR_MODE must be 'perryman2014' or 'direct_gaussian'.")


# =============================================================================
# 08. OUTPUT UTILITIES
# =============================================================================

def summarize_signal_stats(dx_mas: np.ndarray, dy_mas: np.ndarray) -> Dict[str, float]:
    dx = np.asarray(dx_mas, dtype=float)
    dy = np.asarray(dy_mas, dtype=float)
    rho = np.hypot(dx, dy)
    return dict(
        rms_alpha_mas=float(np.sqrt(np.mean(dx * dx))),
        rms_delta_mas=float(np.sqrt(np.mean(dy * dy))),
        rms_2d_mas=float(np.sqrt(np.mean(dx * dx + dy * dy))),
        std_alpha_mas=float(np.std(dx, ddof=0)),
        std_delta_mas=float(np.std(dy, ddof=0)),
        mean_rho_mas=float(np.mean(rho)),
        max_rho_mas=float(np.max(rho)),
        p2p_alpha_mas=float(np.max(dx) - np.min(dx)),
        p2p_delta_mas=float(np.max(dy) - np.min(dy)),
    )


def write_key_value_txt(path: Path, rows: Iterable[Tuple[str, object]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for key, value in rows:
            f.write(f"{key} = {value}\n")


def dataframe_from_key_values(rows: Iterable[Tuple[str, object]]) -> pd.DataFrame:
    return pd.DataFrame([{"parameter": k, "value": v} for k, v in rows])


# =============================================================================
# 09. SIMULATION AND OUTPUT
# =============================================================================

def run_simulation() -> None:
    rng = np.random.default_rng(RANDOM_SEED)

    times_out_jd, times_tcb_jd, gost = read_gost_times(GOST_CSV, OUTPUT_TIME_SCALE)
    n_ast = int(len(times_out_jd))
    if n_ast <= 0:
        raise ValueError("No observing epochs were found in the GOST file.")

    t_ref_jd = choose_t_ref(times_out_jd)
    ep1a = math.floor(t_ref_jd)
    ep1b = t_ref_jd - ep1a

    star = get_star_at_tref(t_ref_jd)
    ra00 = float(star["ra00_rad"])
    dec00 = float(star["dec00_rad"])
    mu_a = float(star["mu_alpha_star_masyr"])
    mu_d = float(star["mu_delta_masyr"])
    plx_mas = float(star["parallax_mas"])
    Gmag = float(star["Gmag"])
    Mstar = float(star["Mstar_Msun"])

    for pl in PLANETS:
        validate_planet(pl)

    sigma_alpha_mas, sigma_delta_mas, error_info = make_epoch_errors(n_ast, Gmag, rng)

    loaded_kernels = load_spice_kernels(GAIA_ROOT)

    dalpha_obs = np.zeros(n_ast, dtype=float)
    ddelta_obs = np.zeros(n_ast, dtype=float)
    dalpha_true = np.zeros(n_ast, dtype=float)
    ddelta_true = np.zeros(n_ast, dtype=float)
    pob = np.zeros((n_ast, 3), dtype=float)
    vob = np.zeros((n_ast, 3), dtype=float)
    observer_targets = []

    planet_names = [str(pl["name"]) for pl in PLANETS]
    planet_scales = {str(pl["name"]): planet_scale(pl, Mstar) for pl in PLANETS}
    planet_taus = {str(pl["name"]): planet_tau_at_tref(pl, t_ref_jd) for pl in PLANETS}

    reflex_dx_by_pl = {name: np.zeros(n_ast, dtype=float) for name in planet_names}
    reflex_dy_by_pl = {name: np.zeros(n_ast, dtype=float) for name in planet_names}
    rel_dx_by_pl = {name: np.zeros(n_ast, dtype=float) for name in planet_names}
    rel_dy_by_pl = {name: np.zeros(n_ast, dtype=float) for name in planet_names}
    total_reflex_dx = np.zeros(n_ast, dtype=float)
    total_reflex_dy = np.zeros(n_ast, dtype=float)

    debug_rows = []

    try:
        for i, t_jd in enumerate(times_out_jd):
            dt_yr = (t_jd - t_ref_jd) / 365.25

            dx_star_mas = mu_a * dt_yr
            dy_star_mas = mu_d * dt_yr

            row_extra = {}
            for pl in PLANETS:
                name = str(pl["name"])
                dxs, dys, dxr, dyr, _scale = orbit_offsets_for_planet(
                    t_jd=t_jd,
                    t_ref_jd=t_ref_jd,
                    plx_mas=plx_mas,
                    Mstar_Msun=Mstar,
                    planet=pl,
                    cached_scale=planet_scales[name],
                    cached_tau=planet_taus[name],
                )
                dx_star_mas += dxs
                dy_star_mas += dys
                reflex_dx_by_pl[name][i] = dxs
                reflex_dy_by_pl[name][i] = dys
                rel_dx_by_pl[name][i] = dxr
                rel_dy_by_pl[name][i] = dyr
                total_reflex_dx[i] += dxs
                total_reflex_dy[i] += dys
                row_extra[f"reflex_{name}_alpha_mas"] = dxs
                row_extra[f"reflex_{name}_delta_mas"] = dys
                row_extra[f"relative_{name}_alpha_mas"] = dxr
                row_extra[f"relative_{name}_delta_mas"] = dyr

            # Convert tangent-plane offsets to spherical sky coordinates.
            # dx_star_mas is Delta alpha* [mas]; divide by cos(dec00) to obtain Delta alpha.
            ra_pre = ra00 + (dx_star_mas * MAS_TO_RAD) / np.cos(dec00)
            dec_pre = dec00 + dy_star_mas * MAS_TO_RAD

            et = jd_to_et_seconds(t_jd, OUTPUT_TIME_SCALE)
            r_au, v_kms, obs_target = observer_state_ssb(et)
            pob[i, :] = r_au
            vob[i, :] = v_kms
            observer_targets.append(obs_target)

            # Parallax displacement and optional first-order velocity aberration.
            p_dir = s2c(ra_pre, dec_pre)
            p_plx = p_dir - (plx_mas * MAS_TO_RAD) * r_au
            p_unit = normalize(p_plx)
            if bool(USE_VOB_ABERRATION):
                p_unit = apply_first_order_aberration(p_unit, v_kms)

            ra_fin, dec_fin = c2s(p_unit)
            dalpha_true[i] = wrap_to_pi(ra_fin - ra00) * np.cos(dec_fin)
            ddelta_true[i] = dec_fin - dec00

            noise_a_rad = rng.normal(0.0, sigma_alpha_mas[i] * MAS_TO_RAD) if ADD_RANDOM_NOISE else 0.0
            noise_d_rad = rng.normal(0.0, sigma_delta_mas[i] * MAS_TO_RAD) if ADD_RANDOM_NOISE else 0.0
            dalpha_obs[i] = dalpha_true[i] + noise_a_rad
            ddelta_obs[i] = ddelta_true[i] + noise_d_rad

            debug_rows.append(dict(
                index=i,
                t_jd_output=times_out_jd[i],
                output_time_scale=OUTPUT_TIME_SCALE,
                t_jd_tcb=times_tcb_jd[i],
                t_jd_tdb=float(make_time(times_out_jd[i], OUTPUT_TIME_SCALE).tdb.jd),
                dalpha_true_rad=dalpha_true[i],
                ddelta_true_rad=ddelta_true[i],
                dalpha_obs_rad=dalpha_obs[i],
                ddelta_obs_rad=ddelta_obs[i],
                sigma_alpha_mas=sigma_alpha_mas[i],
                sigma_delta_mas=sigma_delta_mas[i],
                noise_alpha_mas=noise_a_rad / MAS_TO_RAD,
                noise_delta_mas=noise_d_rad / MAS_TO_RAD,
                total_reflex_alpha_mas=total_reflex_dx[i],
                total_reflex_delta_mas=total_reflex_dy[i],
                pob_x_au=r_au[0],
                pob_y_au=r_au[1],
                pob_z_au=r_au[2],
                vob_x_kms=v_kms[0],
                vob_y_kms=v_kms[1],
                vob_z_kms=v_kms[2],
                observer_target=obs_target,
                **row_extra,
            ))
    finally:
        sp.kclear()

    # Assemble the numerical AST fitting matrix.
    ndim = 11
    matrix = np.zeros((1 + n_ast, ndim), dtype=float)
    matrix[0, 0] = 1.0
    matrix[0, 1] = float(n_ast)
    matrix[0, 2] = float(ep1a)
    matrix[0, 3] = float(ep1b)
    matrix[0, 4] = ra00
    matrix[0, 5] = dec00
    matrix[0, 6] = 1.0 if bool(USE_VOB_ABERRATION) else 0.0

    for i in range(n_ast):
        row = 1 + i
        matrix[row, 0] = times_out_jd[i]
        matrix[row, 1] = dalpha_obs[i]
        matrix[row, 2] = ddelta_obs[i]
        matrix[row, 3] = sigma_alpha_mas[i]
        matrix[row, 4] = sigma_delta_mas[i]
        matrix[row, 5:8] = pob[i, :]
        matrix[row, 8:11] = vob[i, :]

    outdir = Path(OUTPUT_ROOT) / f"{TARGET_NAME}_simulated_ast"
    outdir.mkdir(parents=True, exist_ok=True)

    matrix_dat = outdir / f"{TARGET_NAME}_ast_input.dat"
    matrix_csv = outdir / f"{TARGET_NAME}_ast_input.csv"
    debug_csv = outdir / f"{TARGET_NAME}_ast_debug.csv"
    star_txt = outdir / f"{TARGET_NAME}_star_tref_parameters.txt"
    star_csv = outdir / f"{TARGET_NAME}_star_tref_parameters.csv"
    summary_txt = outdir / f"{TARGET_NAME}_simulation_summary.txt"

    np.savetxt(matrix_dat, matrix, fmt=OUTPUT_FLOAT_FORMAT)
    np.savetxt(matrix_csv, matrix, delimiter=",", fmt=OUTPUT_FLOAT_FORMAT)
    pd.DataFrame(debug_rows).to_csv(debug_csv, index=False)

    star_rows = [
        ("target_name", TARGET_NAME),
        ("t_ref_jd", f"{t_ref_jd:.18f}"),
        ("t_ref_scale", OUTPUT_TIME_SCALE),
        ("ep1a", ep1a),
        ("ep1b", f"{ep1b:.18f}"),
        ("star_source_mode", star["source_mode"]),
        ("ra00_rad", f"{ra00:.18e}"),
        ("dec00_rad", f"{dec00:.18e}"),
        ("mu_alpha_star_masyr", f"{mu_a:.18e}"),
        ("mu_delta_masyr", f"{mu_d:.18e}"),
        ("parallax_mas", f"{plx_mas:.18e}"),
        ("rv_sys_kms", f"{float(star['rv_sys_kms']):.18e}"),
        ("Gmag", f"{Gmag:.18e}"),
        ("Mstar_Msun", f"{Mstar:.18e}"),
        ("use_aberration", int(bool(USE_VOB_ABERRATION))),
        ("output_time_scale", OUTPUT_TIME_SCALE),
    ]
    write_key_value_txt(star_txt, star_rows)
    dataframe_from_key_values(star_rows).to_csv(star_csv, index=False)

    noise_alpha_mas = (dalpha_obs - dalpha_true) / MAS_TO_RAD
    noise_delta_mas = (ddelta_obs - ddelta_true) / MAS_TO_RAD
    total_stats = summarize_signal_stats(total_reflex_dx, total_reflex_dy)
    sigma2d_mean = float(np.mean(np.hypot(sigma_alpha_mas, sigma_delta_mas)))
    noise2d_rms = float(np.sqrt(np.mean(noise_alpha_mas**2 + noise_delta_mas**2)))

    summary_lines = []
    summary_lines.append("=" * 72)
    summary_lines.append(f"{TARGET_NAME} Gaia-like AST simulation summary")
    summary_lines.append("=" * 72)
    summary_lines.append(f"N_AST = {n_ast}")
    span_days = float(np.ptp(times_out_jd))
    summary_lines.append(f"observing_span_days = {span_days:.9f}")
    summary_lines.append(f"observing_span_years = {span_days / 365.25:.9f}")
    summary_lines.append(f"ADD_RANDOM_NOISE = {ADD_RANDOM_NOISE}")
    summary_lines.append(f"t_ref ({OUTPUT_TIME_SCALE.upper()}) = {t_ref_jd:.18f}")
    summary_lines.append(f"row0 = [1, {n_ast}, {ep1a}, {ep1b:.18f}, {ra00:.18e}, {dec00:.18e}, {int(bool(USE_VOB_ABERRATION))}, 0, 0, 0, 0]")
    summary_lines.append(f"observer targets used = {sorted(set(observer_targets))}")
    summary_lines.append(f"number of loaded SPICE kernels = {len(loaded_kernels)}")
    summary_lines.append("")
    summary_lines.append("[Stellar parameters at t_ref]")
    for key, value in star_rows:
        summary_lines.append(f"{key} = {value}")
    summary_lines.append("")
    summary_lines.append("[Error model]")
    summary_lines.append(f"ERROR_MODE = {ERROR_MODE}")
    for key, value in error_info.items():
        summary_lines.append(f"{key} = {value}")
    summary_lines.append(f"mean sigma_alpha* (mas) = {float(np.mean(sigma_alpha_mas)):.9f}")
    summary_lines.append(f"mean sigma_delta  (mas) = {float(np.mean(sigma_delta_mas)):.9f}")
    summary_lines.append(f"mean 2D sigma      (mas) = {sigma2d_mean:.9f}")
    summary_lines.append(f"realized noise RMS alpha* (mas) = {float(np.sqrt(np.mean(noise_alpha_mas**2))):.9f}")
    summary_lines.append(f"realized noise RMS delta  (mas) = {float(np.sqrt(np.mean(noise_delta_mas**2))):.9f}")
    summary_lines.append(f"realized noise RMS 2D     (mas) = {noise2d_rms:.9f}")
    summary_lines.append("")
    summary_lines.append("[Total planet-induced stellar reflex signal]")
    for key, value in total_stats.items():
        summary_lines.append(f"{key} = {value:.9f}")
    summary_lines.append(f"SNR_rms_2D = {total_stats['rms_2d_mas'] / max(sigma2d_mean, 1e-30):.9f}")
    summary_lines.append(f"SNR_peakmax = {total_stats['max_rho_mas'] / max(sigma2d_mean, 1e-30):.9f}")

    for pl in PLANETS:
        name = str(pl["name"])
        scale = planet_scales[name]
        stats = summarize_signal_stats(reflex_dx_by_pl[name], reflex_dy_by_pl[name])
        summary_lines.append("")
        summary_lines.append(f"[Planet {name}]")
        summary_lines.append(f"period_coverage_fraction = {span_days / float(pl['P_day']):.9f}")
        summary_lines.append(f"omega_deg = {pl['omega_deg']}")
        summary_lines.append(f"Omega_deg = {pl['Omega_deg']}")
        summary_lines.append(f"phase_parameter = {'tau_frac' if 'tau_frac' in pl else 'T0_jd'}")
        summary_lines.append(f"mass_parameter = {'Mp_jup' if 'Mp_jup' in pl else 'K_mps'}")
        summary_lines.append(f"tau_at_t_ref = {planet_taus[name]:.18f}")
        summary_lines.append(f"Mp_jup = {scale['Mp_jup']:.12f}")
        summary_lines.append(f"a_rel_au = {scale['a_rel_au']:.12f}")
        summary_lines.append(f"a_star_au = {scale['a_star_au']:.12f}")
        summary_lines.append(f"omega_deg_convention = companion-relative-to-host-star")
        for key, value in stats.items():
            summary_lines.append(f"{key} = {value:.9f}")

    summary_lines.append("")
    summary_lines.append("[Output files]")
    summary_lines.append(f"matrix_dat = {matrix_dat}")
    summary_lines.append(f"matrix_csv = {matrix_csv}")
    summary_lines.append(f"debug_csv = {debug_csv}")
    summary_lines.append(f"star_txt = {star_txt}")
    summary_lines.append(f"star_csv = {star_csv}")
    summary_lines.append(f"summary_txt = {summary_txt}")

    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print("\n".join(summary_lines))


if __name__ == "__main__":
    run_simulation()
