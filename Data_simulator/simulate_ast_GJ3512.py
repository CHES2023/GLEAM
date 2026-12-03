# -*- coding: utf-8 -*-
"""
simulate_gaia_ast_GJ3512_corrected.py

GJ 3512 revision: Morales et al. (2025), A&A 700, A242, Table 4
and Table 13. RV conjunction epochs are converted using the RadVel
convention; the AST forward model matches the GLEAM AST_RV branch.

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
        col11 covariance(Delta alpha*, Delta delta) [mas^2], zero here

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
import erfa  # installed as a dependency of Astropy; SOFA-compatible routines


# =============================================================================
# 01. USER CONFIGURATION
# =============================================================================

# Target identifier used in output filenames.
TARGET_NAME = "GJ3512"

# SPICE kernel directory (searched recursively).
# Accepted suffixes: .bsp, .tpc, .tls, .tf, .tm, .bc, .bpc.
GAIA_ROOT = r"D:\Software\Python\PythonFile\simulateAstData\Gaia"

# GOST observing epochs; a barycentric TCB time column is required.
# https://gaia.esac.esa.int/gost/
# The time-column name must contain both:
#     ObservationTimeAtBarycentre
#     TCB
GOST_CSV = r"D:\Software\Python\PythonFile\simulateAstData\gost_GJ3512.csv"

# Output directory:
#     OUTPUT_ROOT / f"{TARGET_NAME}_simulated_ast_corrected"
OUTPUT_ROOT = r"D:\Software\Python\PythonFile\simulateAstData"

# Random seed for reproducible noise realizations.
RANDOM_SEED = 60

# Time scale of the output epochs and t_ref.
# Use "tcb" for Gaia barycentric epochs or "tdb" as required by the fit.
# SPICE ephemerides are evaluated in TDB/ET.
OUTPUT_TIME_SCALE = "tdb"  # Assume published RV BJD is TDB; verify RV input scale.

# Astrometric reference epoch.
# Specify a JD to fix t_ref.
# None selects the midpoint of the GOST epochs in OUTPUT_TIME_SCALE.
T_REF_JD = 2457870.258347394876
T_REF_SCALE = "tcb"

# Reference-epoch stellar astrometry:
#   True: use STAR_TREF, which must be defined at t_ref.
#   False: propagate INIT_STAR from its catalog epoch to t_ref.
USE_DIRECT_STAR_AT_TREF = False

# Observer-velocity aberration (SOFA/ERFA, matching GLEAM AST_RV).
# True uses ERFA ab (SOFA iauAb), matching that branch; False disables it.
# Use the same aberration setting in the fitting model.
USE_VOB_ABERRATION = True

# -----------------------------------------------------------------------------
# Stellar astrometry at the reference epoch
# Used only when USE_DIRECT_STAR_AT_TREF = True.
# -----------------------------------------------------------------------------
STAR_TREF = {
    # Reference ICRS coordinate at t_ref [rad].
    "ra00_rad": 5.69573781067149,
    "dec00_rad": -0.22311158983933246,

    # Proper motion at t_ref. The RA component is mu_alpha* = mu_alpha cos(delta).
    "mu_alpha_star_masyr": 94.112,
    "mu_delta_masyr": -0.463,

    # Parallax, systemic radial velocity, Gaia G magnitude, and stellar mass.
    "parallax_mas": 24.5275,
    "rv_sys_kms": -12.45,
    "Gmag": 6.568,
    "Mstar_Msun": 1.32,
}

# -----------------------------------------------------------------------------
# Catalog astrometry for propagation to the reference epoch
# Used only when USE_DIRECT_STAR_AT_TREF = False.
# Use this mode when propagating catalog-epoch astrometry.
# -----------------------------------------------------------------------------
INIT_STAR = {
    # Catalog reference epoch (J2016.0 for Gaia EDR3/DR3).
    "epoch_format": "jyear",
    "epoch_value": 2016.0,
    "epoch_scale": "tcb",

    # ICRS coordinate at the catalog epoch.
    # Numeric coordinates are in degrees; sexagesimal strings are also accepted,
    # e.g. ra_init="08h41m19.58s", dec_init="+59d29m29.97s".
    "ra_init": 130.331590389547,
    "dec_init": 59.49165865053633,

    # Proper motion. The RA component must be mu_alpha* = mu_alpha cos(delta).
    "pm_ra_star_masyr": -260.27618577042017,
    "pm_dec_masyr": -1279.5622335452344,

    # Parallax, systemic radial velocity, Gaia G magnitude, and stellar mass.
    "parallax_mas": 105.29350582131478,
    "rv_sys_kms": 7.132652,
    "Gmag": 13.082282,
    "Mstar_Msun": 0.123,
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
# Morales et al. (2025), Table 4 uses RV conjunction epochs (juliet/RadVel).
# The paper labels the epochs BJD without specifying a time scale; TDB is
# assumed here for both the published epochs and the joint RV time series.
# Keep the original physical reference epoch (T_REF_SCALE = "tcb").
PHASE_TIME_SCALE = "tdb"


def conjunction_to_periastron(tc_jd: float, P_day: float, e: float,
                              omega_rv_deg: float) -> float:
    """RadVel timetrans_to_timeperi convention; use RV omega, NOT relative omega."""
    f = math.pi / 2.0 - math.radians(omega_rv_deg)
    E = 2.0 * math.atan(math.sqrt((1.0 - e) / (1.0 + e)) * math.tan(f / 2.0))
    M = E - e * math.sin(E)
    return tc_jd - P_day * M / (2.0 * math.pi)


PLANETS = [
    dict(
        name="b",
        P_day=203.109,
        e=0.4279,
        omega_deg=(126.80 + 180.0) % 360.0,
        T0_jd=conjunction_to_periastron(2457739.51, 203.109, 0.4279, 126.80),
        K_mps=71.28,
        cosi=np.cos(np.deg2rad(36.0)),
        Omega_deg=142.5,
    ),
    dict(
        name="c",
        P_day=2354.0,
        e=0.089,
        omega_deg=(50.0 + 180.0) % 360.0,
        T0_jd=conjunction_to_periastron(2457339.0, 2354.0, 0.089, 50.0),
        K_mps=28.02,
        cosi=np.cos(np.deg2rad(36.0)),
        Omega_deg=142.5,
    ),
    # Optional companion specified by mass and phase (inactive example).
    # dict(
    #     name="d",
    #     P_day=310.9,
    #     e=0.07,
    #     omega_deg=-29.01,
    #     tau_frac=0.35,
    #     Mp_jup=0.74,
    #     cosi=np.cos(np.deg2rad(89.15)),
    #     Omega_deg=181.27,
    # ),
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
            # Match GLEAM AST_RV: propagate the single-star position with
            # SOFA iauPmsafe (ERFA pmsafe), then add reflex offsets.
            ep2a = math.floor(t_jd)
            ep2b = t_jd - ep2a
            ra_pm, dec_pm, *_ = erfa.pmsafe(
                ra00, dec00, mu_a * MAS_TO_RAD / math.cos(dec00),
                mu_d * MAS_TO_RAD, plx_mas / 1000.0,
                float(star["rv_sys_kms"]), ep1a, ep1b, ep2a, ep2b,
            )
            dx_star_mas = 0.0
            dy_star_mas = 0.0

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

            # Match GLEAM AST_RV: use the propagated declination for the
            # tangent-plane conversion (dx is Delta alpha*).
            ra_pre = ra_pm + (dx_star_mas * MAS_TO_RAD) / np.cos(dec_pm)
            dec_pre = dec_pm + dy_star_mas * MAS_TO_RAD

            et = jd_to_et_seconds(t_jd, OUTPUT_TIME_SCALE)
            r_au, v_kms, obs_target = observer_state_ssb(et)
            pob[i, :] = r_au
            vob[i, :] = v_kms
            observer_targets.append(obs_target)

            # Parallax displacement and optional SOFA/ERFA velocity aberration.
            p_dir = s2c(ra_pre, dec_pre)
            p_plx = p_dir - (plx_mas * MAS_TO_RAD) * r_au
            p_unit = normalize(p_plx)
            if bool(USE_VOB_ABERRATION):
                # Match the AST_RV C implementation, including its use of
                # observer barycentric distance as the iauAb distance argument.
                beta = np.asarray(v_kms, dtype=float) / C_KMS
                bm1 = math.sqrt(max(0.0, 1.0 - float(np.dot(beta, beta))))
                p_unit = erfa.ab(p_unit, beta, float(np.linalg.norm(r_au)), bm1)

            ra_fin, dec_fin = c2s(p_unit)
            dalpha_true[i] = wrap_to_pi(ra_fin - ra00) * np.cos(dec_fin)
            ddelta_true[i] = dec_fin - dec00

            noise_a_rad = rng.normal(0.0, sigma_alpha_mas[i] * MAS_TO_RAD)
            noise_d_rad = rng.normal(0.0, sigma_delta_mas[i] * MAS_TO_RAD)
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
    ndim = 12  # GLEAM covariance-enabled AST format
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
        matrix[row, 11] = 0.0  # independent coordinate noise, mas^2

    outdir = Path(OUTPUT_ROOT) / f"{TARGET_NAME}_simulated_ast_corrected"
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
    summary_lines.append(f"t_ref ({OUTPUT_TIME_SCALE.upper()}) = {t_ref_jd:.18f}")
    summary_lines.append(f"row0 = [1, {n_ast}, {ep1a}, {ep1b:.18f}, {ra00:.18e}, {dec00:.18e}, {int(bool(USE_VOB_ABERRATION))}, 0, 0, 0, 0, 0]")
    summary_lines.append("AST column 12 = within-epoch covariance (mas^2), zero")
    summary_lines.append("Forward model = ERFA pmsafe + parallax + optional ERFA ab (AST_RV convention)")
    summary_lines.append("Source = Morales et al. (2025), A&A 700, A242, Tables 4 and 13")
    summary_lines.append(f"PHASE_TIME_SCALE = {PHASE_TIME_SCALE}; published BJD assumed TDB")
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
        summary_lines.append(f"phase_parameter = {'tau_frac' if 'tau_frac' in pl else 'T0_jd'}")
        summary_lines.append(f"mass_parameter = {'Mp_jup' if 'Mp_jup' in pl else 'K_mps'}")
        if "T0_jd" in pl:
            summary_lines.append(f"T_peri_jd ({PHASE_TIME_SCALE.upper()}) = {pl['T0_jd']:.12f}")
        summary_lines.append(f"P_day = {pl['P_day']}")
        summary_lines.append(f"e = {pl['e']}")
        summary_lines.append(f"omega_rel_deg = {pl['omega_deg']}")
        summary_lines.append(f"omega_rv_deg = {(pl['omega_deg'] + 180.0) % 360.0}")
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
