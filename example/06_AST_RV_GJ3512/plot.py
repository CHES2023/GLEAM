# -*- coding: utf-8 -*-


import os
import math
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator, ScalarFormatter


# ============================================================
# 1) 用户配置区：一般只需要改这里
# ============================================================

INPUT_DAT = "./input.dat"
INPUT_INI = "./input.ini"
CHAIN_FILE = "./chains/chain7.dat"

OUT_RV_FIG = "rv_fit.png"
OUT_AST_FIG = "astrometry_fit.png"
OUT_PARAM_CSV = "bestfit_sampled_parameters.csv"

# 采样参数个数：当前为双行星 RV+2D AST，新 AST_RV 模型为 21 个参数
N_PAR = 21

# burn-in 后样本用于 median/16%/84% 分位数
BURNIN_FRACTION = 0.6

# 你的链文件约定：第三倒数列是 log-likelihood，最后两列通常是迭代计数和接受步数
LOGLIKE_COL_FROM_END = 3
BESTFIT_USE_AFTER_BURNIN = True

# 为了避免超大 chain 文件导致内存/分位数计算很慢，最多保留这么多 burn-in 后样本用于统计量。
# best-fit 仍然扫描全链，不受这个限制。
MAX_SUMMARY_SAMPLES = 200000

# 模型曲线采样点数。一般 800--2000 已经足够平滑，太大会拖慢保存图片。
N_RV_FINE = 2000
N_PHASE_FINE = 1000

# AST forward model must match the C likelihood. Requires pyerfa (import erfa).
USE_SOFA_PMSAFE = True

# 新 AST_RV 模型的 tau_frac 定义在 input.dat 第一行 ep1a+ep1b。
# 保留该变量只是为了少改主流程；当前模型应固定使用 "ep1"。
T0_ORB_MODE = "ep1"

# Gaia pmra 通常是 mu_alpha*，即已经乘了 cos(delta)
PMRA_IS_MU_ALPHA_STAR = True

# RV jitter 若采样到负值，绘图时按 0 处理
CLIP_NEGATIVE_JITTER = True

# 参数名与列号。若 C 代码参数顺序改变，只需要同步修改这里。
PARAMETER_SPECS = [
    ("P1_day", 0, "plain"),
    ("e1", 1, "plain"),
    ("K1_mps", 2, "plain"),
    ("tau1_frac", 3, "plain"),
    ("omega1_planet_deg", 4, "angle_deg"),
    ("cosi1", 5, "plain"),
    ("Omega1_deg", 6, "angle_deg"),
    ("P2_day", 7, "plain"),
    ("e2", 8, "plain"),
    ("K2_mps", 9, "plain"),
    ("tau2_frac", 10, "plain"),
    ("omega2_planet_deg", 11, "angle_deg"),
    ("cosi2", 12, "plain"),
    ("Omega2_deg", 13, "angle_deg"),
    ("dra0_mas", 14, "plain"),
    ("ddec0_mas", 15, "plain"),
    ("pmra_masyr", 16, "plain"),
    ("pmdec_masyr", 17, "plain"),
    ("parallax_mas", 18, "plain"),
    ("rv_offset_0_mps", 19, "plain"),
    ("rv_jitter_mps", 20, "plain"),
]

INCLUDE_DERIVED_ALPHA_MAS = True


# ============================================================
# 2) 常数与基础函数
# ============================================================

PI = np.pi
D2PI = 2.0 * np.pi
DAS2R = np.deg2rad(1.0 / 3600.0)       # arcsec -> rad
RAD2MAS = (180.0 / np.pi) * 3600.0 * 1000.0
MAS2RAD = 1e-3 * DAS2R
AU_M = 149597870700.0


def die(msg):
    raise RuntimeError("\n[ERROR] " + str(msg) + "\n")


def ensure_file(path, desc):
    if not os.path.exists(path):
        die(f"Cannot find {desc}: {path}")


def wrap_to_pi(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def s2c(ra, dec):
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    cr = np.cos(ra)
    sr = np.sin(ra)
    cd = np.cos(dec)
    sd = np.sin(dec)
    return np.column_stack((cd * cr, cd * sr, sd))


def c2s(p):
    p = np.asarray(p, dtype=float)
    x = p[:, 0]
    y = p[:, 1]
    z = p[:, 2]
    rxy = np.hypot(x, y)
    ra = np.arctan2(y, x) % D2PI
    dec = np.arctan2(z, rxy)
    return ra, dec


def kepler_E(M, e, tol=1e-11, max_iter=60):
    """Vectorized Newton solver for eccentric anomaly."""
    M = np.asarray(M, dtype=float)
    e = float(e)

    if not np.isfinite(e) or e < 0.0 or e >= 1.0:
        # 绘图脚本不负责修复非法 e；返回 NaN 可让问题更明显。
        return np.full_like(M, np.nan, dtype=float)

    # 对高偏心率用 pi 作为更稳的初值；低偏心率直接用 M。
    E = np.where(e < 0.8, M.copy(), np.full_like(M, np.pi, dtype=float))
    for _ in range(max_iter):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        fp = np.where(np.abs(fp) < 1e-14, 1e-14, fp)
        dE = -f / fp
        E = E + dE
        if np.nanmax(np.abs(dE)) < tol:
            break
    return E


def true_anomaly(E, e):
    e = float(e)
    s = np.sqrt(1.0 + e) * np.sin(E / 2.0)
    c = np.sqrt(1.0 - e) * np.cos(E / 2.0)
    return 2.0 * np.arctan2(s, c)


def calc_rv_from_elements(t_rel_day, P_day, e, K_mps, tau_frac, omega_rad):
    t_rel_day = np.asarray(t_rel_day, dtype=float)
    M = D2PI * float(tau_frac) + D2PI * t_rel_day / float(P_day)
    M = np.mod(M, D2PI)
    E = kepler_E(M, e)
    nu = true_anomaly(E, e)
    return float(K_mps) * (np.cos(nu + float(omega_rad)) + float(e) * np.cos(float(omega_rad)))


def omega_to_rad(x):
    """The AST_RV C likelihood always samples omega and Omega in degrees."""
    return np.deg2rad(float(x))


def stellar_reflex_omega(omega_planet_rad):
    """README: sampled omega is companion-relative; RV/AST use stellar reflex direction."""
    return float(omega_planet_rad) + np.pi


def angle_column_to_deg(values):
    return np.mod(np.asarray(values, dtype=float), 360.0)


def transform_column(values, kind):
    if kind == "angle_deg":
        return angle_column_to_deg(values)
    if kind == "plain":
        return np.asarray(values, dtype=float)
    die(f"Unknown transform kind: {kind}")


def alpha_mas_from_K(K_mps, P_day, e, cosi, plx_mas):
    """a_star = K P sqrt(1-e^2)/(2pi sin i)，alpha(mas)=a_star(AU)*parallax(mas)."""
    cosi = float(cosi)
    s2 = 1.0 - cosi * cosi
    sini = math.sqrt(s2) if s2 > 0.0 else 1e-12
    P_sec = float(P_day) * 86400.0
    fac = math.sqrt(max(0.0, 1.0 - float(e) * float(e)))
    a_star_m = float(K_mps) * P_sec * fac / (D2PI * sini)
    return (a_star_m / AU_M) * float(plx_mas)


def thiele_innes(alpha_mas, cosi, Omega_rad, omega_rad):
    cosOg = math.cos(float(Omega_rad))
    sinOg = math.sin(float(Omega_rad))
    coso = math.cos(float(omega_rad))
    sino = math.sin(float(omega_rad))
    cosi = float(cosi)

    A = alpha_mas * (coso * cosOg - sino * sinOg * cosi)
    B = alpha_mas * (coso * sinOg + sino * cosOg * cosi)
    F = alpha_mas * (-sino * cosOg - coso * sinOg * cosi)
    G = alpha_mas * (-sino * sinOg + coso * cosOg * cosi)
    return A, B, F, G


# ============================================================
# 3) 链文件：流式读取，避免卡在超大 chain 上
# ============================================================

def iter_numeric_chain_rows(chain_path, n_par=N_PAR):
    with open(chain_path, "r", encoding="utf-8", errors="ignore") as f:
        for iline, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                vals = [float(x) for x in s.split()]
            except ValueError:
                continue
            if len(vals) != n_par + 3:
                die(f"Chain row {iline}: expected {n_par+3} columns, got {len(vals)}")
            yield iline, vals


def count_chain_rows(chain_path, n_par=N_PAR):
    n = 0
    ncol = None
    for _iline, vals in iter_numeric_chain_rows(chain_path, n_par=n_par):
        if ncol is None:
            ncol = len(vals)
        # 不强制所有行列数完全相同，只要前 n_par 和 logL 列存在即可。
        n += 1
    if n == 0:
        die(f"No valid numeric samples found in chain file: {chain_path}")
    return n, ncol


def select_sample_indices(n_total, burn_start, max_keep):
    n_after = max(0, n_total - burn_start)
    if n_after <= 0:
        return set([n_total - 1])
    if n_after <= max_keep:
        return set(range(burn_start, n_total))
    # 均匀抽取，不随机，保证每次运行结果一致。
    idx = np.linspace(burn_start, n_total - 1, int(max_keep), dtype=int)
    return set(int(x) for x in idx)


def export_parameter_summary_csv(chain_path, out_csv, n_par=N_PAR):
    ensure_file(chain_path, "chain file")

    n_total, ncol_first = count_chain_rows(chain_path, n_par=n_par)
    burn_start = int(math.floor(n_total * float(BURNIN_FRACTION)))
    burn_start = min(max(0, burn_start), n_total - 1)
    keep_indices = select_sample_indices(n_total, burn_start, MAX_SUMMARY_SAMPLES)

    best_row = None
    best_idx = None
    best_logl = -np.inf
    have_logl = False

    summary_rows = []
    global_idx = -1

    for _iline, vals in iter_numeric_chain_rows(chain_path, n_par=n_par):
        global_idx += 1
        ncol = len(vals)
        logl_col = ncol - LOGLIKE_COL_FROM_END

        use_for_best = (not BESTFIT_USE_AFTER_BURNIN) or (global_idx >= burn_start)
        if logl_col >= n_par and logl_col < ncol:
            ll = vals[logl_col]
            if np.isfinite(ll) and np.all(np.isfinite(vals[:n_par])) and use_for_best and ll > best_logl:
                best_logl = ll
                best_row = vals[:]
                best_idx = global_idx
                have_logl = True
        elif use_for_best:
            # 没有 logL 列时，保留最后一个 burn-in 后样本作为 best
            best_row = vals[:]
            best_idx = global_idx

        if global_idx in keep_indices and np.isfinite(vals[logl_col]) and np.all(np.isfinite(vals[:n_par])):
            summary_rows.append(vals[:n_par])

    if best_row is None:
        die("Could not select a best-fit row from chain.")
    if not summary_rows:
        summary_rows = [best_row[:n_par]]

    samples = np.asarray(summary_rows, dtype=float)
    best_par = np.asarray(best_row[:n_par], dtype=float)

    rows = []
    for name, idx, kind in PARAMETER_SPECS:
        if idx >= n_par:
            continue
        vals = transform_column(samples[:, idx], kind)
        best_val = transform_column(np.array([best_par[idx]]), kind)[0]
        rows.append({
            "parameter": name,
            "best": float(best_val),
            "median_after_burnin": float(np.nanmedian(vals)),
            "p16_after_burnin": float(np.nanpercentile(vals, 16.0)),
            "p84_after_burnin": float(np.nanpercentile(vals, 84.0)),
        })

    if INCLUDE_DERIVED_ALPHA_MAS and n_par >= 19:
        alpha1 = np.array([
            alpha_mas_from_K(K, P, e, ci, plx)
            for P, e, K, ci, plx in zip(samples[:, 0], samples[:, 1], samples[:, 2], samples[:, 5], samples[:, 18])
        ], dtype=float)
        alpha2 = np.array([
            alpha_mas_from_K(K, P, e, ci, plx)
            for P, e, K, ci, plx in zip(samples[:, 7], samples[:, 8], samples[:, 9], samples[:, 12], samples[:, 18])
        ], dtype=float)
        best_alpha1 = alpha_mas_from_K(best_par[2], best_par[0], best_par[1], best_par[5], best_par[18])
        best_alpha2 = alpha_mas_from_K(best_par[9], best_par[7], best_par[8], best_par[12], best_par[18])
        for name, vals, bval in [
            ("alpha_ast1_mas_from_K", alpha1, best_alpha1),
            ("alpha_ast2_mas_from_K", alpha2, best_alpha2),
        ]:
            rows.append({
                "parameter": name,
                "best": float(bval),
                "median_after_burnin": float(np.nanmedian(vals)),
                "p16_after_burnin": float(np.nanpercentile(vals, 16.0)),
                "p84_after_burnin": float(np.nanpercentile(vals, 84.0)),
            })

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["parameter", "best", "median_after_burnin", "p16_after_burnin", "p84_after_burnin"],
        )
        writer.writeheader()
        writer.writerows(rows)

    if have_logl:
        print(f"[PARAM] saved {out_csv} | total={n_total}, used_for_summary={len(summary_rows)}, burn_start={burn_start}, best_row={best_idx}, best_logL={best_logl:.8g}")
    else:
        print(f"[PARAM] saved {out_csv} | total={n_total}, used_for_summary={len(summary_rows)}, burn_start={burn_start}, best_row={best_idx}; no logL column found")

    return best_par, (best_logl if have_logl else None)


# ============================================================
# 4) input.dat 与参数解包
# ============================================================

def read_rv_sys_kms(ini_path):
    ensure_file(ini_path, "input.ini")
    with open(ini_path, encoding="utf-8") as f:
        for raw in f:
            key, sep, value = raw.split("#", 1)[0].partition(":")
            if sep and key.strip() == "rv_sys_kms":
                v = float(value.strip())
                if np.isfinite(v):
                    return v
                break
    die("Missing or invalid rv_sys_kms in input.ini; must match C likelihood.")


def load_input_dat(input_path):
    ensure_file(input_path, "input.dat")

    rows = []
    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            vals = [float(x) for x in s.split()]
            rows.append(vals)

    if not rows:
        die(f"No valid numeric rows found in input.dat: {input_path}")

    ncol = max(len(r) for r in rows)
    if ncol < 12 or any(len(r) != ncol for r in rows):
        die("AST_RV input.dat must have consistent rows with at least 12 columns.")

    mat = np.zeros((len(rows), ncol), dtype=float)
    for i, r in enumerate(rows):
        mat[i, :len(r)] = r

    info = mat[0, :]
    iStart_AST = int(round(info[0]))
    iStart_RV = int(round(info[1]))
    N_source = int(round(info[2]))

    if iStart_AST < 1 or iStart_RV < iStart_AST or iStart_RV > mat.shape[0]:
        die(f"Bad index row in input.dat: iStart_AST={iStart_AST}, iStart_RV={iStart_RV}, Nrow={mat.shape[0]}")

    if N_source != 1 or int(round(info[7])) not in (0, 1):
        die("Expected one RV instrument and a 0/1 aberration flag in AST_RV header.")
    ast = mat[iStart_AST:iStart_RV, :]
    rv = mat[iStart_RV:, :] if iStart_RV < mat.shape[0] else np.zeros((0, 11), dtype=float)

    return {
        "mat": mat,
        "info": info,
        "iStart_AST": iStart_AST,
        "iStart_RV": iStart_RV,
        "N_source": N_source,
        "ep1": float(info[3] + info[4]),
        "ep1a": float(info[3]),
        "ep1b": float(info[4]),
        "ra00": float(info[5]),
        "dec00": float(info[6]),
        "use_aberration": int(round(info[7])),
        "rv_sys_kms": read_rv_sys_kms(INPUT_INI),
        "ast": ast,
        "rv": rv,
    }


def unpack_params(pars21):
    (P1, e1, K1, tau1, om1_planet, cosi1, Om1,
     P2, e2, K2, tau2, om2_planet, cosi2, Om2,
     dra0_mas, ddec0_mas,
     pmra_masyr, pmdec_masyr,
     plx_mas,
     off1,
     jit) = pars21

    jit_use = float(jit)
    if CLIP_NEGATIVE_JITTER and jit_use < 0.0:
        jit_use = 0.0

    om1_planet_rad = omega_to_rad(om1_planet)
    om2_planet_rad = omega_to_rad(om2_planet)

    return {
        "P1": float(P1), "e1": float(e1), "K1": float(K1), "tau1": float(tau1),
        "om1_planet": om1_planet_rad, "om1": stellar_reflex_omega(om1_planet_rad),
        "cosi1": float(cosi1), "Omega1": omega_to_rad(Om1),
        "P2": float(P2), "e2": float(e2), "K2": float(K2), "tau2": float(tau2),
        "om2_planet": om2_planet_rad, "om2": stellar_reflex_omega(om2_planet_rad),
        "cosi2": float(cosi2), "Omega2": omega_to_rad(Om2),
        "dra0_mas": float(dra0_mas), "ddec0_mas": float(ddec0_mas),
        "pmra_masyr": float(pmra_masyr), "pmdec_masyr": float(pmdec_masyr),
        "plx_mas": float(plx_mas),
        "offsets": np.array([float(off1)], dtype=float),
        "jit_rv": float(jit_use),
    }


# ============================================================
# 5) PM 传播与模型计算
# ============================================================

def get_erfa():
    if not USE_SOFA_PMSAFE:
        die("Set USE_SOFA_PMSAFE=True to match the AST_RV C likelihood.")
    try:
        import erfa
    except ImportError as exc:
        raise RuntimeError("AST plotting requires pyerfa: python3 -m pip install pyerfa") from exc
    return erfa


def propagate_pm_vectorized(tJD, info, pars):
    ra00 = float(info["ra00"])
    dec00 = float(info["dec00"])
    if abs(math.cos(dec00)) < 1e-12:
        die("cos(dec00) ~ 0")
    ra0 = ra00 + pars["dra0_mas"] * MAS2RAD / math.cos(dec00)
    dec0 = dec00 + pars["ddec0_mas"] * MAS2RAD

    pm_ra = pars["pmra_masyr"] * MAS2RAD
    pm_dec = pars["pmdec_masyr"] * MAS2RAD
    if PMRA_IS_MU_ALPHA_STAR:
        c0 = math.cos(dec0)
        if abs(c0) < 1e-12:
            die("cos(dec0) ~ 0, cannot convert mu_alpha* to d(alpha)/dt")
        pm_ra = pm_ra / c0

    plx_arcsec = pars["plx_mas"] / 1000.0

    erfa = get_erfa()
    tJD = np.asarray(tJD, dtype=float)
    ep2a = np.floor(tJD)
    out = erfa.pmsafe(ra0, dec0, pm_ra, pm_dec, plx_arcsec,
                      info["rv_sys_kms"], info["ep1a"], info["ep1b"],
                      ep2a, tJD - ep2a)
    return np.asarray(out[0]), np.asarray(out[1])


def planet_tangent_signal_mas(t_rel, P, e, tau_frac, A, B, F, G):
    M = D2PI * float(tau_frac) + D2PI * np.asarray(t_rel, dtype=float) / float(P)
    M = np.mod(M, D2PI)
    E = kepler_E(M, e)
    X = np.cos(E) - float(e)
    Y = math.sqrt(max(0.0, 1.0 - float(e) * float(e))) * np.sin(E)
    da_star_mas = B * X + G * Y
    dd_mas = A * X + F * Y
    return da_star_mas, dd_mas


def final_ast_observable_from_tangent(ra_pm, dec_pm, pob, plx_rad, ra00, dec00, da_star_mas, dd_mas, vob, use_aberration):
    cdec = np.cos(dec_pm)
    cdec = np.where(np.abs(cdec) < 1e-12, 1e-12, cdec)
    da_mas = np.asarray(da_star_mas, dtype=float) / cdec

    ra_pm_pl = ra_pm + da_mas * MAS2RAD
    dec_pm_pl = dec_pm + np.asarray(dd_mas, dtype=float) * MAS2RAD

    p_pm_pl = s2c(ra_pm_pl, dec_pm_pl)
    p_all = p_pm_pl - plx_rad * pob
    norm = np.linalg.norm(p_all, axis=1)
    norm = np.where(norm <= 0.0, 1.0, norm)
    p_all = p_all / norm[:, None]

    if use_aberration:
        # Same distance argument and velocity units as iauAb in C.
        beta = vob / 299792.458
        bm1 = np.sqrt(np.maximum(0.0, 1.0 - np.sum(beta * beta, axis=1)))
        p_all = get_erfa().ab(p_all, beta, np.linalg.norm(pob, axis=1), bm1)

    ra_final, dec_final = c2s(p_all)
    dRA = wrap_to_pi(ra_final - ra00)
    obs_a_rad = dRA * np.cos(dec_final)
    obs_d_rad = dec_final - dec00
    return obs_a_rad, obs_d_rad


def compute_astrometry_packs(ast_rows, info, pars, t0_orb):
    if ast_rows.shape[0] == 0:
        return None, None, None, None

    tJD = ast_rows[:, 0]
    t_rel = tJD - float(t0_orb)
    pob = ast_rows[:, 5:8]
    vob = ast_rows[:, 8:11]

    ra00 = float(info["ra00"])
    dec00 = float(info["dec00"])
    plx_rad = (pars["plx_mas"] / 1000.0) * DAS2R

    # 慢步骤只做一次：PM 传播
    ra_pm, dec_pm = propagate_pm_vectorized(tJD, info, pars)

    alpha1_mas = alpha_mas_from_K(pars["K1"], pars["P1"], pars["e1"], pars["cosi1"], pars["plx_mas"])
    alpha2_mas = alpha_mas_from_K(pars["K2"], pars["P2"], pars["e2"], pars["cosi2"], pars["plx_mas"])
    A1, B1, F1, G1 = thiele_innes(alpha1_mas, pars["cosi1"], pars["Omega1"], pars["om1"])
    A2, B2, F2, G2 = thiele_innes(alpha2_mas, pars["cosi2"], pars["Omega2"], pars["om2"])

    da1, dd1 = planet_tangent_signal_mas(t_rel, pars["P1"], pars["e1"], pars["tau1"], A1, B1, F1, G1)
    da2, dd2 = planet_tangent_signal_mas(t_rel, pars["P2"], pars["e2"], pars["tau2"], A2, B2, F2, G2)
    z = np.zeros_like(tJD, dtype=float)

    def make_pack(da_mas, dd_mas):
        ma, md = final_ast_observable_from_tangent(ra_pm, dec_pm, pob, plx_rad, ra00, dec00, da_mas, dd_mas, vob, info["use_aberration"])
        return {
            "tJD": tJD,
            "t_rel": t_rel,
            "obs_a_rad": ast_rows[:, 1],
            "obs_d_rad": ast_rows[:, 2],
            "sig_a_mas": ast_rows[:, 3],
            "sig_d_mas": ast_rows[:, 4],
            "cov_ad_mas2": ast_rows[:, 11],
            "model_a_rad": ma,
            "model_d_rad": md,
        }

    pack_none = make_pack(z, z)
    pack_p1 = make_pack(da1, dd1)
    pack_p2 = make_pack(da2, dd2)
    pack_both = make_pack(da1 + da2, dd1 + dd2)
    return pack_none, pack_p1, pack_p2, pack_both


def compute_rv_models(rv_rows, t0_orb, pars):
    if rv_rows.shape[0] == 0:
        return None

    tJD = rv_rows[:, 0]
    rv_obs = rv_rows[:, 1]
    rv_err = rv_rows[:, 2]
    inst = rv_rows[:, 3]
    inst_i = np.clip(np.floor(inst + 0.5).astype(int), 0, len(pars["offsets"]) - 1)
    offsets = pars["offsets"][inst_i]

    t_rel = tJD - float(t0_orb)
    rv1 = calc_rv_from_elements(t_rel, pars["P1"], pars["e1"], pars["K1"], pars["tau1"], pars["om1"])
    rv2 = calc_rv_from_elements(t_rel, pars["P2"], pars["e2"], pars["K2"], pars["tau2"], pars["om2"])
    model_total = rv1 + rv2 + offsets
    sig_eff = np.sqrt(np.maximum(0.0, rv_err**2 + pars["jit_rv"]**2))

    return {
        "tJD": tJD,
        "t_rel": t_rel,
        "rv_obs": rv_obs,
        "rv_err": rv_err,
        "sig_eff": sig_eff,
        "inst": inst_i,
        "offsets": offsets,
        "rv1": rv1,
        "rv2": rv2,
        "model_total": model_total,
        "residual": rv_obs - model_total,
    }


# ============================================================
# 6) 绘图
# ============================================================

def phase_grid_model(pars, planet_id):
    phase = np.linspace(0.0, 1.0, N_PHASE_FINE)
    M = D2PI * phase
    if planet_id == 1:
        P, e, K, tau, om = pars["P1"], pars["e1"], pars["K1"], pars["tau1"], pars["om1"]
    else:
        P, e, K, tau, om = pars["P2"], pars["e2"], pars["K2"], pars["tau2"], pars["om2"]
    E = kepler_E(M, e)
    nu = true_anomaly(E, e)
    rv = K * (np.cos(nu + om) + e * math.cos(om))
    return phase, rv


def ast_phase_grid_signal_uas(pars, planet_id):
    phase = np.linspace(0.0, 1.0, N_PHASE_FINE)
    M = D2PI * phase
    if planet_id == 1:
        alpha = alpha_mas_from_K(pars["K1"], pars["P1"], pars["e1"], pars["cosi1"], pars["plx_mas"])
        e, om, cosi, Omega = pars["e1"], pars["om1"], pars["cosi1"], pars["Omega1"]
    else:
        alpha = alpha_mas_from_K(pars["K2"], pars["P2"], pars["e2"], pars["cosi2"], pars["plx_mas"])
        e, om, cosi, Omega = pars["e2"], pars["om2"], pars["cosi2"], pars["Omega2"]
    A, B, F, G = thiele_innes(alpha, cosi, Omega, om)
    E = kepler_E(M, e)
    X = np.cos(E) - e
    Y = math.sqrt(max(0.0, 1.0 - e * e)) * np.sin(E)
    da_uas = (B * X + G * Y) * 1000.0
    dd_uas = (A * X + F * Y) * 1000.0
    return phase, da_uas, dd_uas



PAPER_STYLE_RC = {
    "font.size": 24,
    "axes.labelsize": 24,
    "xtick.labelsize": 19,
    "ytick.labelsize": 19,
    "legend.fontsize": 19,
    "axes.linewidth": 1.9,
    "xtick.major.width": 1.8,
    "ytick.major.width": 1.8,
    "xtick.major.size": 6.5,
    "ytick.major.size": 6.5,
}


def apply_paper_style():
    """Use the same large-font/thick-line style for both output figures."""
    plt.rcParams.update(PAPER_STYLE_RC)


def apply_full_jd_xaxis(ax, nbins):
    """Show JD epoch tick labels as full numbers, without scientific notation or offset text."""
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.xaxis.set_major_formatter(formatter)
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)


def plot_rv(rv_pack, pars, t0_orb, outpath):
    if rv_pack is None:
        print("[RV] no RV rows; skipped.")
        return

    t_rel = rv_pack["t_rel"]
    if t_rel.size < 1:
        print("[RV] empty RV rows; skipped.")
        return

    # 使用真实 JD epoch
    t_jd = rv_pack["tJD"]

    t_fine = np.linspace(np.min(t_rel), np.max(t_rel), N_RV_FINE)

    rv_tot_fine = (
        calc_rv_from_elements(
            t_fine,
            pars["P1"], pars["e1"], pars["K1"],
            pars["tau1"], pars["om1"]
        )
        +
        calc_rv_from_elements(
            t_fine,
            pars["P2"], pars["e2"], pars["K2"],
            pars["tau2"], pars["om2"]
        )
    )

    t_fine_jd = t_fine + t0_orb

    phase1 = (pars["tau1"] + t_rel / pars["P1"]) % 1.0
    phase2 = (pars["tau2"] + t_rel / pars["P2"]) % 1.0

    p1_grid, rv1_grid = phase_grid_model(pars, 1)
    p2_grid, rv2_grid = phase_grid_model(pars, 2)

    resid_for_p1 = (
        rv_pack["rv_obs"]
        - (rv_pack["rv2"] + rv_pack["offsets"])
    )

    resid_for_p2 = (
        rv_pack["rv_obs"]
        - (rv_pack["rv1"] + rv_pack["offsets"])
    )

    n_inst = int(np.max(rv_pack["inst"])) + 1

    apply_paper_style()

    fig = plt.figure(figsize=(20.5, 10.0))

    gs = GridSpec(
        2, 2,
        figure=fig,
        height_ratios=[1.0, 1.05],
        width_ratios=[1.0, 1.0],
        hspace=0.28,
        wspace=0.17,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    # Planet 1 phased RV
    ax1.errorbar(
        phase1,
        resid_for_p1,
        yerr=rv_pack["sig_eff"],
        fmt="o",
        ms=6.0,
        capsize=4.0,
        capthick=1.6,
        alpha=0.82,
        color="black",
        ecolor="gray",
        elinewidth=1.6,
        markeredgewidth=1.15,
        label="Data (planet c + offset removed)",
    )

    ax1.plot(
        p1_grid,
        rv1_grid,
        lw=3.0,
        label="Planet b model",
    )

    ax1.set_xlabel("Phase (Planet b)")
    ax1.set_ylabel("RV (m/s)", labelpad=10)
    ax1.set_xlim(-0.02, 1.02)
    ax1.grid(True, alpha=0.25, lw=0.95)

    ax1.legend(
        loc="best",
        frameon=True,
        fancybox=True,
        framealpha=0.92,
    )

    # Planet 2 phased RV
    ax2.errorbar(
        phase2,
        resid_for_p2,
        yerr=rv_pack["sig_eff"],
        fmt="o",
        ms=6.0,
        capsize=4.0,
        capthick=1.6,
        alpha=0.82,
        color="black",
        ecolor="gray",
        elinewidth=1.6,
        markeredgewidth=1.15,
        label="Data (planet b + offset removed)",
    )

    ax2.plot(
        p2_grid,
        rv2_grid,
        lw=3.0,
        label="Planet c model",
    )

    ax2.set_xlabel("Phase (Planet c)")
    ax2.set_ylabel("RV (m/s)", labelpad=10)
    ax2.set_xlim(-0.02, 1.02)
    ax2.grid(True, alpha=0.25, lw=0.95)

    ax2.legend(
        loc="best",
        frameon=True,
        fancybox=True,
        framealpha=0.92,
    )

    # Full RV model
    for inst_id in range(n_inst):

        m = (rv_pack["inst"] == inst_id)

        ax3.errorbar(
            t_jd[m],
            rv_pack["rv_obs"][m],
            yerr=rv_pack["sig_eff"][m],
            fmt="o",
            ms=6.0,
            capsize=4.0,
            capthick=1.6,
            alpha=0.85,
            elinewidth=1.6,
            markeredgewidth=1.15,
            label=f"Instrument {inst_id}",
        )

    ax3.plot(
        t_fine_jd,
        rv_tot_fine + pars["offsets"][0],
        "k-",
        lw=3.1,
        label="Two-planet model",
    )

    rms = float(np.sqrt(np.nanmean(rv_pack["residual"]**2)))

    txt = (
        f"RMS(obs-model) = {rms:.3f} m/s\n"
        f"Jitter used = {pars['jit_rv']:.3f} m/s"
    )

    ax3.text(
        0.015,
        0.95,
        txt,
        transform=ax3.transAxes,
        va="top",
        ha="left",
        fontsize=20,
        bbox=dict(
            facecolor="white",
            alpha=0.78,
            edgecolor="0.75",
            boxstyle="round,pad=0.30",
        ),
    )

    ax3.set_xlabel("JD Epoch")
    ax3.set_ylabel("RV (m/s)", labelpad=10)

    ax3.grid(True, alpha=0.25, lw=0.95)

    ax3.legend(
        ncol=min(4, n_inst + 1),
        loc="lower right",
        frameon=True,
        fancybox=True,
        framealpha=0.92,
    )

    apply_full_jd_xaxis(ax3, nbins=7)

    for ax in (ax1, ax2, ax3):

        for spine in ax.spines.values():
            spine.set_linewidth(1.7)

        ax.tick_params(width=1.6, length=6.0)

    fig.subplots_adjust(
        left=0.069,
        right=0.990,
        top=0.992,
        bottom=0.094,
        wspace=0.17,
        hspace=0.30,
    )

    fig.savefig(outpath, dpi=300)

    plt.close(fig)

    print(f"[RV] saved {outpath}")


def plot_astrometry(pack_none, pack_p1, pack_p2, pack_both, pars, outpath):
    if pack_both is None:
        print("[AST] no AST rows; skipped.")
        return

    t_rel = pack_both["t_rel"]
    t_jd = pack_both["tJD"]

    obs_a_mas = pack_both["obs_a_rad"] * RAD2MAS
    obs_d_mas = pack_both["obs_d_rad"] * RAD2MAS
    err_a_mas = np.maximum(pack_both["sig_a_mas"], 1e-30)
    err_d_mas = np.maximum(pack_both["sig_d_mas"], 1e-30)

    base_a = pack_none["model_a_rad"] * RAD2MAS
    base_d = pack_none["model_d_rad"] * RAD2MAS
    mod_p1_a = pack_p1["model_a_rad"] * RAD2MAS
    mod_p1_d = pack_p1["model_d_rad"] * RAD2MAS
    mod_p2_a = pack_p2["model_a_rad"] * RAD2MAS
    mod_p2_d = pack_p2["model_d_rad"] * RAD2MAS
    mod_both_a = pack_both["model_a_rad"] * RAD2MAS
    mod_both_d = pack_both["model_d_rad"] * RAD2MAS

    sig_p1_a = mod_p1_a - base_a
    sig_p1_d = mod_p1_d - base_d
    sig_p2_a = mod_p2_a - base_a
    sig_p2_d = mod_p2_d - base_d
    sig_both_a = mod_both_a - base_a
    sig_both_d = mod_both_d - base_d

    sig_obs_a = obs_a_mas - base_a
    sig_obs_d = obs_d_mas - base_d

    # Isolated observed astrometric signal for each planet.
    data_p1_a = (sig_obs_a - sig_p2_a) * 1000.0
    data_p1_d = (sig_obs_d - sig_p2_d) * 1000.0
    data_p2_a = (sig_obs_a - sig_p1_a) * 1000.0
    data_p2_d = (sig_obs_d - sig_p1_d) * 1000.0

    err_a = err_a_mas * 1000.0
    err_d = err_d_mas * 1000.0

    ph1_grid, curve_p1_a, curve_p1_d = ast_phase_grid_signal_uas(pars, 1)
    ph2_grid, curve_p2_a, curve_p2_d = ast_phase_grid_signal_uas(pars, 2)

    # Full-model post-fit residual.  There is only one such residual for the
    # two-planet model, so it is plotted once across the full bottom row.
    oc_full_a = (sig_obs_a - sig_both_a) * 1000.0
    oc_full_d = (sig_obs_d - sig_both_d) * 1000.0
    rms_a = float(np.sqrt(np.mean(oc_full_a**2)))
    rms_d = float(np.sqrt(np.mean(oc_full_d**2)))

    apply_paper_style()

    fig = plt.figure(figsize=(20.0, 10.0))
    gs = GridSpec(
        2, 2, figure=fig,
        height_ratios=[2.35, 1.0],
        width_ratios=[1.0, 1.0],
        hspace=0.25, wspace=0.18,
    )

    ax31 = fig.add_subplot(gs[0, 0])
    ax32 = fig.add_subplot(gs[0, 1])
    ax_oc = fig.add_subplot(gs[1, :])

    # Planet 1 sky-plane signal.
    ax31.errorbar(
        data_p1_a, data_p1_d, xerr=err_a, yerr=err_d,
        fmt="o", ms=6.6, capsize=4.4, capthick=1.8, alpha=0.86,
        elinewidth=1.8, markeredgewidth=1.25,
        label="Data (5p and planet c removed)",
    )
    ax31.plot(curve_p1_a, curve_p1_d, lw=3.4, label="Planet b model")
    ax31.scatter([0.0], [0.0], marker="+", s=300, linewidths=2.5,
                 label="Origin", zorder=5)
    ax31.set_xlabel(r"$\Delta \alpha^\ast\ (\mu as)$", labelpad=8)
    ax31.set_ylabel(r"$\Delta \delta\ (\mu as)$", labelpad=12)
    ax31.set_aspect("equal", adjustable="datalim")
    ax31.grid(True, alpha=0.25, lw=1.05)
    ax31.legend(loc="best", frameon=True, fancybox=True, framealpha=0.92)

    # Planet 2 sky-plane signal.
    ax32.errorbar(
        data_p2_a, data_p2_d, xerr=err_a, yerr=err_d,
        fmt="o", ms=6.6, capsize=4.4, capthick=1.8, alpha=0.86,
        elinewidth=1.8, markeredgewidth=1.25,
        label="Data (5p and planet b removed)",
    )
    ax32.plot(curve_p2_a, curve_p2_d, lw=3.4, label="Planet c model")
    ax32.scatter([0.0], [0.0], marker="+", s=300, linewidths=2.5,
                 label="Origin", zorder=5)
    ax32.set_xlabel(r"$\Delta \alpha^\ast\ (\mu as)$", labelpad=8)
    ax32.set_ylabel(r"$\Delta \delta\ (\mu as)$", labelpad=12)
    ax32.set_aspect("equal", adjustable="datalim")
    ax32.grid(True, alpha=0.25, lw=1.05)
    ax32.legend(loc="best", frameon=True, fancybox=True, framealpha=0.92)

    # One full-model O-C panel, spanning the whole figure width.
    ax_oc.errorbar(
        t_jd, oc_full_a, yerr=err_a,
        fmt="o", ms=6.0, capsize=4.2, capthick=1.75, alpha=0.88,
        elinewidth=1.75, markeredgewidth=1.15,
        label=r"$\Delta\alpha^\ast$",
    )
    ax_oc.errorbar(
        t_jd, oc_full_d, yerr=err_d,
        fmt="s", ms=6.0, capsize=4.2, capthick=1.75, alpha=0.88,
        elinewidth=1.75, markeredgewidth=1.15,
        label=r"$\Delta\delta$",
    )
    ax_oc.axhline(0.0, lw=1.65, alpha=0.75)
    ax_oc.text(
        0.015, 0.94, f"RMS: {rms_a:.2f}, {rms_d:.2f} µas",
        transform=ax_oc.transAxes, va="top", ha="left", fontsize=20,
        bbox=dict(facecolor="white", alpha=0.80, edgecolor="0.75", boxstyle="round,pad=0.30"),
    )
    ax_oc.set_xlabel("JD Epoch", labelpad=8)
    ax_oc.set_ylabel(r"O-C $(\mu as)$", labelpad=12)
    ax_oc.grid(True, alpha=0.25, lw=1.05)
    ax_oc.legend(loc="best", frameon=True, fancybox=True, framealpha=0.92,
                 ncol=2, handlelength=1.6, columnspacing=1.0)
    apply_full_jd_xaxis(ax_oc, nbins=6)

    for ax in (ax31, ax32, ax_oc):
        for spine in ax.spines.values():
            spine.set_linewidth(1.9)
        ax.tick_params(width=1.8, length=6.5)

    # Fixed margins keep the top-left outer border and top-right outer border
    # aligned with the lower full-width O-C panel.
    fig.subplots_adjust(left=0.079, right=0.994, top=0.992, bottom=0.098,
                        wspace=0.18, hspace=0.27)
    fig.savefig(outpath, dpi=300)
    plt.close(fig)
    print(f"[AST] saved {outpath}")

    chi2, _ = ast_likelihood_diagnostics(pack_both)
    print(f"[AST] RMS(alpha*, delta) = {rms_a:.3f}, {rms_d:.3f} uas")
    print(f"[AST] chi2={chi2:.6f}; chi2/(2*N_AST)={chi2/(2*len(t_jd)):.6f}")


def ast_likelihood_diagnostics(pack):
    sa = pack["sig_a_mas"] * MAS2RAD
    sd = pack["sig_d_mas"] * MAS2RAD
    rho = pack["cov_ad_mas2"] / (pack["sig_a_mas"] * pack["sig_d_mas"])
    q = (1-rho)*(1+rho)
    if not np.all(np.isfinite(q) & (q > 0) & (sa > 0) & (sd > 0)):
        die("Invalid AST covariance/uncertainty")
    za = (pack["obs_a_rad"] - pack["model_a_rad"]) / sa
    zd = (pack["obs_d_rad"] - pack["model_d_rad"]) / sd
    terms = za**2 + (zd-rho*za)**2/q
    chi2 = float(np.sum(terms))
    ll = float(np.sum(-np.log(D2PI)-np.log(sa)-np.log(sd)-0.5*np.log(q)-0.5*terms))
    return chi2, ll


# ============================================================
# 7) 主程序
# ============================================================

def main():
    print("[START] fast plotting script")
    print(f"[CONFIG] INPUT_DAT={INPUT_DAT}")
    print(f"[CONFIG] CHAIN_FILE={CHAIN_FILE}")
    print(f"[CONFIG] USE_SOFA_PMSAFE={USE_SOFA_PMSAFE}")

    best_par, best_logl = export_parameter_summary_csv(CHAIN_FILE, OUT_PARAM_CSV, n_par=N_PAR)
    pars = unpack_params(best_par)

    print("=== Best-fit parameters used for plotting ===")
    keys = ["P1", "e1", "K1", "tau1", "cosi1", "P2", "e2", "K2", "tau2", "cosi2", "dra0_mas", "ddec0_mas", "pmra_masyr", "pmdec_masyr", "plx_mas", "jit_rv"]
    for k in keys:
        print(f"{k:>12s}: {pars[k]}")
    print(f"{'om1_planet_deg':>16s}: {np.rad2deg(pars['om1_planet']) % 360.0}")
    print(f"{'om1_star_deg':>16s}: {np.rad2deg(pars['om1']) % 360.0}")
    print(f"{'Omega1_deg':>16s}: {np.rad2deg(pars['Omega1']) % 360.0}")
    print(f"{'om2_planet_deg':>16s}: {np.rad2deg(pars['om2_planet']) % 360.0}")
    print(f"{'om2_star_deg':>16s}: {np.rad2deg(pars['om2']) % 360.0}")
    print(f"{'Omega2_deg':>16s}: {np.rad2deg(pars['Omega2']) % 360.0}")
    print("offsets:", pars["offsets"])

    dat = load_input_dat(INPUT_DAT)
    if T0_ORB_MODE.lower() != "ep1":
        die("Current AST_RV tau_frac is defined at ep1a+ep1b; set T0_ORB_MODE='ep1'")
    t0_orb = dat["ep1"]

    print(f"[DATA] AST rows={dat['ast'].shape[0]}, RV rows={dat['rv'].shape[0]}, t0_orb={t0_orb:.6f}")

    rv_pack = compute_rv_models(dat["rv"], t0_orb, pars)
    plot_rv(rv_pack, pars, t0_orb, OUT_RV_FIG)

    info = {
        "ra00": dat["ra00"],
        "dec00": dat["dec00"],
        "ep1a": dat["ep1a"],
        "ep1b": dat["ep1b"],
        "rv_sys_kms": dat["rv_sys_kms"],
        "use_aberration": dat["use_aberration"],
    }
    pack_none, pack_p1, pack_p2, pack_both = compute_astrometry_packs(dat["ast"], info, pars, t0_orb)
    print(f"[AST] use_aberration={info['use_aberration']}, rv_sys_kms={info['rv_sys_kms']}")
    plot_astrometry(pack_none, pack_p1, pack_p2, pack_both, pars, OUT_AST_FIG)
    if pack_both is not None and rv_pack is not None:
        _, ll_ast = ast_likelihood_diagnostics(pack_both)
        sig = rv_pack["sig_eff"]
        ll_rv = float(np.sum(-0.5*np.log(D2PI*sig**2)-0.5*(rv_pack["residual"]/sig)**2))
        total = ll_ast + ll_rv
        print(f"[CHECK] logL_AST={ll_ast:.9f}; logL_RV={ll_rv:.9f}; total={total:.9f}")
        if best_logl is not None:
            delta = total - best_logl
            print(f"[CHECK] chain logL={best_logl:.9f}; difference={delta:.9g}")
            if abs(delta) > 0.05:
                print("[WARNING] Recomputed logL differs from chain: check chain column, precision, beta and model version.")

    print("[DONE] output files:")
    print(f"  - {OUT_PARAM_CSV}")
    print(f"  - {OUT_RV_FIG}")
    print(f"  - {OUT_AST_FIG}")


if __name__ == "__main__":
    main()
