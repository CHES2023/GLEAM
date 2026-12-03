# GLEAM AST model

Compiled companion count: `1`.

## Row 0

col0 AST_start_row, col1 first_row_after_AST, col2 ep1a, col3 ep1b, col4 ra00_rad, col5 dec00_rad, col6 use_aberration.

The reference epoch is `t_ref = ep1a + ep1b`.

## Data rows

- AST rows: col0 tJD, col1 Delta_alpha*_rad, col2 Delta_delta_rad, col3 sigma_alpha*_mas, col4 sigma_delta_mas, col5-7 observer position in AU, col8-10 observer velocity in km/s, col11 covariance(Delta_alpha*, Delta_delta) in mas^2 (0 for independent errors). Set ndim_data >= 12 and pad all rows to the same length.

## Parameter order

0. `P1_days`
1. `e1`
2. `Mp_Mjup1`
3. `tau1_frac`
4. `omega1_planet_deg`
5. `cosi1`
6. `Omega1_deg`
7. `dra0_star_mas`
8. `ddec0_mas`
9. `pmra_star_masyr`
10. `pmdec_masyr`
11. `plx_mas`

## Orbital convention

The sampled `omega_planet_deg` is always the argument of periastron of the companion orbit relative to the host star. IMG uses this angle directly. RV, AST, and AL use the corresponding stellar reflex direction internally.

The sampled phase is `tau_frac`: `M(t_ref) = 2*pi*tau_frac` and `M(t) = 2*pi*tau_frac + 2*pi*(t - t_ref)/P`. No sampled `T0` or `M0` is used.

Two-dimensional AST and IMG offsets use `Delta alpha* = Delta alpha cos(delta)`.

The sampled dra0_star_mas is Delta alpha0* in mas; ra0 = ra00 + dra0_star_mas / cos(dec00) converted to radians in all AST branches.

## Running with defaults

Fill the `TODO_FILL` values in `input.ini`, prepare `input.dat`, and generate `user_prior.c`. The default `Proposal_Mode: 2` calibrates proposal scales automatically; no per-parameter proposal settings are needed. Keep the advanced sampling settings unchanged for a first run. Check convergence before reporting posterior results. See the main `README_GENERATOR.md` for advanced options.
