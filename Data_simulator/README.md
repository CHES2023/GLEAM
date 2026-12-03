# GLEAM Astrometric Data Simulators

This directory contains the AL (along-scan astrometry) and AST (two-dimensional absolute astrometry) simulation scripts used for the examples in the GLEAM paper, together with the corresponding Gaia Observation Forecast Tool (GOST) files and the `DR3_ALsig.csv` uncertainty curve used by the AL simulators.

## Included files

| Target | Simulation script | GOST file |
| --- | --- | --- |
| HD 164604 (AL-only and AL+RV) | `simulate_gaia_al_164604.py` | `gost_HD164604.csv` |
| HD 206893 (AL+IMG) | `simulate_gaia_al_HD206893.py` | `gost_HD206893.csv` |
| Gaia-4 (AST-only) | `simulate_ast_Gaia4.py` | `gost_Gaia4.csv` |
| Beta Pictoris (AST+IMG) | `simulate_ast_BetaPic.py` | `gost_GJ219.csv` |
| GJ 3512 (AST+RV) | `simulate_ast_GJ3512.py` | `gost_gj3512.csv` |

`DR3_ALsig.csv` contains the magnitude-dependent AL uncertainty curve based on Figure A.1 of the Gaia EDR3 astrometric solution paper. The GOST files contain predicted observing epochs and, where used, scanning geometry; they are not actual Gaia epoch measurements.

GOST: <https://gaia.esac.esa.int/gost/>

## Requirements and external resources

Install the Python dependencies:

```bash
python -m pip install numpy pandas astropy spiceypy pyerfa
```

The Gaia SPICE kernels and the standalone IAU SOFA software library are not distributed in this directory. They can be obtained from the following official sources:

- **Gaia SPICE kernels:** <https://spiftp.esac.esa.int/data/SPICE/GAIA/>. Download the relevant spacecraft ephemeris and supporting kernels covering the simulated observing epochs, preserve the kernel directory structure, and place them in a local `Gaia/` directory. Set `GAIA_ROOT` in each AST script to this directory. The scripts search it recursively. If Gaia's state is unavailable, the AST scripts may fall back to an Earth-based observer state; use the appropriate Gaia kernels to reproduce Gaia-based simulations.
- **IAU Standards of Fundamental Astronomy (SOFA):** <https://www.iausofa.org/current-software>. Download the ANSI C library and extract it into a local `SOFA/` directory if needed for C-based calculations. The Python AST scripts use SOFA-related routines through Astropy/ERFA and do not directly load the standalone SOFA C library. PyERFA is available at <https://pypi.org/project/pyerfa/>.

## Running the simulators

Before running a script, update the paths in its user configuration section to match your local directory structure:

- `GOST_CSV`: corresponding GOST CSV file.
- `GAIA_ALSIG_CSV` (AL only): `DR3_ALsig.csv`.
- `GAIA_ROOT` (AST only): directory containing the SPICE kernels.
- `OUTPUT_DIR` (AL) or `OUTPUT_ROOT` (AST): destination for the generated files.

For example:

```bash
python simulate_gaia_al_164604.py
python simulate_ast_Gaia4.py
```

To reproduce the paper examples, retain the original stellar and orbital parameters, random seeds, noise settings, and time conventions, and use the same auxiliary data and kernel versions. The HD 164604 AL data are shared by its AL-only and AL+RV examples. RV and direct-imaging observations used in the joint fits are documented separately with the corresponding example data.
