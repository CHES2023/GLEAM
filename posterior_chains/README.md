# Posterior Chains

This directory provides cold-chain MCMC samples (`chain7`) for three representative orbital fits presented in the GLEAM paper.

| File | Example | Observational data |
| --- | --- | --- |
| `HD164604_AL_chain7.dat` | HD 164604 | Along-scan astrometry (AL) |
| `HD164604_AL_RV_chain7.dat` | HD 164604 | AL and radial velocities (RV) |
| `GJ3512_AST_RV_chain7.dat` | GJ 3512 | Two-dimensional absolute astrometry (AST) and RV |

The corresponding input data, model configurations, plotting scripts, and parameter summaries are provided in the `example/` directory. The parameter order should be interpreted according to the corresponding `input.ini` and model configuration.

To analyze the samples using the supplied plotting scripts, place the chain file in the location expected by the corresponding script and adjust the filename if necessary. Follow the burn-in and post-processing settings specified in that script.

Only the cold chains of these three examples are provided; the heated chains are not included.

The posterior chains are distributed as separate ZIP

archives under the [Releases](https://github.com/CHES2023/GLEAM/releases)

section of this repository.
