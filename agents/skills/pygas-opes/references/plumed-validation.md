# PLUMED equivalence validation

Run the scientific comparison for both pyGAS backends from the same initial state. Backend parity is a prerequisite, not evidence of PLUMED equivalence. Record artifact hashes and require identical deposition/merge/status sequences before comparing bias, force, kernels, flooding statistics or FES against PLUMED.

Use two complementary tests.  Neither one alone is sufficient.

1. Deterministic state test: feed the same ordered CV sequence to PLUMED
   `OPES_METAD` or `OPES_METAD_EXPLORE` and pyGAS.  Match initial bias, first
   update skip, deposition steps, logweights, sigma, kernel heights, compressed
   kernel count, bias, forces, zed, neff, and work.  Include periodic-boundary
   merging and an exact restart split.
2. Molecular distribution test: run matched alanine phi/psi simulations with
   the same initial structure, NEP model, temperature, integration time step,
   OPES parameters, logging stride, and FES grid.  Reweight both trajectories
   with `exp(beta * total instantaneous bias)`.  Compare coverage, ESS, basin
   free-energy differences, aligned overlap RMSE/MAE, probability divergence,
   and block convergence.  Independent chaotic trajectories need statistical
   agreement, not frame-by-frame equality.

The canonical indices for the bundled 22-atom alanine example are:

- pyGAS phi `[4,6,8,14]`; PLUMED `TORSION ATOMS=5,7,9,15`
- pyGAS psi `[6,8,14,16]`; PLUMED `TORSION ATOMS=7,9,15,17`

Before long dynamics, compare `evaluate_cv()` against PLUMED driver output on
several frozen structures, including angles near `-pi/pi`.  A sign or atom
order mismatch invalidates the FES comparison.

Record the exact PLUMED version and enabled OPES module.  The implementation
targets PLUMED 2.10 semantics and should retain a regression check against the
locally deployed 2.9.x build.
