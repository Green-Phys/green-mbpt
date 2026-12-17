# GREEN workflow

GREEN spans several repositories. Use the owning component rather than copying
its behavior into a neighboring repository.

1. `green-mbtools` prepares supported mean-field data, integrals, symmetry
   metadata, and `input.h5` inputs.
2. `green-mbpt` provides `mbpt.exe` for HF, GF2, and GW calculations and
   `embedding.exe` for documented embedding workflows.
3. `green-mbpt` writes its main results to the configured results file
   (`sim.h5` by default).
4. `green-mbtools` and the documented continuation tools provide supported
   post-processing paths.

Canonical guides:

- <https://green-phys.org/docs/getting-started/preparing_input/>
- <https://green-phys.org/docs/getting-started/running_greens/>
- <https://green-phys.org/docs/getting-started/postprocessing/>
- <https://green-phys.org/docs/getting-started/examples/>

Before producing a command, establish the requested Green release and read the
matching CLI help. Options and file formats evolve across releases.

## Checkpoint spectra with Green-MBTools

For `examples/useful_scripts/nvnl_winter_analysis.py`, check the selected
release's `--help` and the [Pesto spectral workflow](https://green-phys.org/docs/tutorials/mbanalysis/#spectra-from-a-checkpoint).
For versions that support the interpolation options in
[Green-MBTools PR #86](https://github.com/Green-Phys/green-mbtools/pull/86),
verify the following before running.

- Match `--input`, `--sim` and the required `--ir_file` to the same calculation.
  Use `--legacy-ir` only for the older IR file format.
- The default `--beta` changed from 100 to the last value of `Selfenergy/mesh`
  in the selected iteration, falling back to `G_tau/mesh`. Supply a positive
  finite override only when the simulation's inverse temperature is known.
- `--wannier 1` (default) enables a path. Choose `--interpolation wannier`
  (rectangular, default) or `--interpolation ws` (shortest orbital-pair
  images on a full uniform mesh). WS uses atomic positions as approximate
  centers when orbitals mix across sites. The deprecated `--celltype` is
  ignored because the saved cell defines the geometry.
- `--wannier 0` keeps the source mesh and ignores `--interpolation`,
  `--bandpath` and `--bandpts`. Report mesh indices as such.
- Confirm the requested projection with `--orth sao` (symmetric Löwdin,
  default), `--orth co` (canonical Löwdin) or `--orth mo` (canonical MOs).
  For MOs, `--mo_range START STOP` uses a zero-based, stop-exclusive slice.
  The default `0 -1` excludes the last MO from continuation.
- Optional `--method {gw,gf2,seet}` only labels the orbital and traced HDF5
  outputs. Verify the actual method against the checkpoint provenance.
