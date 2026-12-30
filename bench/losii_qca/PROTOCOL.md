# LOS-II warm-worker experiment on Phoenix: protocol fixed before the measurement jobs (2026-12-30)

Supersedes the X23/OMol25 plan, which never reached Slurm.

Question: with a real QCFractal server, manager and one sequential GPU worker, how many LOS-II dimers finish in a
fixed window of about 30 minutes when the worker process is reused, compared with today's one process per record?

## Arms: one Slurm job each, one GPU, one sequential worker
| Arm | Per record | Change from stock QCFractalCompute 0.63 |
|---|---|---|
| A | new `python3 qcengine_compute.py`, which starts `psi4 --qcschema` | none |
| B | persistent Python runs the same script; `psi4 --qcschema` child per record | the subprocess call goes to a long-lived interpreter |
| C | persistent Python runs the same script; Psi4 in-process (`extras.psiapi`) | as B, plus the `psiapi` flag |

Everything else is identical: server, Postgres snapshot, manager code, claim path, one Parsl thread, compression and
return path, spec, 6 Psi4 threads of 8 CPUs, 20 GiB, `update_frequency` 2 s without jitter.
The 2 s poll is deliberate. The manager claims at most 3 x max_workers tasks per poll, so the default 30 s poll would cap
one worker at 6 records per minute in every arm. The effect of that default is reported separately.

## Work
LOS-II, 4,569 closed-shell dimers (3-41 atoms), one whole-dimer energy per ID, wB97M-V/def2-TZVPD.
Keywords: `scf_type df`, `use_cuest true`, `cuest_mixed_precision true`, `e_convergence 1e-8`, `d_convergence 1e-8`; default grids.
Order: `order.csv` (SHA-256 118dc02e...79729, sorted by sha256("los-ii-worker-v1/" + id)).
One seeded database is built once, stopped, archived and hashed. Every arm restores that archive into node-local scratch,
so each starts from an empty result set with the whole queue waiting. Auto-reset is off.

## Window
Starts when the manager process is launched, with the server already up and files cached by one import.
Ends 1,680 s later. Manager start, program discovery and dispatch count; queue time, restore and harvest do not.
A dimer counts if its worker finished successfully by the deadline. In-flight, failed and late work is listed, not counted.

## Checks
- Start order in each arm equals the manifest prefix 1..n, with no gap, repeat or swap.
- |E_X - E_A| <= 1e-7 Eh for every shared dimer; anything above 1e-9 Eh is examined even if it passes.
- Every counted record converged, shows the cuEST DF-J/K header, and ran by the intended route. The GPU process is seen by nvidia-smi.
- GPU model matches inside a replicate (A, B, C). Runs with ECC errors or thermal slowdown (reason 0x20) are flagged.

## Outcomes and decision
Primary: completed dimers per window, and the ratio to A in the same replicate.
Also: time to the same completed prefix, paired time per dimer, idle GPU fraction, cold start, memory and scratch growth.
Uncertainty: ratio per replicate, t interval on log ratios when there are at least 3; paired bootstrap over dimers within a replicate.
- Supported: C/A lower bound > 1.20 and all checks pass.
- Refuted: C/A upper bound < 1.05, or energies fail without a workable reset.
- Otherwise inconclusive. B is judged by the same thresholds.
