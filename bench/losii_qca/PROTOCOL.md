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

## Arm D, added 2026-12-31 at the user's request, after replicate 3 finished and before replicates 1 and 2 started
D is C with a calculation limit: after `RECYCLE_AFTER` = 100 records the worker is retired, its private scratch directory is
deleted, and the next record starts a new worker. Retiring and restarting count in that record's measured time.
Reason: in replicate 3, arm C's idle GPU memory rose by about 3.9 MiB per record, worker RSS by about 0.5 MiB per record at
first and less later, and scratch by about 16 MB per record. None of these is released while the worker lives.
D runs in replicate 2, on the same GPU model as that replicate's A, B and C. It is secondary: the A/B/C decision rules are unchanged.
Questions: does recycling return RSS, GPU memory and scratch to their starting level each time, what does it cost against C in
the same replicate, and do the energies still agree within 1e-7 Eh?
Each D record logs RSS, peak RSS, malloc heap in use and free, and this process's GPU memory (NVML). At retirement the worker also
reports memory after `gc.collect()` and after `malloc_trim(0)`, which separates live memory, uncollected garbage and free heap.

## Arm E, added 2026-12-31 at the user's request, before any replicate 1 or 2 job started
E is C on a patched Psi4: benchmark commit 0c01ef8316 plus the three commits of fork PR #105 (Awallace3/psi4, a00e3ad91c),
cherry-picked unchanged and built with the same script and options. The worker's own scratch workaround (`record_scratch`) is off,
so any cleaning is Psi4's. Each record logs memory as in D; the worker is never recycled. It runs on an H100, like replicate 3.
Compared with replicate 3's C (stock Psi4, same GPU model, same work, run a day earlier). Pass conditions, fixed before the run:
- GPU memory of the worker: slope below 0.1 MiB per record after record 20 (stock: 3.9).
- Scratch: 0 files left between records (stock: 2 per record).
- Host heap in use: slope below 0.1 MiB per record after record 100. RSS is reported, since malloc may keep freed memory.
- Energies within 1e-7 Eh of A and C; anything above 1e-9 Eh is examined against run-to-run noise.
A second E run, added later the same day after only replicate 1's A and B had finished, uses an A100 80GB and belongs to replicate 1.
It builds the same patched source first, in the same job, because the CPU queue estimated a four-day wait; the window starts after the build.
Throughput against C is reported, but it is one run against one run on different days, so only a large change would mean anything.

## Timing check of the PR #105 fix, added 2026-12-31 after the H100 run of E
E on the H100 finished 373 dimers against C's 408, and Psi4's own time per dimer was 8.8% longer. The two runs used different H100s a
day apart, so they cannot say whether the fix costs time. `ab.sbatch` alternates stock and patched Psi4 (S P P S S P P S) on one GPU,
25 dimers in order per block, each block a new process. Measure: wall per dimer, averaged over the four blocks of each version,
dimer 1 of each block left out. Fixed before the run: a patched/stock ratio with its 95% interval inside 0.98-1.02 means no cost that
matters; an interval wholly above 1.02 means the fix costs time; anything else stays open.
Result (job 17984130, 2027-01-01, one H100): ratio 1.007, 95% interval 0.998-1.016 over blocks and 1.001-1.012 over dimers. No cost
that matters. The 8.8% between the long H100 runs is therefore not the fix.
Result of E on the A100 80GB (17980742): 281 dimers against C's 280. GPU slope after record 20 was 0.124 MiB per record, over the 0.1
limit; all of it is one 74 MiB step at record 42, and growth after record 42 was 0. Every other condition passed.
