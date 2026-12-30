# Warm-worker experiment: protocol fixed before the measurement jobs (2026-12-30)

Question: on one GPU, does keeping the Python/QCEngine/Psi4 process alive between independent
cuEST ωB97M-V/def2-TZVPD energies raise correct records per GPU-hour by a substantial amount?

## Arms (identical records, order, keywords, threads, memory, GPU)
| Arm | Processes per batch of L records | What it stands for |
|---|---|---|
| A  | L × (Python/QCEngine worker + `psi4 --qcschema` child) | QCFractalCompute 0.63: `python3 qcengine_compute.py payload` per task |
| B*L* | 1 worker + L `psi4 --qcschema` children | persistent worker that loops `qcng.compute` |
| C*L* | 1 worker, no children (`extras.psiapi=True`) | persistent worker with in-process PsiAPI |
| D  | L × worker, no children (`extras.psiapi=True`) | control: C with L=1; separates "no child" from "reuse" |

A is B with L=1 and D is C with L=1; they run the same code. Work is strictly sequential.
Not emulated: Parsl, `conda run`, server traffic, zstd compression of payloads, concurrent tasks per GPU.

## Records
Small: 16 slots, 8–28 atoms (X23 monomers and dimers, two OMol25 dimers); acetic acid dimer in slots 1, 9, 16.
Medium: 8 slots, 32–72 atoms (X23 and OMol25 dimers); 1,4-cyclohexanedione dimer in slots 1 and 8.
Keywords: `scf_type df`, `use_cuest true`, `cuest_mixed_precision true`, `e_convergence 1e-8`, `d_convergence 1e-8`,
default grids. 4 threads, 20 GiB, retries 0.

## Design
A block is one pass over all arms of one size set in random order (seeded). Pairing unit = block.
Cold node start (first launch in the job) is recorded separately and excluded.
Arms: small A, D, B4, B16, C2, C4, C8, C16. Medium A, D, B8, C4, C8.

## Correctness gates (any miss is reported; none is averaged away)
- |E − median E(A, same record, all jobs)| ≤ 1e-7 Eh. Anything above 1e-9 Eh is examined even if it passes.
- Every record `success`, SCF converged, cuEST DF-J/K header present, GPU process seen by nvidia-smi, route (child or in-process) as intended.
- Sentinels agree within the same tolerance after every kind of preceding job, including failed SCF, bad input, UKS and FP64 jobs (separate state job).

## Decision
Throughput ratio = T_A / T_X for the same block (wall time from first spawn to last exit).
95% CI: t interval on log ratios over blocks.
- Supported: C at the largest L has CI lower bound > 1.20 (small) and > 1.05 (medium), with all gates passed.
- Refuted: CI upper bound < 1.05 in both sets, or a correctness gate fails without a workable reset.
- Otherwise inconclusive or size-dependent; say which.
Break-even: smallest L with mean T(CL) < T(A), from arms and from the fit T = S + L·r.
