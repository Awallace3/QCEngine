"""Drive one GPU allocation: warm-up launch, then random-order blocks of arms until the time budget is spent.

usage: drive.py RUNDIR OUTDIR --seed N --minutes M [--sets small medium] [--pilot] [--state]
"""
import argparse, json, os, random, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--minutes", type=float, required=True)
ap.add_argument("--mode", choices=["blocks", "pilot", "state"], default="blocks")
a = ap.parse_args()
T_END = time.time() + 60 * a.minutes
SCR = Path(os.environ["PSI_SCRATCH"])
PAY = a.out / "payloads"
PAY.mkdir(parents=True)
MOL = {t["id"]: t["molecule"] for t in json.load(open(HERE / "inputs.json"))}
om = {int(k.split("-")[1][:-2]): k for k in MOL if k.startswith("omol25")}
S1, M1 = "x23-acetic_acid-dimer", "x23-14-cyclohexanedione-dimer"
SETS = {
    "small": [S1, "x23-urea-monomer", "x23-uracil-dimer", om[16], "x23-cytosine-monomer", "x23-pyrazine-dimer", "x23-imidazole-monomer",
              "x23-hexamine-monomer", S1, "x23-formamide-dimer", om[22], "x23-uracil-monomer", "x23-succinic_acid-dimer",
              "x23-acetic_acid-monomer", "x23-urea-dimer", S1],
    "medium": [M1, om[56], om[40], om[72], "x23-hexamine-dimer", om[64], om[48], M1],
}
ARMS = {"small": [("A", 0, 1), ("D", 1, 1), ("B4", 0, 4), ("B16", 0, 16), ("C2", 1, 2), ("C4", 1, 4), ("C8", 1, 8), ("C16", 1, 16)],
        "medium": [("A", 0, 1), ("D", 1, 1), ("B8", 0, 8), ("C4", 1, 4), ("C8", 1, 8)]}
KW = {"scf_type": "df", "use_cuest": True, "cuest_mixed_precision": True, "e_convergence": 1e-8, "d_convergence": 1e-8}
NC = int(os.environ["SLURM_CPUS_PER_TASK"])
events = open(a.out / "batches.jsonl", "a", buffering=1)


def payload(rec, api, tag="", kw=None, mol=None, basis="def2-tzvpd", cores=NC):
    p = PAY / f"{rec}{tag}.{api}.json"
    if not p.exists():
        json.dump({"record": rec + tag, "program": "psi4", "input_data": {
            "schema_name": "qcschema_input", "schema_version": 1, "molecule": {**MOL[rec], **(mol or {})}, "driver": "energy",
            "model": {"method": "wb97m-v", "basis": basis}, "keywords": {**KW, **(kw or {})}, "protocols": {"stdout": True},
            "extras": {"psiapi": True} if api else {}},
            "task_config": {"ncores": cores, "memory": 20, "retries": 0, "scratch_directory": str(SCR)}}, open(p, "w"))
    return str(p)


def batch(log, files, meta):
    t = time.time()
    r = subprocess.run([sys.executable, str(HERE / "worker.py"), str(log), *files], env={**os.environ, "T_SPAWN": repr(t)},
                       cwd=SCR, capture_output=True, text=True)
    e = time.time()
    events.write(json.dumps({**meta, "t_spawn": t, "t_exit": e, "n": len(files), "rc": r.returncode, "stderr": r.stderr[-800:]}) + "\n")
    return e - t


def arm(set_, name, api, L, block, seq=None):
    seq = seq or SETS[set_]
    files = [payload(r, api) for r in seq]
    log = a.out / f"{set_}.b{block}.{name}.jsonl"
    t = time.time()
    for i in range(0, len(files), L):
        batch(log, files[i:i + L], {"set": set_, "arm": name, "block": block, "L": L, "first": i})
    print(f"{set_} block {block} {name}: {time.time() - t:.1f} s for {len(files)}", flush=True)
    return time.time() - t


rng = random.Random(a.seed)
print("cold launch", batch(a.out / "cold.jsonl", [payload(S1, 0)], {"set": "cold", "arm": "A", "block": 0, "L": 1, "first": 0}), flush=True)
batch(a.out / "warmup.jsonl", [payload(S1, 1)], {"set": "warmup", "arm": "D", "block": 0, "L": 1, "first": 0})

if a.mode == "pilot":
    os.environ["KEEP_STDOUT"] = str(a.out / "stdout"); (a.out / "stdout").mkdir()
    for s in ("small", "medium"):
        seq = SETS[s] if s == "medium" else SETS[s][:6]
        for n, api, L in (("A", 0, 1), ("C", 1, len(seq))):
            arm(s, n, api, L, 0, seq)
elif a.mode == "state":
    # one long-lived process; every kind of disturbance is followed by the sentinel
    s = payload(S1, 1)
    cation = payload(S1, 1, ".cation", {"reference": "uks"}, {"molecular_charge": 1.0, "molecular_multiplicity": 2,
                     "fragment_charges": None, "fragment_multiplicities": None, "fragments": None})
    dist = {"medium": payload(om[56], 1), "uks": cation, "maxiter": payload(S1, 1, ".maxiter", {"maxiter": 2}),
            "badbasis": payload(S1, 1, ".badbasis", basis="not-a-basis"), "badkw": payload(S1, 1, ".badkw", {"scf_type": "nonsense"}),
            "loose": payload(S1, 1, ".loose", {"dft_radial_points": 50, "dft_spherical_points": 194, "e_convergence": 1e-4, "d_convergence": 1e-4}),
            "threads1": payload("x23-urea-monomer", 1, ".t1", cores=1), "fp64": payload(S1, 1, ".fp64", {"cuest_mixed_precision": False})}
    seq = [s]
    for k in dist:   # fp64 last: cuestSetMathMode has no reset, so it may colour everything after it
        seq += [dist[k], s]
    batch(a.out / "state.chain.jsonl", seq, {"set": "state", "arm": "C", "block": 0, "L": len(seq), "first": 0})
    batch(a.out / "state.fresh.jsonl", [s], {"set": "state", "arm": "D", "block": 0, "L": 1, "first": 0})
    for k, p in dist.items():
        batch(a.out / "state.fresh.jsonl", [p], {"set": "state", "arm": "D", "block": 0, "L": 1, "first": 0})
    print("state done", flush=True)
    soak = [payload(r, 1) for r in SETS["small"][:15] + SETS["medium"][:3]] * 8
    batch(a.out / "soak.jsonl", soak, {"set": "soak", "arm": "C", "block": 0, "L": len(soak), "first": 0})
else:
    est, block = {}, 0
    while True:
        for s in ("small", "medium"):
            order = ARMS[s][:]
            rng.shuffle(order)
            if time.time() + est.get(s, 0) * 1.05 > T_END:
                continue
            t = time.time()
            for n, api, L in order:
                arm(s, n, api, L, block)
            est[s] = time.time() - t
            (a.out / f"{s}.b{block}.complete").write_text(json.dumps([n for n, *_ in order]))
        block += 1
        if time.time() + 1.05 * min(est.values()) > T_END:
            break
print("DRIVER_DONE", flush=True)
