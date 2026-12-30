"""Measure qcng.compute_batch against a loop over compute for ORB energies on a CUDA GPU.

usage: python bench.py inputs.json out.json [--repeats 10] [--smoke]

inputs.json holds a list of QCSchema v2 {"id", "schema_version", "molecule"}. Only ids and sizes are written out.

A warm timing starts and stops with torch.cuda.synchronize(). It covers everything from input dictionaries to finished
AtomicResult objects: validation, graph construction, model, host transfer, and packaging. Imports, model loading, and
one untimed pass of every arm come first. Cold timings are of new processes that each run one input.
"""
import argparse
import importlib.metadata as md
import json
import os
import platform
import statistics
import subprocess
import sys
import time

THREADS = int(os.environ.get("OMP_NUM_THREADS", 4))
CONFIG = {"ncores": THREADS, "memory": 16}


def load_inputs(path, n, driver="energy"):
    spec = {"driver": driver, "model": {"method": "orb-v3-direct-omol"}, "keywords": {"device": "cuda"}}
    return [{**inp, "specification": spec} for inp in json.load(open(path))[:n]]


def cold(path):
    marks = [time.perf_counter()]
    import torch

    import qcengine as qcng

    assert torch.cuda.is_available()
    harness = qcng.get_program("orb")
    marks.append(time.perf_counter())
    harness.load_model("orb-v3-direct-omol", "cuda")
    torch.cuda.synchronize()
    marks.append(time.perf_counter())
    ret = qcng.compute(load_inputs(path, 1)[0], "orb", task_config=CONFIG, raise_error=True)
    torch.cuda.synchronize()
    marks.append(time.perf_counter())
    assert ret.extras["orb"]["device"] == "cuda"
    print(json.dumps(dict(zip(["import", "load_model", "first_compute"], [b - a for a, b in zip(marks, marks[1:])]))))


def smi(fields):
    cmd = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def main(args):
    import numpy as np
    import torch

    import qcengine as qcng

    assert torch.cuda.is_available(), "no CUDA; refusing to fall back to CPU"
    torch.set_num_threads(THREADS)
    harness = qcng.get_program("orb")
    default_limit = harness.max_batch_size
    object.__setattr__(harness, "max_batch_size", 10**6)  # the arms set the limit, some beyond the default
    model, adapter = harness.load_model("orb-v3-direct-omol", "cuda")
    assert next(model.parameters()).device.type == "cuda"

    sizes = []
    native = type(harness).compute_batch
    type(harness).compute_batch = lambda self, inputs, config: sizes.append(len(inputs)) or native(self, inputs, config)

    data = {
        "gpu": torch.cuda.get_device_name(0),
        "smi": smi("name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current"),
        "torch_arch_list": torch.cuda.get_arch_list(),
        "torch_cuda": torch.version.cuda,
        "cpu": next(x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")),
        "threads": THREADS,
        "python": platform.python_version(),
        "packages": {
            p: md.version(p)
            for p in [
                "torch",
                "orb-models",
                "warp-lang",
                "nvalchemi-toolkit-ops",
                "qcelemental",
                "qcengine",
                "pydantic",
                "numpy",
            ]
        },
        "default_limit": default_limit,
        "runs": [],
    }

    def evaluate(inputs, arm):
        if arm == "compute":
            return [qcng.compute(inp, "orb", task_config=CONFIG, raise_error=True) for inp in inputs]
        return qcng.compute_batch(inputs, "orb", task_config=CONFIG, raise_error=True, max_batch_size=arm)

    def check(ret, inputs, reference):
        assert [r.input_data.id for r in ret] == [inp["id"] for inp in inputs]
        assert all(r.success and r.extras["orb"]["device"] == "cuda" for r in ret)
        return max(abs(a.return_result - b.return_result) for a, b in zip(ret, reference))

    plans = [(32, ["compute", 1, 2, 4, 8, 16, 32])]
    if not args.smoke:
        plans.append((128, ["compute", 8, 16, 32, 64, 128]))
    for n, arms in plans:
        inputs = load_inputs(args.inputs, n)
        for arm in arms:
            evaluate(inputs, arm)  # warm up every shape
        reference = evaluate(inputs, "compute")
        for repeat in range(args.repeats):
            # rotate the order of the arms, and reverse it every other time, so that drift affects them alike
            order = arms[repeat % len(arms) :] + arms[: repeat % len(arms)]
            for arm in order[:: -1 if repeat % 2 else 1]:
                sizes.clear()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                ret = evaluate(inputs, arm)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                run = {
                    "n": n,
                    "arm": arm,
                    "repeat": repeat,
                    "seconds": seconds,
                    "model_calls": len(sizes),
                    "largest": max(sizes),
                }
                run["peak_memory_mib"] = torch.cuda.max_memory_allocated() / 2**20
                run["max_abs_de_hartree"] = check(ret, inputs, reference)
                run["clocks"] = smi("clocks.sm,temperature.gpu,clocks_throttle_reasons.active")
                data["runs"].append(run)

    # gradients, for correctness only
    inputs = load_inputs(args.inputs, 32, "gradient")
    one, many = evaluate(inputs, "compute"), evaluate(inputs, 16)
    data["max_abs_dg_hartree_per_bohr"] = max(
        float(np.abs(a.return_result - b.return_result).max()) for a, b in zip(one, many)
    )

    # where the time goes for an energy call, with a synchronization around each part
    spent = {}

    def timed(name, func):
        def wrapper(*a, **k):
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = func(*a, **k)
            torch.cuda.synchronize()
            spent[name] = spent.get(name, 0) + time.perf_counter() - start
            return out

        return wrapper

    inputs = load_inputs(args.inputs, 32)
    originals = [
        (model.model, "forward"),
        (adapter, "from_ase_atoms"),
        (adapter, "from_ase_atoms_list"),
        (adapter, "batch"),
        (model, "predict"),
    ]
    originals += [(head, "predict") for head in model.heads.values()]
    saved = [(obj, attr, obj.__dict__.get(attr)) for obj, attr in originals]
    names = ["backbone", "graphs", "graphs (list)", "collate", "predict"] + [f"head {k}" for k in model.heads]
    data["heads"] = list(model.heads)
    data["breakdown"] = {}
    for (obj, attr), name in zip(originals, names):
        object.__setattr__(obj, attr, timed(name, getattr(obj, attr)))
    for arm in ["compute", 16]:
        passes = []
        for _ in range(5):
            spent.clear()
            spent["total"] = 0
            timed("total", evaluate)(inputs, arm)
            passes.append(dict(spent))
        data["breakdown"][str(arm)] = {k: statistics.median(p.get(k, 0) for p in passes) for k in passes[0]}
    for obj, attr, old in saved:
        object.__delattr__(obj, attr) if old is None else object.__setattr__(obj, attr, old)

    # the list builder makes the same graphs for less?
    from ase import Atoms

    from qcengine.units import ureg

    atoms = []
    for inp in inputs[:16]:
        mol = qcng.programs.ProgramHarness.build_input_model(harness, inp).molecule
        info = {"charge": mol.molecular_charge, "spin": mol.molecular_multiplicity}
        atoms.append(
            Atoms(
                numbers=mol.atomic_numbers,
                positions=mol.geometry * ureg.conversion_factor("bohr", "angstrom"),
                info=info,
            )
        )
    build = {
        "one by one": lambda: adapter.batch([adapter.from_ase_atoms(a, device="cuda") for a in atoms]),
        "list": lambda: adapter.from_ase_atoms_list(atoms, device="cuda"),
    }
    data["graph_build_16"] = {}
    for name, func in build.items():
        energies, times = None, []
        for _ in range(12):
            torch.cuda.synchronize()
            start = time.perf_counter()
            graphs = func()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        energies = model.predict(graphs)["energy"].reshape(-1).tolist()
        data["graph_build_16"][name] = {
            "seconds": statistics.median(times[2:]),
            "energies_ev": energies,
            "edges": int(graphs.n_edge.sum()),
        }
    a, b = [data["graph_build_16"][k].pop("energies_ev") for k in build]
    data["graph_build_16"]["max_abs_de_ev"] = max(abs(x - y) for x, y in zip(a, b))

    data["cold"] = []
    for _ in range(1 if args.smoke else 3):
        start = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, __file__, args.inputs, "--cold"], check=True, capture_output=True, text=True
        )
        data["cold"].append(
            {"process": time.perf_counter() - start, **json.loads(proc.stdout.strip().splitlines()[-1])}
        )

    with open(args.output, "w") as fp:
        json.dump(data, fp, indent=1)

    print({k: v for k, v in data.items() if k != "runs"})
    for n, arms in plans:
        for arm in arms:
            runs = [r for r in data["runs"] if (r["n"], r["arm"]) == (n, arm)]
            rate = [n / r["seconds"] for r in runs]
            print(
                f"n={n:<4} {arm!s:8} {statistics.median(rate):8.1f}/s [{min(rate):.1f}, {max(rate):.1f}] calls={runs[0]['model_calls']} mem={max(r['peak_memory_mib'] for r in runs):.0f}MiB dE={max(r['max_abs_de_hartree'] for r in runs):.1e} clocks={runs[-1]['clocks']}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs")
    parser.add_argument("output", nargs="?")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    cold(args.inputs) if args.cold else main(args)
