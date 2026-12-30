"""Measure qcng.compute_batch against scalar compute. All timings are real calculations on CPU.

usage: python bench.py out.json      (needs orb-models and dftd3-python)
"""
import json, os, platform, statistics, subprocess, sys, time

THREADS = 4
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(THREADS)
CONFIG = {"ncores": THREADS, "memory": 8}
SPECS = {
    "orb": {"driver": "gradient", "model": {"method": "orb-v3-direct-omol"}, "keywords": {"device": "cpu"}},
    "s-dftd3": {"driver": "gradient", "model": {"method": "b3lyp-d3bj"}, "keywords": {}},
}


def make_inputs(program, n=32):
    import numpy as np
    import qcengine as qcng

    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        mol = qcng.get_molecule(["water", "ethane", "propane", "eneyne"][i % 4], return_dict=True)
        geom = np.array(mol["geometry"]).ravel() + rng.normal(0, 0.05, 3 * len(mol["symbols"]))
        molecule = {"symbols": list(mol["symbols"]), "geometry": geom.tolist()}
        out.append({"id": str(i), "schema_version": 2, "molecule": molecule, "specification": SPECS[program]})
    return out


def one(program, index):
    import qcengine as qcng

    assert qcng.compute(make_inputs(program)[index], program, task_config=CONFIG).success


def main(path):
    import numpy as np
    import torch
    import qcengine as qcng

    torch.set_num_threads(THREADS)
    data = {
        "threads": THREADS,
        "n_inputs": 32,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "runs": [],
    }
    object.__setattr__(qcng.get_program("orb"), "max_batch_size", 32)  # beyond the harness's limit, to test it
    orb = type(qcng.get_program("orb"))
    calls = []
    native = orb.compute_batch
    orb.compute_batch = lambda self, inputs, config: calls.append(len(inputs)) or native(self, inputs, config)

    inputs = {p: make_inputs(p) for p in SPECS}
    for p in SPECS:  # load models and libraries; excluded from the warm timings
        assert all(r.success for r in qcng.compute_batch(inputs[p][:4], p, task_config=CONFIG))
    reference = [qcng.compute(i, "orb", task_config=CONFIG) for i in inputs["orb"]]

    def warm(program, arm):
        calls.clear()
        start = time.perf_counter()
        if arm == "compute":
            ret = [qcng.compute(i, program, task_config=CONFIG) for i in inputs[program]]
        else:
            ret = qcng.compute_batch(inputs[program], program, task_config=CONFIG, max_batch_size=arm)
        seconds = time.perf_counter() - start
        assert all(r.success for r in ret) and [r.input_data.id for r in ret] == [str(i) for i in range(32)]
        run = {"program": program, "arm": arm, "n": 32, "seconds": seconds, "load": os.getloadavg()[0]}
        if program == "orb":
            run["model_calls"] = len(calls)
            run["max_de"] = max(
                abs(a.properties.return_energy - b.properties.return_energy) for a, b in zip(ret, reference)
            )
            run["max_dg"] = max(np.abs(a.return_result - b.return_result).max() for a, b in zip(ret, reference)).item()
        data["runs"].append(run)

    arms = [("orb", a) for a in ["compute", 1, 2, 4, 8, 16, 32]] + [("s-dftd3", a) for a in ["compute", 32]]
    for repeat in range(5):  # interleaved so that background load affects the arms alike
        for program, arm in arms if repeat % 2 == 0 else arms[::-1]:
            warm(program, arm)
        for program in SPECS if repeat < 3 else []:
            start = time.perf_counter()
            subprocess.run([sys.executable, __file__, "--one", program, str(repeat)], check=True, capture_output=True)
            data["runs"].append(
                {
                    "program": program,
                    "arm": "new process",
                    "n": 1,
                    "seconds": time.perf_counter() - start,
                    "load": os.getloadavg()[0],
                }
            )

    with open(path, "w") as fp:
        json.dump(data, fp, indent=1)
    for program, arm in [*arms, ("orb", "new process"), ("s-dftd3", "new process")]:
        runs = [r for r in data["runs"] if (r["program"], r["arm"]) == (program, arm)]
        rate = [r["n"] / r["seconds"] for r in runs]
        extra = {k: max(r[k] for r in runs) for k in ("model_calls", "max_de", "max_dg") if k in runs[0]}
        print(f"{program:8} {arm!s:12} {statistics.median(rate):9.2f} /s [{min(rate):.2f}, {max(rate):.2f}]", extra)


if __name__ == "__main__":
    one(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "--one" else main(sys.argv[1])
