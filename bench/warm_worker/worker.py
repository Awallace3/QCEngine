"""Run payload files one after another in this process, as qcfractalcompute's qcengine_compute.py does for one.

usage: worker.py OUT.jsonl payload.json [payload.json ...]
Each payload is {"record", "input_data", "program", "task_config"}. One JSON line per record.
"""
import time

T_MAIN = time.time()
import json, os, re, sys

import qcengine as qcng

T_IMPORT = time.time()


def status():
    s = open("/proc/self/status").read()
    g = lambda k: int(re.search(rf"^{k}:\s+(\d+)", s, re.M).group(1))
    return {"rss_kib": g("VmRSS"), "hwm_kib": g("VmHWM"), "threads": g("Threads"), "fds": len(os.listdir("/proc/self/fd"))}


def scratch(d):
    n = b = 0
    for r, _, fs in os.walk(d):
        for f in fs:
            try:
                b += os.path.getsize(os.path.join(r, f)); n += 1
            except OSError:
                pass
    return {"scratch_files": n, "scratch_bytes": b}


def digest(out):
    f = lambda p: re.findall(p, out)
    wall = f(r"Psi4 wall time for execution:\s+(\d+):(\d+):([\d.]+)")
    its = f(r"@DF-[RU]KS iter\s+(\d+):")
    return {
        "psi4_wall": sum(float(x) * m for x, m in zip(wall[-1], (3600, 60, 1))) if wall else None,
        "iters": int(its[-1]) if its else None,
        "nbf": int((f(r"Number of basis functions?:\s*(\d+)") or [0])[0]),
        "cuest_jk": "cuESTJK: GPU-Accelerated" in out,
        "converged": "Energy and wave function converged" in out,
        "host_df": bool(f(r"MemDFJK|DiskDFJK|DFHelper")),
        "version": (f(r"Psi4 (\S+) (?:release|undefined|driver|Git)") or [None])[0],
    }


if __name__ == "__main__":
    log = open(sys.argv[1], "a", buffering=1)
    spawn = float(os.environ["T_SPAWN"])
    keep = os.environ.get("KEEP_STDOUT")
    for i, p in enumerate(sys.argv[2:]):
        t0 = time.time()
        kw = json.load(open(p))
        rec = kw.pop("record")
        row = {"record": rec, "pos": i, "batch": len(sys.argv) - 2, "pid": os.getpid(), "t_spawn": spawn, "t_main": T_MAIN,
               "t_import": T_IMPORT, "t0": t0}
        try:
            ret = qcng.compute(**kw)
            t1 = time.time()
            blob = json.dumps(ret.dict(encoding="json"))
            out = ret.stdout or ""
            if ret.success:
                row.update(success=True, energy=float(ret.return_result), nl=ret.extras["qcvars"].get("DFT VV10 ENERGY"),
                           inprocess=bool(ret.extras.get("psiapi_evaluated")), qcng_wall=ret.provenance.wall_time)
            else:
                row.update(success=False, error_type=ret.error.error_type, error=ret.error.error_message[-600:])
                out = (ret.input_data or {}).get("stdout") or ret.error.error_message
            row.update(digest(out), result_bytes=len(blob))
            if keep:
                with open(os.path.join(keep, f"{os.path.basename(sys.argv[1])}.{i}.{rec}.out"), "w") as fh:
                    fh.write(out)
        except BaseException as e:
            t1 = time.time()
            row.update(success=False, error_type="harness:" + type(e).__name__, error=repr(e)[-600:])
        row.update(t1=t1, t2=time.time(), **status(), **scratch(kw["task_config"]["scratch_directory"]))
        log.write(json.dumps(row) + "\n")
