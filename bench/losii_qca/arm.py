"""Run one arm: arm.py ARM SNAPSHOT.tar OUTDIR WINDOW_SECONDS   (server environment; manager gets MANAGER_PYTHONPATH)."""
import collections, csv, json, os, re, signal, subprocess, sys, tarfile, time
from pathlib import Path

import qcportal

HERE = Path(__file__).resolve().parent
exec(open(HERE / "server.py").read())
arm, snap, out, window = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve(), float(sys.argv[4])
scr = Path(os.environ["PSI_SCRATCH"])
work = scr.parent / "qcf-work"
work.mkdir()
tarfile.open(snap).extractall(work, filter="tar")
base = work / "qcf"
write_config(base, None, None)   # new free ports, same credentials
user = json.load(open(base / "user.json"))
srv = start_server(base)
uri = f"http://127.0.0.1:{port(base)}"
client = qcportal.PortalClient(uri, **user)
ds = client.get_dataset("singlepoint", "LOS-II")
before = {k: v for k, v in ds.status()["wb97mv"].items()}
print("pristine status", before, flush=True)
assert [getattr(k, "value", k) for k in before] == ["waiting"]
mdir = work / "manager"
mdir.mkdir()
(mdir / "manager.yaml").write_text(yaml.safe_dump({
    "cluster": f"losii-{arm.lower()}", "loglevel": "INFO", "logfile": str(out / "manager.log"), "update_frequency": 2, "update_frequency_jitter": 0.0,
    "server": {"fractal_uri": uri, **user, "verify": False},
    "executors": {"gpu": {"type": "local", "max_workers": 1, "cores_per_worker": int(os.environ["NCORES"]), "memory_per_worker": 20,
                          "compute_tags": ["losii"], "scratch_directory": str(scr)}}}))
os.chmod(mdir / "manager.yaml", 0o600)
env = {**os.environ, "PYTHONPATH": os.environ["MANAGER_PYTHONPATH"], "PATH": os.environ["MANAGER_PATH"], "ARM": arm, "EXEC_LOG": str(out / "exec.jsonl"),
       "OMP_NUM_THREADS": os.environ["NCORES"], "MKL_NUM_THREADS": os.environ["NCORES"]}
subprocess.run(["python3", "-c", "import psi4, qcengine, qcfractalcompute.compute_manager"], env=env, check=True)   # page cache only
t0 = time.time()
man = subprocess.Popen(["python3", str(HERE / "manager.py"), "--config", str(mdir / "manager.yaml")], env=env, cwd=mdir,
                       stdout=open(out / "manager.out", "w"), stderr=subprocess.STDOUT, start_new_session=True)
died = None
while time.time() < t0 + window:
    time.sleep(min(1.0, max(0.0, t0 + window - time.time())))
    if man.poll() is not None:
        died = time.time()
        break
deadline = t0 + window
meta = {"arm": arm, "t0": t0, "deadline": deadline, "window": window, "manager_died": died, "node": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID")}
(out / "window.json").write_text(json.dumps(meta))
print("window over", meta, flush=True)
if man.poll() is None:
    man.send_signal(signal.SIGTERM)   # returns results already finished; the in-flight record is abandoned
    try:
        man.wait(20)
    except subprocess.TimeoutExpired:
        pass
try:
    os.killpg(man.pid, signal.SIGKILL)
except ProcessLookupError:
    pass


def digest(o):
    f = lambda p: re.findall(p, o)
    wall = f(r"Psi4 wall time for execution:\s+(\d+):(\d+):([\d.]+)")
    its = f(r"@DF-[RU]KS iter\s+(\d+):")
    return {"psi4_wall": sum(float(x) * m for x, m in zip(wall[-1], (3600, 60, 1))) if wall else None, "iters": int(its[-1]) if its else None,
            "nbf": int((f(r"Number of basis functions?:\s*(\d+)") or [0])[0]), "cuest_jk": "cuESTJK: GPU-Accelerated" in o,
            "converged": "Energy and wave function converged" in o, "cpu_jk": bool(f(r"==> (?:Mem|Disk)DFJK"))}


names = {int(r["record_id"]): (int(r["ordinal"]), r["id"]) for r in csv.DictReader(open(base / "records.csv"))}
n = collections.Counter()
seen = set()
with open(out / "records.jsonl", "w") as f:
    for st in ("complete", "error", "running"):
        for r in client.query_singlepoints(dataset_id=[ds.id], status=[st]):
            row = {"record": r.id, "ordinal": names[r.id][0], "id": names[r.id][1], "status": st, "modified": r.modified_on.timestamp()}
            assert r.id not in seen
            seen.add(r.id)
            if st == "complete":
                row.update(energy=r.return_result, inprocess=bool((r.extras or {}).get("psiapi_evaluated")), qcng_wall=r.provenance.wall_time,
                           natom=len(r.molecule.symbols), **digest(r.stdout or ""))
            elif st == "error":
                e = r.error or {}
                row.update(error_type=e.get("error_type"), error=(e.get("error_message") or "")[-800:])
            f.write(json.dumps(row) + "\n")
            n[st] += 1
            if len(seen) in (1, 50):
                (out / f"stdout.{st}.{r.id}.txt").write_text(r.stdout or "")
print("harvest", dict(n), flush=True)
stop_server(srv)
with tarfile.open(out / "server_after.tar.gz", "w:gz", compresslevel=1) as t:
    t.add(base, arcname="qcf")
os.chmod(out / "server_after.tar.gz", 0o600)
print("ARM_DONE", flush=True)
