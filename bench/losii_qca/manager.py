"""Start the stock QCFractal compute manager, with start/end logging in every arm and a persistent worker in B to E.

D is C with a calculation limit: after RECYCLE_AFTER records the worker is retired, its private scratch directory is deleted
and the next record starts a new worker.  Retiring and restarting happen inside that next record's measured time.
E is C on a Psi4 that cleans up after itself: memory probes on, the worker's own scratch workaround off.
"""
import json, os, shutil, subprocess, sys, time

import qcfractalcompute.apps.app_manager as app_manager
import qcfractalcompute.apps.helpers as helpers
from qcfractalcompute.compute_manager_cli import main

ARM = os.environ["ARM"]
assert ARM in "ABCDE"
LIMIT = int(os.environ["RECYCLE_AFTER"]) if ARM == "D" else None
ROOT, served, gen, gendir = os.environ["PSI_SCRATCH"], 0, 0, None
log = open(os.environ["EXEC_LOG"], "a", buffering=1)
stock_app, child = app_manager.qcengine_conda_app, None


def launch():
    global gen, gendir, served
    gen, served, scr = gen + 1, 0, ROOT
    if LIMIT:
        scr = gendir = os.path.join(ROOT, f"worker-{gen}")
        os.mkdir(scr)
    r, w = os.pipe()
    err = open(os.environ["EXEC_LOG"] + ".child.err", "a")
    p = subprocess.Popen(["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "warm_server.py")], stdin=subprocess.PIPE,
                         stdout=err, stderr=err, pass_fds=[w], env={**os.environ, "REPLY_FD": str(w), "PSI_SCRATCH": scr, "MEM_PROBE": "1" if ARM in "DE" else "0", "RECORD_SCRATCH": "0" if ARM == "E" else "1"}, text=True, cwd=scr)
    os.close(w)
    p.reply = os.fdopen(r)
    log.write(json.dumps({"ev": "launch", "t": time.time(), "pid": p.pid}) + "\n")
    return p


def usage(root):
    """(entries, bytes) of all files below root."""
    sizes = [os.lstat(os.path.join(d, f)).st_size for d, _, files in os.walk(root) for f in files]
    return len(sizes), sum(sizes)


def retire():
    """End the worker between records and delete what it left behind."""
    global child
    t0, files = time.time(), usage(gendir)
    child.stdin.close()
    last = child.reply.readline()
    try:
        rc = child.wait(30)
    except subprocess.TimeoutExpired:
        child.kill()
        rc = child.wait()
    child.reply.close()
    left = usage(gendir)   # what is still there after a normal exit
    shutil.rmtree(gendir, ignore_errors=True)
    log.write(json.dumps({"ev": "retire", "t": t0, "seconds": time.time() - t0, "gen": gen, "served": served, "rc": rc, "scratch_before": files, "scratch_after_exit": left,
                          "final_mem": json.loads(last) if last else None}) + "\n")
    child = None


def persistent(conda_env_name, cmd, cwd, env):
    """Same contract as helpers.run_conda_subprocess, but the interpreter outlives the record."""
    global child, served
    assert conda_env_name is None and not env and cmd[0] == "python3", (conda_env_name, cmd, env)
    t0 = time.time()
    if LIMIT and child is not None and served >= LIMIT and child.poll() is None:
        retire()
    if child is None or child.poll() is not None:
        child = launch()
    served += 1
    try:
        child.stdin.write(json.dumps({"script": cmd[1], "payload": cmd[2], "psiapi": ARM in "CDE"}) + "\n")
        child.stdin.flush()
        ans = child.reply.readline()
    except BrokenPipeError:
        ans = ""
    t1 = time.time()
    if ans and ARM in "DE":
        log.write(json.dumps({"ev": "mem", "gen": gen, "served": served, **(json.loads(ans).get("mem") or {})}) + "\n")
    if ans and (ans := json.loads(ans))["rc"] == 0:
        ret = json.load(open(cmd[2] + ".out"))
        os.unlink(cmd[2] + ".out")
    else:
        why = ans["stderr"] if ans else f"persistent worker died with code {child.wait()}"
        ret = {"success": False, "error": {"error_type": "RuntimeError", "error_message": why}}
    return helpers.AppTaskResult(success=ret["success"], walltime=t1 - t0, result_compressed=helpers.compress_result(ret))


def rss(pid):
    try:
        s = open(f"/proc/{pid}/status").read()
        return int(s.split("VmRSS:")[1].split()[0])
    except OSError:
        return None


def app(record_id, function_kwargs_compressed, executor_config, conda_env_name=None):
    log.write(json.dumps({"ev": "start", "record": record_id, "t": time.time()}) + "\n")
    ok = None
    try:
        r = stock_app(record_id, function_kwargs_compressed, executor_config=executor_config, conda_env_name=conda_env_name)
        ok = r.success
        return r
    finally:
        t = time.time()
        n, size = usage(ROOT) if LIMIT else (len(files := list(os.scandir(ROOT))), sum(e.stat().st_size for e in files if e.is_file()))
        log.write(json.dumps({"ev": "end", "record": record_id, "t": t, "success": ok, "child_rss_kib": rss(child.pid) if child else None,
                              "scratch_entries": n, "scratch_bytes": size}) + "\n")


app_manager.qcengine_conda_app = app
if ARM != "A":
    helpers.run_conda_subprocess = persistent
sys.exit(main())
