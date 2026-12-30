"""Start the stock QCFractal compute manager, with start/end logging in every arm and a persistent worker in B and C."""
import json, os, subprocess, sys, time

import qcfractalcompute.apps.app_manager as app_manager
import qcfractalcompute.apps.helpers as helpers
from qcfractalcompute.compute_manager_cli import main

ARM = os.environ["ARM"]
assert ARM in "ABC"
log = open(os.environ["EXEC_LOG"], "a", buffering=1)
stock_app, child = app_manager.qcengine_conda_app, None


def launch():
    r, w = os.pipe()
    err = open(os.environ["EXEC_LOG"] + ".child.err", "a")
    p = subprocess.Popen(["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "warm_server.py")], stdin=subprocess.PIPE,
                         stdout=err, stderr=err, pass_fds=[w], env={**os.environ, "REPLY_FD": str(w)}, text=True, cwd=os.environ["PSI_SCRATCH"])
    os.close(w)
    p.reply = os.fdopen(r)
    log.write(json.dumps({"ev": "launch", "t": time.time(), "pid": p.pid}) + "\n")
    return p


def persistent(conda_env_name, cmd, cwd, env):
    """Same contract as helpers.run_conda_subprocess, but the interpreter outlives the record."""
    global child
    assert conda_env_name is None and not env and cmd[0] == "python3", (conda_env_name, cmd, env)
    t0 = time.time()
    if child is None or child.poll() is not None:
        child = launch()
    try:
        child.stdin.write(json.dumps({"script": cmd[1], "payload": cmd[2], "psiapi": ARM == "C"}) + "\n")
        child.stdin.flush()
        ans = child.reply.readline()
    except BrokenPipeError:
        ans = ""
    t1 = time.time()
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
        files = [e for e in os.scandir(os.environ["PSI_SCRATCH"])]
        log.write(json.dumps({"ev": "end", "record": record_id, "t": t, "success": ok, "child_rss_kib": rss(child.pid) if child else None,
                              "scratch_entries": len(files), "scratch_bytes": sum(e.stat().st_size for e in files if e.is_file())}) + "\n")


app_manager.qcengine_conda_app = app
if ARM != "A":
    helpers.run_conda_subprocess = persistent
sys.exit(main())
