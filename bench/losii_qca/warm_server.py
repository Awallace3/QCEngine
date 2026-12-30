"""Long-lived interpreter that runs QCFractalCompute's own qcengine_compute.py once per request.

Requests are JSON lines on stdin: {"script", "payload", "psiapi"}. The script's stdout goes to payload + ".out" and
one JSON line on file descriptor REPLY_FD ends the request. Nothing is reset here: what survives between records is the point.
"""
import contextlib, io, json, os, runpy, sys, traceback

reply = os.fdopen(int(os.environ["REPLY_FD"]), "w", buffering=1)
for line in sys.stdin:
    req = json.loads(line)
    if req["psiapi"]:
        kw = json.load(open(req["payload"]))
        kw["input_data"].setdefault("extras", {})["psiapi"] = True
        with open(req["payload"], "w") as f:
            json.dump(kw, f)
    out, rc, err = io.StringIO(), 0, ""
    sys.argv = [req["script"], req["payload"]]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(req["script"], run_name="__main__")
    except BaseException:
        rc, err = 1, traceback.format_exc()
    with open(req["payload"] + ".out", "w") as f:
        f.write(out.getvalue())
    reply.write(json.dumps({"rc": rc, "stderr": err}) + "\n")
