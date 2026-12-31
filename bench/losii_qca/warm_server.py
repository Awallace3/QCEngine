"""Long-lived interpreter that runs QCFractalCompute's own qcengine_compute.py once per request.

Requests are JSON lines on stdin: {"script", "payload", "psiapi"}. The script's stdout goes to payload + ".out" and
one JSON line on file descriptor REPLY_FD ends the request. Nothing in memory is reset here: what survives between records is
the point. Files are different: in-process Psi4 leaves its output file and orbitals behind, so each record gets its own scratch.
With MEM_PROBE=1 every reply carries a memory sample, and closing stdin gives one last line that separates live memory,
uncollected Python garbage and free heap that malloc has not returned.
"""
import contextlib, ctypes, gc, io, json, os, runpy, shutil, sys, tempfile, time, traceback


class ProcInfo(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gi", ctypes.c_uint), ("ci", ctypes.c_uint)]


class MallInfo2(ctypes.Structure):
    _fields_ = [(k, ctypes.c_size_t) for k in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


libc, nvml, dev = ctypes.CDLL(None), None, ctypes.c_void_p()


def gpu_bytes():
    """GPU memory held by this process, from NVML; None if it cannot be read, 0 if this process holds none."""
    global nvml
    try:
        if nvml is None:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev)):
                return None
            nvml = lib
        n, buf = ctypes.c_uint(64), (ProcInfo * 64)()
        if nvml.nvmlDeviceGetComputeRunningProcesses_v3(dev, ctypes.byref(n), buf):
            return None
        return sum(b.used for b in buf[: n.value] if b.pid == os.getpid())
    except (OSError, AttributeError):
        return None


def probe():
    t = time.perf_counter()
    st = dict(x.split(":", 1) for x in open("/proc/self/status").read().splitlines())
    m = {k: int(st[k].split()[0]) for k in ("VmRSS", "VmHWM", "RssAnon", "RssFile")}   # KiB
    try:
        libc.mallinfo2.restype = MallInfo2
        i = libc.mallinfo2()
        m.update(heap_used=i.uordblks, heap_free=i.fordblks, heap_mmap=i.hblkhd)   # bytes
    except AttributeError:
        pass
    m["gpu"] = gpu_bytes()
    m["probe_s"] = time.perf_counter() - t
    return m


@contextlib.contextmanager
def record_scratch():
    """A Psi4 scratch directory for one in-process record, deleted afterwards whether or not the record worked.

    The subprocess route gets this from `psi4 --scratch <tmpdir>`. In-process, run_qcschema closes its .qcschema_tmpout without
    deleting it, and the orbitals (<prefix>.180.npy) wait for an atexit hook, which a long-lived worker does not reach.
    """
    import psi4

    iom = psi4.core.IOManager.shared_object()
    before = iom.get_default_path()
    path = tempfile.mkdtemp(prefix="record-", dir=before)
    iom.set_default_path(path)
    try:
        yield
    finally:
        iom.set_default_path(before)
        shutil.rmtree(path, ignore_errors=True)
        inside = os.path.join(path, "")
        psi4.extras.numpy_files[:] = [f for f in psi4.extras.numpy_files if not f.startswith(inside)]


MEM = os.environ.get("MEM_PROBE") == "1"
OWN_SCRATCH = os.environ.get("RECORD_SCRATCH", "1") == "1"   # 0 leaves the cleaning to Psi4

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
        with record_scratch() if req["psiapi"] and OWN_SCRATCH else contextlib.nullcontext(), contextlib.redirect_stdout(out):
            runpy.run_path(req["script"], run_name="__main__")
    except BaseException:
        rc, err = 1, traceback.format_exc()
    with open(req["payload"] + ".out", "w") as f:
        f.write(out.getvalue())
    reply.write(json.dumps({"rc": rc, "stderr": err, **({"mem": probe()} if MEM else {})}) + "\n")
if MEM:   # the manager closed stdin: this worker is being retired
    last = {"before": probe()}
    last["gc_objects"] = gc.collect()
    last["after_gc"] = probe()
    libc.malloc_trim(0)
    last["after_trim"] = probe()
    reply.write(json.dumps(last) + "\n")
