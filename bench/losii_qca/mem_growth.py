"""Memory left behind by repeated in-process Psi4 calculations, without QCEngine or QCFractal.

    python mem_growth.py --out stock.jsonl                               # what QCEngine's psiapi route does today
    python mem_growth.py --out fixed.jsonl --late-clean --clean-files    # both workarounds, no rebuild needed

Runs LOS-II dimers (order.csv, dimers.json.gz beside this file) through psi4.schema_wrapper.run_qcschema in one process and
writes one JSON line per record: energy, wall, RSS, malloc heap, this process's GPU memory (NVML) and files left in scratch.
--late-clean   run_qcschema(clean=False), then the same clean_variables/clean_options/clean after the wavefunction is gone
--clean-files  delete the orbital .npy and the .qcschema_tmpout that run_qcschema leaves until, or beyond, process exit
--repeat ID    the same dimer every time, so growth per record cannot come from a change of size
"""
import argparse, csv, ctypes, gc, glob, gzip, json, os, time
from pathlib import Path

import psi4

HERE = Path(__file__).resolve().parent
KW = {"scf_type": "df", "use_cuest": True, "cuest_mixed_precision": True, "e_convergence": 1e-8, "d_convergence": 1e-8}


class ProcInfo(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gi", ctypes.c_uint), ("ci", ctypes.c_uint)]


class MallInfo2(ctypes.Structure):
    _fields_ = [(k, ctypes.c_size_t) for k in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


libc, nvml, dev = ctypes.CDLL(None), None, ctypes.c_void_p()


def gpu_mib():
    """GPU memory of this process on NVML device 0; None if NVML cannot say."""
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
        return sum(b.used for b in buf[: n.value] if b.pid == os.getpid()) / 2**20
    except (OSError, AttributeError):
        return None


def probe(scratch):
    st = dict(x.split(":", 1) for x in open("/proc/self/status").read().splitlines())
    libc.mallinfo2.restype = MallInfo2
    m, files = libc.mallinfo2(), [e for e in os.scandir(scratch) if e.is_file()]
    return {"rss_mib": int(st["VmRSS"].split()[0]) / 1024, "heap_used_mib": (m.uordblks + m.hblkhd) / 2**20, "heap_free_mib": m.fordblks / 2**20,
            "gpu_mib": gpu_mib(), "files": len(files), "file_mb": sum(e.stat().st_size for e in files) / 1e6}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=60)
    ap.add_argument("--repeat", metavar="ID")
    ap.add_argument("--late-clean", action="store_true")
    ap.add_argument("--clean-files", action="store_true")
    ap.add_argument("--method", default="wb97m-v", help="b3lyp drops VV10, hf drops the whole XC plan")
    ap.add_argument("--basis", default="def2-tzvpd")
    ap.add_argument("--keywords", default="{}", help="JSON merged over the defaults; null removes one")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--memory", default="20 GiB")
    a = ap.parse_args()
    kw = {k: v for k, v in {**KW, **json.loads(a.keywords)}.items() if v is not None}
    mols = json.load(gzip.open(HERE / "dimers.json.gz", "rt"))
    ids = [a.repeat] * a.n if a.repeat else [r["id"] for r in csv.DictReader(open(HERE / "order.csv"))][: a.n]
    psi4.set_num_threads(a.threads)
    psi4.set_memory(a.memory)
    scratch = psi4.core.IOManager.shared_object().get_default_path()
    with open(a.out, "w", buffering=1) as f:
        f.write(json.dumps({"psi4": psi4.__version__, "file": psi4.__file__, "scratch": scratch, "args": vars(a), "start": probe(scratch)}) + "\n")
        for i, name in enumerate(ids, 1):
            t = time.time()
            r = psi4.schema_wrapper.run_qcschema({"schema_name": "qcschema_input", "schema_version": 1, "molecule": mols[name], "driver": "energy",
                                                  "model": {"method": a.method, "basis": a.basis}, "keywords": kw}, clean=not a.late_clean, postclean=False)
            row = {"n": i, "id": name, "natom": len(mols[name]["symbols"]), "ok": r.success, "energy": r.return_result if r.success else None,
                   "nbf": r.properties.calcinfo_nbasis if r.success else None, "wall": time.time() - t}
            if not r.success:
                row["error"] = r.error.error_message[-400:]
            del r
            if a.late_clean:
                psi4.core.clean_variables()
                psi4.core.clean_options()
                psi4.core.clean()
            if a.clean_files:
                psi4.extras.clean_numpy_files()
                psi4.extras.numpy_files.clear()
                for p in glob.glob(os.path.join(scratch, "*.qcschema_tmpout")):
                    os.unlink(p)
            f.write(json.dumps({**row, **probe(scratch)}) + "\n")
        last = {"end": probe(scratch), "gc_objects": gc.collect(), "after_gc": probe(scratch)}
        libc.malloc_trim(0)
        f.write(json.dumps({**last, "after_trim": probe(scratch), "file_names": sorted(e.name for e in os.scandir(scratch))[:20]}) + "\n")


main()
