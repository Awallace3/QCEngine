"""Check and compare arms: analyze.py RESULTS_DIR [--out DIR].  RESULTS_DIR/<job>[/<arm>]/{window.json,exec.jsonl,records.jsonl,...}

Counts follow PROTOCOL.md: a dimer counts if its worker finished successfully by the deadline.
Writes summary.json and, for every record, records.csv.
"""
import argparse, collections, csv, datetime, gzip, itertools, json, math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL, LOOK = 1e-7, 1e-9
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}
order = [r["id"] for r in csv.DictReader(open(HERE / "order.csv"))]
jl = lambda p: [json.loads(x) for x in open(p)]


def gpu_trace(root, t0, t1):
    p = next((q for q in (root / "gpu.trace.csv.gz", root / "gpu.trace.csv") if q.exists()), None)
    if p is None:
        return {}
    rows = []
    for line in (gzip.open(p, "rt") if p.suffix == ".gz" else open(p)):
        f = [x.strip() for x in line.split(",")]
        try:
            t = datetime.datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()   # node local time: run with the cluster's TZ
            rows.append((t, float(f[1]), float(f[2]), float(f[3]), float(f[4]), float(f[5]), int(f[6], 16)))
        except (ValueError, IndexError):
            continue
    a = np.array([r for r in rows if t0 <= r[0] <= t1])
    if not len(a):
        return {"gpu_samples": 0}
    return {"gpu_samples": len(a), "gpu_idle_frac": float((a[:, 1] == 0).mean()), "gpu_util_mean": float(a[:, 1].mean()),
            "gpu_mem_max_mib": float(a[:, 2].max()), "gpu_mem_median_mib": float(np.median(a[:, 2])), "gpu_power_mean_w": float(a[:, 3].mean()),
            "gpu_temp_max": float(a[:, 5].max()), "thermal_samples": int(sum((int(x) & 0x20) != 0 for x in a[:, 6]))}


def gpu_floor(root, t0, ok, step=25):
    """Lowest GPU memory seen by nvidia-smi in each block of `step` records: what the worker holds between calculations."""
    p, v = root / "apps.trace.csv", []
    for line in open(p) if p.exists() else ():
        f = line.replace(";", "").split(",")
        try:
            v.append((float(f[0]) - t0, int(f[-1])))
        except ValueError:
            continue
    out = []
    for i in range(0, len(ok) - step + 1, step):
        q = [m for t, m in v if ok[i]["t_start"] <= t <= ok[i + step - 1]["t_end"]]
        if q:
            out.append((ok[i + step // 2]["pos"], min(q)))
    return out


def load(d, root):
    w = json.load(open(d / "window.json"))
    ex = jl(d / "exec.jsonl")
    rec = {r["record"]: r for r in jl(d / "records.jsonl")}
    starts = [(e["record"], e["t"]) for e in ex if e["ev"] == "start"]
    ends = {e["record"]: e for e in ex if e["ev"] == "end"}
    env = dict(x.split("=", 1) for x in (root / "run.env").read_text().split() if "=" in x)
    gpu = (root / "gpu.csv").read_text().splitlines()[1].split(",")
    rows, problems = [], []
    for i, (r, t) in enumerate(starts):
        e, s = ends.get(r), rec.get(r, {})
        row = {"job": root.name, "rep": env["rep"], "arm": w["arm"], "pos": i + 1, "record": r, "t_start": t - w["t0"], "t_end": e["t"] - w["t0"] if e else None,
               "wall": e["t"] - t if e else None, "worker_ok": e["success"] if e else None, "in_window": bool(e and e["t"] <= w["deadline"]),
               "child_rss_kib": e.get("child_rss_kib") if e else None, "scratch_entries": e.get("scratch_entries") if e else None, "scratch_bytes": e.get("scratch_bytes") if e else None, "gpu_held_mib": None,
               **{k: s.get(k) for k in ("ordinal", "id", "status", "energy", "iters", "nbf", "natom", "converged", "cuest_jk", "cpu_jk", "inprocess", "psi4_wall", "qcng_wall", "error_type", "error")}}
        row["counted"] = bool(row["in_window"] and row["worker_ok"] and row["status"] == "complete")
        rows.append(row)
        if row["in_window"] and row["worker_ok"] and row["status"] != "complete":
            problems.append(f"record {r} finished in the window but the server has it as {row['status']}")
        if row["counted"]:
            if not (row["converged"] and row["cuest_jk"] and not row["cpu_jk"]):
                problems.append(f"record {r}: converged={row['converged']} cuest={row['cuest_jk']} cpu_jk={row['cpu_jk']}")
            if row["inprocess"] != (w["arm"] in "CDE"):
                problems.append(f"record {r}: wrong route, inprocess={row['inprocess']}")
    got = [x["ordinal"] for x in rows if x["ordinal"]]
    known = [x["pos"] for x in rows if x["ordinal"]]
    ordered = got == known and all(x["id"] == order[x["pos"] - 1] for x in rows if x["ordinal"])
    # records the server no longer lists (abandoned at the deadline) can only be checked by id, which the seed made equal to the position
    ordered &= [r for r, _ in starts] == list(range(starts[0][0], starts[0][0] + len(starts)))
    ok = [x for x in rows if x["counted"]]
    gaps = [b["t_start"] - a["t_end"] for a, b in zip(rows, rows[1:]) if a["t_end"] is not None and b["in_window"]]
    apps = root / "apps.trace.csv"
    s = {"job": root.name, "rep": env["rep"], "arm": w["arm"], "node": w["node"], "gpu": gpu[0].strip(), "gpu_uuid": gpu[1].strip(), "ecc": gpu[4].strip(), "window": w["window"], "manager_died": w["manager_died"],
         "completed": len(ok), "failed": sum(x["in_window"] and not x["worker_ok"] for x in rows), "in_flight_or_late": sum(not x["in_window"] for x in rows),
         "start_order_ok": ordered, "first_start_s": rows[0]["t_start"], "first_done_s": rows[0]["t_end"], "median_wall_s": float(np.median([x["wall"] for x in ok])) if ok else None,
         "median_psi4_s": float(np.median([x["psi4_wall"] for x in ok])) if ok else None, "worker_gap_total_s": float(sum(gaps)), "worker_gap_max_s": float(max(gaps, default=0)),
         "persistent_launches": sum(e["ev"] == "launch" for e in ex), "gpu_process_seen": apps.exists() and any(k in apps.read_text() for k in ("psi4", "python")),
         "problems": problems, **gpu_trace(root, w["t0"], w["deadline"])}
    if w["arm"] != "A" and ok:
        s.update(rss_mib_at=[(x["pos"], round(x["child_rss_kib"] / 1024)) for x in ok[:: max(1, len(ok) // 12)] if x["child_rss_kib"]])
    if w["arm"] in "BCE":   # D's worker changes inside a block, so D uses its own per-record samples below
        s["gpu_floor_mib_at"] = gpu_floor(root, w["t0"], ok)
    if w["arm"] in "DE":
        mem = [e for e in ex if e["ev"] == "mem"]
        s["recycle_after"], s["mem"] = env["recycle_after"], mem
        s["retirements"] = [e for e in ex if e["ev"] == "retire"]
        for r, m in zip(rows, mem):
            r["gpu_held_mib"] = m["gpu"] / 2**20 if m.get("gpu") is not None else None
    s.update(scratch_entries_last=rows[-2]["scratch_entries"] if len(rows) > 1 else None, scratch_bytes_last=rows[-2]["scratch_bytes"] if len(rows) > 1 else None)
    return s, rows


def pair(ref, x, rng):
    """Common completed prefix and paired per-dimer comparison of arm x with reference arm ref (same replicate)."""
    a, b = ({r["ordinal"]: r for r in rows if r["counted"]} for rows in (ref, x))
    shared = sorted(set(a) & set(b))
    dE = {o: b[o]["energy"] - a[o]["energy"] for o in shared}
    n = min(len(a), len(b))
    prefix = [o for o in shared if o <= shared[-1]]
    wa, wb = (np.array([d[o]["wall"] for o in shared]) for d in (a, b))
    boot = [(lambda i: wa[i].sum() / wb[i].sum())(rng.integers(0, len(shared), len(shared))) for _ in range(4000)]
    big = {o: d for o, d in dE.items() if abs(d) > LOOK}
    return {"shared": len(shared), "count_ratio": len(b) / len(a), "t_prefix_ref_s": a[shared[-1]]["t_end"], "t_prefix_x_s": b[shared[-1]]["t_end"], "prefix_n": len(prefix), "min_completed": n,
            "prefix_speedup": a[shared[-1]]["t_end"] / b[shared[-1]]["t_end"], "paired_saving_median_s": float(np.median(wa - wb)), "paired_wall_ratio": float(wa.sum() / wb.sum()),
            "paired_wall_ratio_ci": [float(v) for v in np.percentile(boot, [2.5, 97.5])], "max_abs_dE": max(map(abs, dE.values())), "over_tolerance": {o: d for o, d in big.items() if abs(d) > TOL},
            "over_1e-9": len(big), "iteration_mismatch": sum(a[o]["iters"] != b[o]["iters"] for o in shared)}


def replay(rows, window, poll, slots=3):
    """Completed count if the same records, in the same order with the same wall times, were claimed on a `poll`-second cycle.

    Model of ComputeManager._request_new_tasks: every poll claims `slots` (3 x max_workers) minus the unfinished tasks it holds.
    The first claim is placed at the observed first start.  Poll duration and jitter are ignored, so this is an estimate.
    """
    walls = [r["wall"] for r in rows if r["wall"] is not None]
    now, free, ends, claimed = rows[0]["t_start"], rows[0]["t_start"], [], 0
    while now < window and claimed < len(walls):
        for _ in range(slots - sum(e > now for e in ends[-slots:])):
            if claimed < len(walls):
                free = max(free, now) + walls[claimed]
                ends.append(free)
                claimed += 1
        now += poll
    return {"n": sum(e <= window for e in ends), "ran_out_of_observed_records": claimed == len(walls) and ends[-1] < window - poll}


def break_even(ref, x):
    """Startup saving S per record -> longest reused-worker record time that still gives a chosen speedup: (w + S) / w >= g  <=>  w <= S / (g - 1)."""
    a, b = ({r["ordinal"]: r for r in rows if r["counted"]} for rows in (ref, x))
    shared = sorted(set(a) & set(b))
    wa, wb = (np.array([d[o]["wall"] for o in shared]) for d in (a, b))
    S = float((wa - wb).mean())
    ahead = [b[o]["t_end"] < a[o]["t_end"] for o in shared]
    behind = [i for i, v in enumerate(ahead) if not v]
    out = {"mean_saving_s": S, "mean_wall_x_s": float(wb.mean()), "max_wall_x_for_1.20_s": S / 0.20 if S > 0 else None, "max_wall_x_for_1.05_s": S / 0.05 if S > 0 else None,
           "ahead_for_good_from_record": (shared[behind[-1] + 1] if behind[-1] + 1 < len(shared) else None) if behind else shared[0]}
    if len(shared) > 10 and np.ptp(wb) > 0:   # a slope near 0 means the saving is a fixed cost, which the two limits above assume
        out["saving_slope_vs_wall_x"] = float(np.polyfit(wb, wa - wb, 1)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or a.results
    out.mkdir(parents=True, exist_ok=True)
    arms, allrows = [], {}
    for wj in sorted(a.results.glob("**/window.json")):
        d = wj.parent
        root = d if (d / "run.env").exists() else d.parent
        s, rows = load(d, root)
        arms.append(s)
        allrows[s["rep"], s["arm"]] = rows
        s["poll_replay"] = {f"{p}s": replay(rows, s["window"], p) for p in (2, 5, 10, 30)}
    rng = np.random.default_rng(20261230)
    pairs = {f"{rep}:{x}/{ref}": pair(allrows[rep, ref], allrows[rep, x], rng) for rep in sorted({r for r, _ in allrows}) for ref, x in (("A", "B"), ("A", "C"), ("B", "C"), ("A", "D"), ("C", "D"), ("A", "E"), ("C", "E"))
             if (rep, ref) in allrows and (rep, x) in allrows}
    for k, p in pairs.items():
        rep, x, ref = k.split(":")[0], k[-3], k[-1]
        p["break_even"] = break_even(allrows[rep, ref], allrows[rep, x])
    pooled = {}
    for cmp_ in ("B/A", "C/A", "C/B", "D/A", "D/C"):
        r = np.log([p["count_ratio"] for k, p in pairs.items() if k.endswith(cmp_) and not k.startswith("pre")])
        if len(r):
            ci = [math.exp(r.mean() + s * T975[len(r) - 1] * r.std(ddof=1) / math.sqrt(len(r))) for s in (-1, 1)] if len(r) > 1 else None
            pooled[cmp_] = {"n": len(r), "ratio": math.exp(r.mean()), "ci95": ci}
    cross = collections.defaultdict(list)   # energies over every job, arms and GPU models together
    for rows in allrows.values():
        for r in rows:
            if r["counted"]:
                cross[r["ordinal"]].append(r["energy"])
    spread = max((max(v) - min(v) for v in cross.values()), default=None)
    json.dump({"arms": arms, "pairs": pairs, "pooled": pooled, "max_energy_spread_all_jobs": spread}, open(out / "summary.json", "w"), indent=1)
    rows = list(itertools.chain(*allrows.values()))
    with open(out / "records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for s in arms:
        print(json.dumps({k: v for k, v in s.items() if k not in ("problems", "rss_mib_at", "gpu_uuid", "mem", "retirements", "gpu_floor_mib_at")}), "problems:", len(s["problems"]), s["problems"][:3])
    print(json.dumps({"pairs": pairs, "pooled": pooled, "spread": spread}, indent=1))


main()
