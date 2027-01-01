"""Poll interval against claim size: replay measured dimer times through the manager's claim rule.  poll.py ANALYSIS_DIR/records.csv"""
import csv, sys

RUNS = {"17918944": "H100", "17918940": "A100-80", "17918942": "A100-40"}   # in-process, stock Psi4


def replay(walls, t0, poll, slots, window=1680.0):
    """Dimers finished.  Each poll tops the worker up to `slots` unfinished tasks; polls are evenly spaced, with no jitter or latency."""
    now = free = t0
    ends, k = [], 0
    while now < window:
        for _ in range(slots - sum(e > now for e in ends)):
            free = max(free, now) + walls[k % len(walls)]   # the list repeats if the replay needs more dimers than were run
            ends.append(free)
            k += 1
        now += poll
    return sum(e <= window for e in ends)


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["job"] in RUNS and r["wall"]]
    for job, gpu in RUNS.items():
        r = [x for x in rows if x["job"] == job]
        walls, t0, got = [float(x["wall"]) for x in r], float(r[0]["t_start"]), sum(x["counted"] == "True" for x in r)
        print(f"{gpu}: {got} measured at 2 s; longest dimer {max(walls):.1f} s")
        print("  poll  " + "".join(f"{s:>4} tasks" for s in (3, 6, 8, 10, 12, 20)))
        for poll in (2, 15, 30, 60):
            print(f"  {poll:>3} s " + "".join(f"{100 * replay(walls, t0, poll, s) / got:>9.0f}%" for s in (3, 6, 8, 10, 12, 20)))
