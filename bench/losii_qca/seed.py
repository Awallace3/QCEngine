"""Build the pristine LOS-II server once: seed.py BASE_DIR OUT.tar  (server environment, no Psi4 needed)."""
import csv, gzip, hashlib, json, os, secrets, subprocess, sys, tarfile, time
from pathlib import Path

import psycopg2, qcportal
from qcportal.singlepoint import QCSpecification, SinglepointDataset, SinglepointDatasetNewEntry

HERE = Path(__file__).resolve().parent
base, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
base.mkdir(parents=True)
KW = {"scf_type": "df", "use_cuest": True, "cuest_mixed_precision": True, "e_convergence": 1e-8, "d_convergence": 1e-8}
KW = {k: v for k, v in {**KW, **json.loads(os.environ.get("SEED_KW", "{}"))}.items() if v is not None}   # cheap CPU settings, smoke test only
BASIS = os.environ.get("SEED_BASIS", "def2-tzvpd")
raw = (HERE / "order.csv").read_bytes()
assert hashlib.sha256(raw).hexdigest() == "118dc02e9a3a45e55a813b5e182c64e4d29e287b9d4bc7a0b3ecbc38cca79729"
order = [r["id"] for r in csv.DictReader(raw.decode().splitlines())]
mols = json.load(gzip.open(HERE / "dimers.json.gz", "rt"))
assert order == sorted(mols, key=lambda i: hashlib.sha256(("los-ii-worker-v1/" + i).encode()).digest())
order = order[:int(os.environ.get("SEED_LIMIT", len(order)))]   # smoke test only

exec(open(HERE / "server.py").read())   # start_server / stop_server / write_config
write_config(base, secrets.token_hex(16), secrets.token_urlsafe(48))
run = lambda *a: subprocess.run(["qcfractal-server", "--config", str(base / "server.yaml"), *a], check=True, capture_output=True, text=True)
run("init-db")
pw = secrets.token_urlsafe(24)
run("user", "add", "bench", "--password", pw, "--role", "admin")
(base / "user.json").write_text(json.dumps({"username": "bench", "password": pw}))
os.chmod(base / "user.json", 0o600)
srv = start_server(base)
try:
    c = qcportal.PortalClient(f"http://127.0.0.1:{port(base)}", "bench", pw)
    ds = c.add_dataset("singlepoint", "LOS-II")
    assert isinstance(ds, SinglepointDataset)
    for i in range(0, len(order), 500):
        ds.add_entries([SinglepointDatasetNewEntry(name=n, molecule=mols[n]) for n in order[i:i + 500]])
    ds.add_specification("wb97mv", QCSpecification(program="psi4", driver="energy", method="wb97m-v", basis=BASIS, keywords=KW,
                                                   protocols={"stdout": True, "error_correction": {"default_policy": False}}))
    t = time.time()
    for n in order:   # one call per entry: creation time, and so claim order, follows the manifest
        ds.submit([n], ["wb97mv"], compute_tag="losii")
    print(f"submitted {len(order)} in {time.time() - t:.0f} s", flush=True)
    cfg = db(base)
    with psycopg2.connect(host="localhost", port=cfg["port"], user=cfg["username"], password=cfg["password"], dbname="qcfractal_default") as pg:
        cur = pg.cursor()   # same ORDER BY as qcfractal TaskSocket.claim_tasks
        cur.execute("""select t.record_id, r.entry_name, t.available, b.status, t.compute_tag from task_queue t join base_record b on b.id = t.record_id
                       join singlepoint_dataset_record r on r.record_id = t.record_id
                       order by t.compute_priority desc, t.sort_date asc, t.id asc""")
        rows = cur.fetchall()
    assert [r[1] for r in rows] == order, "claim order differs from the manifest"
    assert all(r[2:] == (True, "waiting", "losii") for r in rows)
    with open(base / "records.csv", "w") as f:
        f.write("ordinal,record_id,id\n" + "".join(f"{i + 1},{r[0]},{r[1]}\n" for i, r in enumerate(rows)))
finally:
    stop_server(srv)
with tarfile.open(out, "w") as t:
    t.add(base, arcname="qcf")
os.chmod(out, 0o600)
print("snapshot", out, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())
