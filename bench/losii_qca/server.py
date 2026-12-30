# shared by seed.py and harvest.py through exec, and run directly: server.py start BASE | stop BASE
import json, os, re, signal, socket, subprocess, sys, time, urllib.request
from pathlib import Path

import yaml


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_config(base, pg_password, secret):
    base = Path(base)
    old = yaml.safe_load(open(base / "server.yaml")) if (base / "server.yaml").exists() else None
    cfg = {"base_folder": str(base), "name": "losii-bench", "enable_security": True, "allow_unauthenticated_read": False, "loglevel": "INFO",
           "logfile": str(base / "server.log"), "service_frequency": 3600, "auto_reset": {"enabled": False},
           "database": {"own": True, "host": "localhost", "port": free_port(), "base_folder": str(base / "pg"), "username": "qcfractal",
                        "password": pg_password or old["database"]["password"], "database_name": "qcfractal_default"},
           "api": {"host": "127.0.0.1", "port": free_port(), "secret_key": secret or old["api"]["secret_key"],
                   "jwt_secret_key": secret or old["api"]["jwt_secret_key"]}}
    (base / "server.yaml").write_text(yaml.safe_dump(cfg))
    os.chmod(base / "server.yaml", 0o600)
    for conf in (base / "pg").rglob("postgresql.conf"):   # init-db froze the seed's port here
        t, n = re.subn(r"(?m)^port = \d+", f"port = {cfg['database']['port']}", conf.read_text())
        assert n == 1, (conf, n)
        conf.write_text(t)


port = lambda base: yaml.safe_load(open(Path(base) / "server.yaml"))["api"]["port"]
db = lambda base: yaml.safe_load(open(Path(base) / "server.yaml"))["database"]


def start_server(base):
    p = subprocess.Popen(["qcfractal-server", "--config", f"{base}/server.yaml", "start"], stdout=open(f"{base}/server.out", "a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port(base)}/api/v1/ping", timeout=2)
            return p
        except Exception:
            if p.poll() is not None:
                raise RuntimeError(open(f"{base}/server.out").read()[-2000:])
            time.sleep(0.25)
    raise TimeoutError("server did not answer")


def stop_server(p):
    p.send_signal(signal.SIGINT)
    p.wait(60)
