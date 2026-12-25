"""Run from backend/ with Docker Desktop and the local MiniLM snapshot."""
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time


def docker(*args: str) -> str:
    return subprocess.check_output(["docker", *args], text=True, stderr=subprocess.PIPE if "openssl" in args else None).strip()


def main() -> None:
    if "--regression" not in sys.argv and not Path(__file__).with_name("local").joinpath("dataset.json").is_file():
        raise SystemExit("Provide evaluation/local/dataset.json to run the benchmark.")
    model = Path("data/models/all-MiniLM-L6-v2").resolve(strict=True)
    password = secrets.token_hex(32)
    os.environ["POSTGRES_PASSWORD"] = password
    container = docker("run", "--rm", "-d", "-e", "POSTGRES_PASSWORD",
                       "-p", "127.0.0.1::5432", "pgvector/pgvector:pg16")
    try:
        port = docker("port", container, "5432/tcp").split(":")[-1]
        for _ in range(60):
            if subprocess.call(["docker", "exec", container, "pg_isready", "-h", "127.0.0.1"],
                               stdout=subprocess.DEVNULL) == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError("Local PostgreSQL startup timed out")
        docker("exec", "-u", "postgres", container, "openssl", "req", "-new", "-x509",
               "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=localhost",
               "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", "/tmp/key.pem",
               "-out", "/tmp/db.pem")
        docker("exec", "-u", "postgres", container, "chmod", "600", "/tmp/key.pem")
        for statement in (
            "CREATE ROLE anon; CREATE ROLE authenticated; CREATE ROLE service_role;",
            "CREATE SCHEMA extensions; CREATE EXTENSION vector WITH SCHEMA extensions;",
            "ALTER SYSTEM SET ssl_cert_file='/tmp/db.pem'",
            "ALTER SYSTEM SET ssl_key_file='/tmp/key.pem'",
            "ALTER SYSTEM SET ssl=on",
            "SELECT pg_reload_conf()",
        ):
            docker("exec", container, "psql", "-U", "postgres", "-v", "ON_ERROR_STOP=1",
                   "-c", statement)
        with tempfile.TemporaryDirectory() as directory:
            cert = Path(directory) / "local.crt"
            cert.write_text(docker("exec", container, "cat", "/tmp/db.pem") + "\n", encoding="ascii")
            os.environ.update(
                DATABASE_URL=f"postgresql://postgres:{password}@127.0.0.1:{port}/postgres",
                DATABASE_SSL_ROOT_CERT=str(cert), KNOWVIA_TEST_DATABASE="isolated",
                KNOWVIA_TEST_MODEL_DIR=str(model), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                KNOWVIA_APPROVE_LIVE_TEST="", LLM_ENABLED="false",
            )
            target = ["-m", "not live"] if "--regression" in sys.argv else ["tests/benchmark_retrieval.py"]
            raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q", *target]))
    finally:
        docker("rm", "-f", "-v", container)


if __name__ == "__main__":
    main()
