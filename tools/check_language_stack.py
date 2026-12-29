"""Exercise Java, FastAPI and a new disposable PostgreSQL cluster. No existing database is used."""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener, Request

import psycopg
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / "pictoglyphml/service"
HTTP = build_opener(ProxyHandler({}))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(url, status=200, method="GET", payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, method=method, data=body, headers={"Content-Type": "application/json"})
    try:
        response = HTTP.open(req, timeout=10)
    except HTTPError as error:
        response = error
    with response:
        if response.status != status:
            raise AssertionError(f"{method} {url} returned {response.status}, expected {status}")
        return json.loads(response.read()) if status < 400 else None


@contextmanager
def server(command, directory, env, health, log):
    with log.open("ab") as output:
        process = subprocess.Popen(command, cwd=directory, env=env, stdout=output, stderr=output)
        try:
            deadline = time.monotonic() + 75
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    request(health)
                    break
                except (URLError, TimeoutError):
                    time.sleep(0.25)
            else:
                raise RuntimeError(log.read_text(errors="replace")[-3500:])
            yield
        finally:
            process.terminate()
            try:
                process.wait(12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def verify_schema(dsn):
    with psycopg.connect(dsn, autocommit=True) as db:
        for script in ("001_observation_foundation.sql", "002_review_script_catalogue.sql", "003_research_run_evidence.sql"):
            db.execute((ROOT / "pictoglyphapi/sql" / script).read_text())
        links = set(db.execute("""
            SELECT conrelid::regclass::text, confrelid::regclass::text
            FROM pg_constraint WHERE contype = 'f' AND connamespace = 'public'::regnamespace
        """).fetchall())
        expected = {
            ("prediction", "symbol"), ("prediction", "model_version"), ("prediction", "language"),
            ("symbol", "language"), ("language_place", "language"), ("language_place", "place"),
            ("port", "place"), ("route_stop", "place"), ("route_stop", "trade_route"),
            ("route_leg", "trade_route"), ("route_leg", "route_stop"), ("language_script", "script"),
            ("language_script", "language"), ("inscription_observation", "research_image_asset"),
            ("research_image_asset", "research_source_record"), ("observation_revision", "inscription_observation"),
        }
        assert expected <= links, expected - links
        print(f"PASS · {len(expected)} PostgreSQL relationships checked after applying SQL 001–003")


def seed(db, work):
    db.execute("INSERT INTO language (name,script_name) VALUES ('Fixture A','Same'), ('Fixture B','Same')")
    for n, x in enumerate((1, 3, 13, 15, 2), 1):
        image = Image.new("L", (16, 16), 255)
        ImageDraw.Draw(image).line((x, 0, x, 15), fill=0)
        image.save(work / f"{n}.png")
        db.execute("INSERT INTO symbol (image_path,symbol_code,language_id) VALUES (%s,%s,%s)",
                   (f"{n}.png", f"item{n}", 1 if n < 3 else 2))
    db.execute("INSERT INTO symbol (image_path,symbol_code,language_id) VALUES ('missing.png','missing',1)")
    db.commit()
    (work / "train.txt").write_text("1\n2\n3\n4\n")


def verify(work, jar, port):
    java_port, api_port = free_port(), free_port()
    java = f"http://127.0.0.1:{java_port}"
    api = f"http://127.0.0.1:{api_port}"
    db_address = f"127.0.0.1:{port}/postgres"
    dsn = "postgresql://pgcheck@" + db_address
    env = dict(os.environ, PICTOGLYPH_LANGUAGE_DSN=dsn, PICTOGLYPH_LANGUAGE_INDEX=str(work / "index"),
               PICTOGLYPH_IMAGE_STORAGE_ROOT=str(work), PICTOGLYPH_ML_BASE_URL=api,
               SPRING_DATASOURCE_URL="jdbc:postgresql://" + db_address, SPRING_DATASOURCE_USERNAME="pgcheck",
               SPRING_DATASOURCE_PASSWORD="", PICTOGLYPH_SEED_ENABLED="false", PICTOGLYPH_ML_WORKER_ENABLED="false",
               PICTOGLYPH_OPENAI_ENABLED="false", SERVER_ADDRESS="127.0.0.1", SERVER_PORT=str(java_port))
    app = ["java", "-jar", str(jar)]
    ml = [sys.executable, "-B", "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(api_port)]
    path = java + "/symbols/5"
    with server(app, work, env, java + "/actuator/health", work / "spring.log"):
        verify_schema(dsn)
        with psycopg.connect(dsn) as db:
            seed(db, work)
        subprocess.run([sys.executable, "-B", "-m", "app.language", "train", "--train-ids", str(work / "train.txt")],
                       cwd=SERVICE, env=env, check=True)
        assert request(path + "/predictions") == []
        request(java + "/symbols/999/predict-language", 404, "POST")
        request(path + "/predict-language", 503, "POST")
        for attempt in range(2):
            with server(ml, SERVICE, env, api + "/health", work / "python.log"):
                assert request(api + "/health") == {"status": "ok"}
                request(java + "/symbols/6/predict-language", 422, "POST")
                result = request(path + "/predict-language", 201, "POST")
                assert result["predictedLanguageId"] == 1 and 0 < result["score"] <= 1
                assert result["details"]["candidates"][0]["symbol_ids"] == [1, 2]
                if attempt:
                    assert result["details"] == first["details"]
                else:
                    first = result
        assert request(java + "/symbols/6/predictions") == []
        with psycopg.connect(dsn) as db:
            rows = db.execute("SELECT p.id, p.language_id, p.score, m.version, s.language_id FROM prediction p "
                              "JOIN model_version m ON m.id=p.model_version_id JOIN symbol s ON s.id=p.symbol_id ORDER BY p.id").fetchall()
            assert len(rows) == 2 and rows[-1] == (result["id"], 1, result["score"], result["modelVersion"], 2)
    with server(app, work, env, java + "/actuator/health", work / "spring.log"):
        history = request(path + "/predictions")
        for item in (first, result):
            item.pop("createdAt")
        assert all(row.pop("createdAt") for row in history)
        assert history == [result, first]
    print("PASS · two predictions, unchanged symbol language, stable model, newest-first history after both service restarts")


def main():
    if not __debug__:
        raise SystemExit("Checks require Python assertions")
    jars = [p for p in (ROOT / "pictoglyphapi/build/libs").glob("*.jar") if not p.name.endswith("-plain.jar")]
    if len(jars) != 1 or not all(shutil.which(tool) for tool in ("initdb", "pg_ctl", "java")):
        raise SystemExit("Build one bootJar and put Java 21 and PostgreSQL server tools on PATH")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        port = free_port()
        data = str(work / "db")
        subprocess.run(["initdb", "-D", data, "-U", "pgcheck", "-A", "trust", "--no-locale", "--encoding=UTF8"],
                       stdout=subprocess.DEVNULL, check=True)
        ctl = ["pg_ctl", "-D", data, "-w"]
        subprocess.run(ctl + ["-l", str(work / "postgres.log"), "-o", f"-h 127.0.0.1 -p {port} -k ''", "start"], check=True)
        try:
            verify(work, jars[0], port)
        finally:
            subprocess.run(ctl + ["-m", "fast", "stop"], check=True)


if __name__ == "__main__":
    main()
