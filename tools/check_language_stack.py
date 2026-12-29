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


def seed_evidence(db):
    db.execute("INSERT INTO place (name, country, latitude, longitude) VALUES ('Fixture site','Example',10,20)")
    db.execute("INSERT INTO language_place (language_id,place_id,confidence) VALUES (1,1,80),(2,1,50)")
    db.execute("INSERT INTO trade_route (name) VALUES ('Fixture route')")
    db.execute("INSERT INTO route_stop (trade_route_id,place_id,order_index) VALUES (1,1,1)")
    db.execute("UPDATE symbol SET meta=jsonb_build_object('imageChecksum',repeat('a',64)) WHERE id=5")
    for source in ("cdli", "ochre", "oracc"):
        db.execute("""
            INSERT INTO research_source_record (source_id, record_key, record_type, source_url,
                archaeological_context, raw_record, provenance, created_at, last_seen_at)
            VALUES (%s,'fixture','inscription','https://example.invalid/fixture',
                '{"material":"clay"}','{}','{}',now(),now())
        """, (source,))
    db.execute("""
        INSERT INTO research_image_asset (research_source_record_id,asset_key,source_path,image_kind,sha256,analysis,created_at)
        VALUES (1,'sample','5.png','fixture',repeat('a',64),'{}',now())
    """)
    profile = dict(shapePreprocessing=True, grayscale=True, gaussianBlurRadius=1.2, edgeDetection="FIND_EDGES",
                   autocontrast=True, inverted=True, normalization="l2")
    for symbol_id, checksum, vector in ((5, "a", [1., 0.]), (2, "b", [0.8, 0.6])):
        db.execute("""
            INSERT INTO ml_embedding (symbol_id,processing_job_id,model_name,model_version,model_profile,
                embedding_dimension,embedding,preprocessing,input_checksum,processed_at,created_at)
            VALUES (%s,%s,'siglip2','google/siglip2-base-patch16-naflex','SIGLIP_BASELINE_V1',2,%s,%s,%s,now(),now())
        """, (symbol_id, symbol_id, json.dumps(vector), json.dumps(profile), checksum * 64))


def check_evidence(java):
    sources = [dict(sourceId=s, recordKey="fixture") for s in ("cdli", "ochre", "oracc")]
    payload = dict(symbolId=5, placeId=1, question="Which candidates have supporting records?", sources=sources)
    response = request(java + "/agent/investigate", method="POST", payload=payload)
    result = response["result"]
    trace = [e["records"] for e in result["evidence"]]
    assert ["symbol:5", "ml_embedding:1", "ml_embedding:2", "symbol:2"] in trace, trace
    assert ["symbol:5", "language:2", "language_place:2", "place:1", "route_stop:1", "trade_route:1"] in trace, trace
    assert ["symbol:5", "research_image_asset:1", "research_source_record:1",
            "research_source_record:1#/archaeological_context/material"] in trace, trace
    assert all(any(e["description"].startswith("Requested comparison · " + source["sourceId"] + " ")
                   for e in result["evidence"]) for source in sources)
    assert [row["candidateLanguageId"] for row in result["hypotheses"]] == [1, 2]
    for row in result["hypotheses"]:
        reasons = row["supportingEvidence"]
        assert len(reasons) == 2 and all(e["records"] and e["candidateLanguageId"] == row["candidateLanguageId"] for e in reasons)
    assert request(java + "/agent/investigations/" + str(response["investigationId"]))["result"] == result
    request(java + "/agent/investigate", 400, "POST", {"sources": [{"sourceId": "other", "recordKey": "fixture"}]})
    print("PASS · similarity, three archive fixtures, two graph paths and two traced candidates saved and reloaded")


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
            seed_evidence(db)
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
                    check_evidence(java)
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
