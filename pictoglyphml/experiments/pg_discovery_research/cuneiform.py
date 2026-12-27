"""P57. Read explicit single-sign GDL encodings from the pinned SAAo 1 edition."""
import json
import re
from zipfile import ZipFile

from ..pg_extended_research.common import verify

COMMIT = "ef683b52a6805f39474572fecc954a9b28cfa811"
URL = f"https://codeload.github.com/ckanchan/oraccjsonmirror/zip/{COMMIT}"
SHA256 = "a0c93dd85c19fd5958f1f3e8b95235f2a2361d71ac523383ad2cff17a1397442"
SIZE = 38_001_255
PROJECT = "saao/saa01"
PREFIX = f"oraccjsonmirror-{COMMIT}/{PROJECT}/"
SIGN_FIELDS = {"id", "gdl_utf8", "v", "s", "role", "logolang", "delim"}


def _events(nodes):
    for node in nodes:
        if node.get("node") == "c":
            yield from _events(node["cdl"])
        else:
            yield node


def _sign(g, word):
    value = g.get("gdl_utf8", "")
    if not g.keys() <= SIGN_FIELDS or not g.get("id", "").startswith(word + "."):
        return None
    if len(value) == 1 and "\U00012000" <= value <= "\U000123ff":
        return value
    return None


def _sequences(text):
    lines, run, seen = [], [], {}
    line, previous = None, None

    def boundary():
        if run:
            lines.append(run.copy())
            run.clear()

    for node in _events(text["cdl"]):
        if node.get("node") != "l":
            boundary()
            previous = None
            if node.get("type") == "line-start":
                line = node["ref"]
            continue
        ref = node["ref"]
        if not re.fullmatch(text["textid"] + r"\.\d+\.\d+", ref) or ref.rsplit(".", 1)[0] != line:
            raise ValueError("SAAo word outside its tablet or line")
        word = node["f"]
        gdl = word.get("gdl", [])
        if ref in seen:
            if ref != previous or seen[ref] != gdl:
                raise ValueError("Ambiguous SAAo word reference")
            continue
        if previous and int(ref.split(".")[-1]) != int(previous.split(".")[-1]) + 1:
            boundary()
        previous = ref
        seen[ref] = gdl
        if not gdl or word.get("lang") != "akk-x-neoass":
            boundary()
            continue
        for g in gdl:
            sign = _sign(g, ref)
            if sign is None:
                boundary()
            else:
                run.append(sign)
    boundary()
    return lines


def _records(archive):
    catalogue = json.loads(archive.read(PREFIX + "catalogue.json"))
    if catalogue["project"] != PROJECT:
        raise ValueError("Expected SAAo 1 catalogue")
    records, objects = [], set()
    for key, member in sorted(catalogue["members"].items()):
        if not re.fullmatch(r"P\d{6}", key) or member.get("public") != "yes":
            continue
        if member["id_text"] != key or member["project"] != PROJECT or member["object_type"] != "tablet":
            raise ValueError("SAAo tablet mismatch")
        museum = re.sub("[^a-z0-9]", "", member["museum_no"].lower())
        if not museum or museum in objects:
            raise ValueError("Missing or repeated SAAo museum number")
        objects.add(museum)
        text = json.loads(archive.read(f"{PREFIX}corpusjson/{key}.json"))
        if text["type"] != "cdl" or text["textid"] != key or text["project"] != PROJECT:
            raise ValueError("Unexpected SAAo text")
        sequences = _sequences(text)
        if sequences:
            records.append((f"saao1:{key}", sequences, None))
    return records


def load(path):
    verify(path, SHA256)
    with ZipFile(path) as archive:
        return _records(archive)
