"""Read the discovery catalogue as candidate records without writing to the application database."""
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

CATALOGUE = Path(__file__).with_name("discovery.json")
GROUPS = {"modern-control", "historical-control", "ancient-target"}
TYPES = {"alphabetic", "abjad", "abugida", "logographic", "syllabic", "mixed", "logosyllabic"}
DIRECTIONS = {"ltr", "rtl", "ltr-or-vertical", "variable", "paired-columns"}
EVIDENCE = {("reference", "medium"), ("hypothesis", "low")}
FIELDS = {"group", "language", "script", "region", "sample_years", "evidence_status", "confidence", "sources", "note"}


def require_text(record, fields):
    for field in fields:
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"Missing text for {field}")


def load_candidates(path: Path = CATALOGUE) -> list[dict]:
    catalogue = json.loads(path.read_text(encoding="utf-8"))
    if catalogue.get("schema_version") != 1 or not catalogue.get("candidates"):
        raise ValueError("Unsupported or empty discovery catalogue")
    sources = catalogue["sources"]
    for source, url in sources.items():
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError(f"Invalid source URL for {source}")

    seen = set()
    records = []
    for item in catalogue["candidates"]:
        if set(item) != FIELDS:
            raise ValueError("Incorrect candidate fields")
        require_text(item, FIELDS - {"sample_years", "sources"})
        pair = item["language"], item["script"]
        if pair in seen or not all(re.fullmatch(r"[a-z][a-z0-9_-]{1,79}", key) for key in pair):
            raise ValueError(f"Duplicate or invalid language and script pair {pair}")
        seen.add(pair)
        language = catalogue["languages"].get(item["language"], {})
        script = catalogue["scripts"].get(item["script"], {})
        require_text(language, ("name", "family", "source"))
        require_text(script, ("name", "family", "type", "direction"))
        if item["group"] not in GROUPS or script["type"] not in TYPES or script["direction"] not in DIRECTIONS:
            raise ValueError(f"Unknown comparison group, writing system or direction for {pair}")
        years = item["sample_years"]
        if not isinstance(years, list) or len(years) != 2 or any(type(y) is not int or y == 0 for y in years) or years[0] > years[1]:
            raise ValueError(f"Invalid sampling window for {pair}")
        if (item["evidence_status"], item["confidence"]) not in EVIDENCE:
            raise ValueError(f"Unsupported evidence status or confidence for {pair}")
        if not isinstance(item["sources"], list) or not item["sources"]:
            raise ValueError(f"Missing sources for {pair}")
        references = [language["source"], *item["sources"]]
        if any(key not in sources for key in references):
            raise ValueError(f"Unknown source for {pair}")
        records.append({
            **item,
            "language_name": language["name"], "language_family": language["family"],
            "script_name": script["name"], "script_family": script["family"],
            "writing_system": script["type"], "direction": script["direction"],
            "sources": {key: sources[key] for key in references},
        })
    return records


if __name__ == "__main__":
    for candidate in load_candidates():
        print(json.dumps(candidate, ensure_ascii=False))
