"""P99 reference inventories. No inferred readings, training, or test-set imports."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from urllib.request import urlopen

from ..pg_discovery_research import sources
from ..pg_extended_research.common import sha, verify
from ..pg_integrated_research.design import fingerprint
from ..pg_rosetta_research import corpus
from ..pg_sign_investigation import aegean, provenance
from ..pg_translation_keys.graph import load_catalogue


TWKM_REV = "73fe9da1d975a5f1e588c7d42c952dfda53cefd0"
TWKM_SHA = "eae8b41977ca299a5f7acc0274cfe76b5fd487ef69bf6b0f76b7af36de18a83f"
TWKM_URL = f"https://huggingface.co/datasets/tadad/twkm-maya-glyphs/resolve/{TWKM_REV}/data/signs/train-00000-of-00001.parquet"
TWKM_CREDIT = "Text Database and Dictionary of Classic Mayan, University of Bonn · TWKM identifiers via tadad. Local scholarly reference. No database-wide licence assumed."
UG_CREDIT = "Digital Rosetta Stone Project · Ugarit synoptic version II · J. Hensel, F. Naether and T. Yousef"
UCD = "Unicode " + unicodedata.unidata_version
LABELS = {k:v["label"] for k,v in load_catalogue()["scripts"].items()}
LABELS.update({"linear-a":"Linear A", "hiragana":"Hiragana", "latin":"Latin alphabet"})
READERS = {
    "linear-a": (sources.catalogues.linear_a, "linear-a", None, "catalogue ID"),
    "linear-b": (sources.catalogues.linear_b, "linear-b", "Mycenaean Greek", "transcribed syllabogram"),
    "indus": (sources.catalogues.indus, "indus", None, "catalogue ID"),
    "coptic": (sources.catalogues.coptic, "coptic", "Coptic", "letter"),
    "cuneiform": (sources.cuneiform.load, "cuneiform", None, "encoded sign"),
    "egyptian-tomb-texts": (sources.egypt.load, "egyptian-hieroglyphic", "Egyptian", "encoded sign"),
}
NAMES = {"linear-a":"SigLA", "linear-b":"DĀMOS", "indus":"CISI", "coptic":"Coptic Scriptorium",
         "cuneiform":"SAAo 1", "egyptian-tomb-texts":"AES tomb texts"}
BLOCKS = (
    ("hiragana",0x3040,0x30A0,"HIRAGANA LETTER "),
    ("latin",0x0041,0x007B,"LATIN "),
    ("greek",0x0370,0x0400,"GREEK "),
    ("coptic",0x03E2,0x03F0,"COPTIC "),
    ("coptic",0x2C80,0x2D00,"COPTIC "),
    ("phoenician",0x10900,0x10920,"PHOENICIAN LETTER "),
    ("lycian",0x10280,0x102A0,"LYCIAN LETTER "),
    ("aramaic",0x10840,0x10860,"IMPERIAL ARAMAIC LETTER "),
    ("syriac",0x0700,0x0750,"SYRIAC LETTER "),
    ("linear-a",0x10600,0x10780,"LINEAR A SIGN "),
    ("linear-b",0x10000,0x10080,"LINEAR B SYLLABLE "),
    ("anatolian-hieroglyphic",0x14400,0x14680,"ANATOLIAN HIEROGLYPH "),
    ("egyptian-hieroglyphic",0x13000,0x13430,"EGYPTIAN HIEROGLYPH "),
    ("old-persian-cuneiform",0x103A0,0x103E0,"OLD PERSIAN SIGN "),
    ("cuneiform",0x12000,0x12400,"CUNEIFORM SIGN "),
)


def _code(char):
    return f"U+{ord(char):04X}"


def _uid(script, token):
    return "sign:" + script + ":" + token


def _script(script):
    return "pgkeys:script:" + script


def _facets(script, language=None):
    attrs = dict(script=LABELS[script], training_approved=False)
    if language:
        attrs["language"] = language
    return attrs


def _unicode(g):
    for key in ("linear-a", "hiragana", "latin"):
        g.node(_script(key),"script",LABELS[key],UCD,**_facets(key))
    chapter = "https://www.unicode.org/versions/Unicode18.0.0/core-spec/chapter-18/"
    g.node("pgkeys:language:japanese","language","Japanese",UCD,language="Japanese",reference=chapter)
    g.edge(_script("hiragana"),"writes","pgkeys:language:japanese",UCD,reference=chapter)
    counts = Counter()
    for script, lo, hi, prefix in BLOCKS:
        for i in range(lo,hi):
            char = chr(i)
            name = unicodedata.name(char,"")
            if not name.startswith(prefix) or not char.isalpha():
                continue
            unit = _code(char)
            label = f"{char} · {name.removeprefix(prefix)}"
            uid = _uid(script,unit)
            g.node(uid,"sign",label,UCD,codepoint=unit,unicode_name=name,representation="Unicode character",
                   scope="reference",**_facets(script))
            g.edge(uid,"in_script",_script(script),UCD)
            counts[script] += 1
    return dict(version=unicodedata.unidata_version, characters=sum(counts.values()), scripts=dict(counts),
                scope="Selected Unicode ranges and assigned letter names, not physical observations")


def _metadata(name, path, cache):
    if name=="linear-a":
        docs = aegean.sigla_docs(cache)
    elif name=="linear-b":
        docs = defaultdict(list)
        for record in json.loads(path.read_bytes())["documents"]:
            docs["linear-b:"+str(record["trismegistos"])].append(record)
    elif name=="indus":
        return {k:dict(motif=v) for k,v in provenance._motifs(cache)}
    else:
        return {}
    result = {}
    for group, records in docs.items():
        fields = provenance._aegean(records, name=="linear-a")
        fields["object_type"] = fields.pop("object")
        result[group] = {k:v for k,v in fields.items() if v}
    return result


def _encoded_a():
    codes = {}
    for i in range(0x10600,0x10780):
        match = re.fullmatch(r"LINEAR A SIGN (AB?)([0-9]+)",unicodedata.name(chr(i),""))
        if match:
            key = match[1]+str(int(match[2]))
            if key in codes:
                raise ValueError("Ambiguous Linear A Unicode name")
            codes[key] = _uid("linear-a",_code(chr(i)))
    return codes


def _letters(form):
    letters = Counter()
    for char in unicodedata.normalize("NFD",form):
        if 0x370<=ord(char)<0x400 and char.isalpha() and unicodedata.name(char,"").startswith("GREEK "):
            letters[_uid("greek",_code(char))] += 1
    return letters


def _panel(g, name, paths, credit, cache):
    reader, script, language, representation = READERS[name]
    rows, attr = sources.rows_for(name,reader(*paths))
    metadata = _metadata(name,paths[0],cache)
    src = NAMES[name]
    facets = _facets(script,language)
    sign_ids = {}
    encoded = _encoded_a() if name=="linear-a" else {}
    counts = Counter(t for r in rows for t in r["tokens"])
    for token,total in sorted(counts.items()):
        if representation in ("letter","encoded sign"):
            uid = _uid(script,_code(token))
            label = token + " · " + _code(token)
        else:
            uid = _uid(script,token)
            label = token
        sign_ids[token] = uid
        g.node(uid,"sign",label,src,representation=representation, corpus=name, occurrences=total, **facets)
        g.edge(uid,"in_script",_script(script),src)
        if token in encoded:
            g.edge(uid,"matches_unicode_identifier",encoded[token],UCD,scope="A or AB code and integer only")
    for row in rows:
        group = row["group"]
        oid = "object-"+fingerprint([group])[:24]
        g.node(oid,"object",group,src,split=row["split"],corpus=name,**metadata.get(group,{}),**facets)
        g.edge(oid,"uses_script",_script(script),src)
        for token,n in sorted(Counter(row["tokens"]).items()):
            g.edge(oid,"contains_sign",sign_ids[token],src,count=n)
    return dict(credit=credit,sha256={p.name:sha(p) for p in paths}, parents=len(rows), observed_types=len(counts),
                occurrences=sum(counts.values()), **attr)


def _rosetta(g, path):
    _, data, _ = corpus.load(path)
    versions = {"H":("egyptian-hieroglyphic","Egyptian"), "D":("demotic","Egyptian"), "G":("greek","Ancient Greek")}
    src = "Rosetta · Ugarit"
    words = {}
    for i,(stream,(script,language)) in enumerate(versions.items(),1):
        version = f"pgkeys:version:rosetta-bm:{i}"
        counts = Counter(t for section in data.texts[stream].values() for t in section)
        for key, form in sorted(data.forms[stream].items()):
            uid = f"word:rosetta:{stream}:"+fingerprint([form])[:24]
            words[stream,key] = uid
            attrs = _facets(script,language)
            g.node(uid,"word",form,src,occurrences=counts[key],scope="editorial reference",
                   representation="Greek word form" if stream=="G" else "transliterated word form",**attrs)
            g.edge(uid,"in_version",version,src)
            g.edge(uid,"in_script",_script(script),src)
            if stream=="G":
                for sign,n in sorted(_letters(form).items()):
                    g.edge(uid,"contains_base_letter",sign,src,count=n,normalisation="Unicode NFD")
    alignments = Counter()
    for (s,t,section),links in data.gold.items():
        if s >= t:
            continue
        for origin,targets in links.items():
            a = words[s,data.texts[s][section][origin]]
            for j in targets:
                b = words[t,data.texts[t][section][j]]
                alignments[a,b] += 1
    for (a,b),count in sorted(alignments.items()):
        g.edge(a,"editorial_alignment",b,src,count=count,scope="Reference link only, possibly many-to-many")
    return dict(credit=UG_CREDIT,xml_sha256=corpus.XML_SHA256,forms={k:len(v) for k,v in data.forms.items()},
                aligned_pairs=len(alignments), scope="Editorial word links. No English stream or inferred sign correspondences.")


def _maya_ids(path, pinned):
    if path.is_symlink():
        raise ValueError("Do not link the Maya catalogue")
    if path.is_dir() and (path/"signs.jsonl").is_file():
        from ..research_source_common import completed_report, read_jsonl
        report, members, _ = completed_report(path,["signs.jsonl"])
        path = members["signs.jsonl"]
        records = read_jsonl(path,limit=100000)
        if report["table_rows"]["signs"] != len(records) or any(
                r["source_table"]!="signs" or r["trainingDataApproved"] is not False
                or r["databaseImportApproved"] is not False for r in records):
            raise ValueError("Expected a complete, reference-only TWKM signs table")
        values = [r["record"]["sign_no"] for r in records]
    else:
        import pyarrow.parquet as pq
        if path.is_dir():
            for part in ("data","signs"):
                if (path/part).is_symlink():
                    raise ValueError("Do not link the Maya catalogue")
                if (path/part).is_dir():
                    path = path/part
            if path.name!="signs":
                raise ValueError("Use the TWKM signs directory, a completed adapter report or the pinned file")
            path = path/"train-00000-of-00001.parquet"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing TWKM signs file")
        if pinned or path.name!="train-00000-of-00001.parquet" or path.parent.name!="signs":
            verify(path,TWKM_SHA)
        with pq.ParquetFile(path) as table:
            required = {"sign_no","source_snapshot_sha256","catalog_url","translation"}
            if not required.issubset(table.schema_arrow.names) or table.metadata.num_rows>100000:
                raise ValueError("Unexpected TWKM sign schema")
            values = table.read(columns=["sign_no"]).column(0).to_pylist()
    ids = [str(i) for i in values]
    if not ids or len(set(ids))!=len(ids) or any(not re.fullmatch(r"[0-9]{1,12}",v) for v in ids):
        raise ValueError("Missing, ambiguous or invalid TWKM sign number")
    return sorted(ids,key=int), sha(path)


def _maya(g, path, pinned=False):
    ids, digest = _maya_ids(path,pinned)
    name = "Bonn TWKM"
    ref = "https://classicmayan.org/portal/signcatalog"
    for value in ids:
        uid = _uid("maya","twkm:"+value)
        g.node(uid,"sign","TWKM "+value,name,representation="catalogue ID",scope="local scholarly reference",
               sign_no=value,reference=ref,**_facets("maya"))
        g.edge(uid,"in_script",_script("maya"),name)
    return dict(credit=TWKM_CREDIT,reference=ref,signs=len(ids),sha256=digest)


def _archive(base):
    candidates = [base/"catalogues-v1/ugarit.zip"]
    candidates += [p/"ugarit.zip" for p in sorted(base.glob("rosetta-[0-9]*")) if not p.is_symlink()]
    for path in candidates:
        if path.is_symlink():
            raise ValueError("Do not link the Ugarit archive")
        if path.is_file():
            return path


def ingest(g, root:Path, *, maya:Path|None=None):
    base = root/"post-submission"
    cache = base/"discovery-cache-v1"
    folder = base/"catalogues-v1"
    if any(p.is_symlink() for p in (base,cache,folder)):
        raise ValueError("Use real post-submission and inventory directories")
    report = {"unicode":_unicode(g), "missing":[], "training_approved":False, "reserved_test_evaluated":False}
    for phase in ("P57","P58"):
        for name,(files,credit) in sources.PANELS[phase].items():
            if not all((cache/k).exists() for k in files):
                report["missing"].append(name)
                continue
            paths = [sources.cached(cache,k,True) for k in files]
            report[name] = _panel(g,name,paths,credit,cache)
    archive = _archive(base)
    if archive:
        report["rosetta"] = _rosetta(g, archive)
    else:
        report["missing"].append("rosetta")
    default = folder/"twkm-signs.parquet"
    if maya is not None or default.exists():
        report["maya"] = _maya(g, maya or default, pinned=maya is None)
    else:
        report["missing"].append("maya")
    return report


def _stage(path, content, check):
    if path.is_symlink():
        raise ValueError("No linked inputs")
    if path.exists():
        check(path)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory)/path.name
        tmp.write_bytes(content())
        check(tmp)
        path.hardlink_to(tmp)


def _download_maya():
    with urlopen(TWKM_URL,timeout=90) as response:
        if not response.url.startswith("https://"):
            raise ValueError("Insecure catalogue redirect")
        return response.read(120000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--fetch-maya",action="store_true")
    parser.add_argument("--fetch-corpora",action="store_true")
    args = parser.parse_args()
    if not args.fetch_maya and not args.fetch_corpora:
        parser.error("Request --fetch-maya or --fetch-corpora")
    os.umask(0o077)
    base = args.root/"post-submission"
    folder = base/"catalogues-v1"
    if not base.is_dir() or base.is_symlink() or folder.is_symlink():
        parser.error("Use an existing research root with a real post-submission directory")
    folder.mkdir(exist_ok=True,mode=0o700)
    if args.fetch_maya:
        _stage(folder/"twkm-signs.parquet",_download_maya,lambda path:verify(path,TWKM_SHA))
        print("TWKM · sign numbers verified")
    if args.fetch_corpora:
        for k in sources.FILES:
            sources.cached(base/"discovery-cache-v1",k,False)
        _stage(_archive(base) or folder/"ugarit.zip",corpus.fetch,corpus.load)
        print("P57, P58 and Ugarit editions verified")


if __name__=="__main__":
    main()
