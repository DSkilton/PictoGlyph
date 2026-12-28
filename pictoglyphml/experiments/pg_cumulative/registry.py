"""P99. Build a local research index. Its outputs never enter the training path."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

from ..pg_evidence_atlas import builder
from ..pg_extended_research.common import sha
from .store import Graph, encode

HERE = Path(__file__).parent
SCRIPTS = {"sicily-greek":"Greek alphabet","linear-a":"Linear A","linear-b":"Linear B","indus":"Indus signs",
           "egyptian-tomb-texts":"Egyptian hieroglyphs","coptic":"Coptic alphabet","hiragana":"Hiragana",
           "cuneiform":"Cuneiform"}
STREAMS = {"Hieroglyphic Egyptian":("Egyptian hieroglyphs","Egyptian",1),
           "Demotic Egyptian":("Demotic","Egyptian",2),"Ancient Greek":("Greek alphabet","Ancient Greek",3)}


def _tag(n):
    return sha256(encode(n).encode()).hexdigest()


def _attributes(nodes, edges):
    facts = defaultdict(lambda:defaultdict(set))
    for key,n in nodes.items():
        kind = n["type"]
        if kind in ("script","language","site"):
            facts[key][kind].add(n["label"])
        if n.get("corpus") in SCRIPTS:
            facts[key]["script"].add(SCRIPTS[n["corpus"]])
        if n.get("stream") in STREAMS:
            script, lang, _ = STREAMS[n["stream"]]
            facts[key]["script"].add(script)
            facts[key]["language"].add(lang)
    for a,r,b in edges:
        if r in ("written_in","uses_script","in_language","attests_language","writes"):
            kind = nodes[b]["type"]
            if kind in ("language","script"):
                facts[a][kind].add(nodes[b]["label"])
        if r in ("period","site","material","object","catalogued_site"):
            facts[a]["site" if r=="catalogued_site" else r].add(nodes[b]["label"])
    for a,r,b in edges:
        if r in ("on","recorded_on"):
            for k,v in facts[b].items():
                facts[a][k].update(v)
        if r=="has_hypothesis":
            facts[b]["script"].update(facts[a]["script"])
        if r in ("supports","challenges","inconclusive"):
            facts[a]["outcome"].add(r)
    for a,r,b in edges:
        if r=="assesses":
            facts[a]["script"].update(facts[b]["script"])
    return facts


_PARTITIONS = {"train","training","dev","development","validation","valid","reference","reference_only"}
_FLAGS = {"test","reserved","holdout","private","is_private","is_test","is_reserved","reserved_test",
          "reserved_test_evaluated","test_evaluated","independent_test"}


def _development(data):
    if isinstance(data,dict):
        for name,value in data.items():
            key = name.casefold()
            if key in _FLAGS and value is not False:
                raise ValueError("Reserved object in development graph")
            if key in ("split","partition","dataset_split") and str(value).strip().casefold() not in _PARTITIONS:
                raise ValueError("Unrecognised development split")
            if isinstance(value,(dict,list)):
                _development(value)
    elif isinstance(data,list):
        for item in data:
            _development(item)


def import_graph(g, data, origin):
    builder.validate(data)
    _development(data)
    nodes = {n["id"]:n for n in data["nodes"]}
    edges = [(e["source"],e.get("relation",e.get("type")),e["target"]) for e in data["edges"]]
    facts = _attributes(nodes,edges)
    mapping = {}
    for raw,n in nodes.items():
        uid = raw
        if n.get("stream") in STREAMS:
            uid = f'{raw}:version-{STREAMS[n["stream"]][2]}'
        mapping[raw] = uid
        attrs = {k:v for k,v in n.items() if k not in ("id","label","type","source","uid","kind")}
        if n["type"]=="artefact" and n.get("place"):
            attrs["site"] = n["place"]
        for k,values in facts[raw].items():
            if values:
                attrs.setdefault(k, sorted(values))
        if data.get("badge") in ("Pilot","P83–P90","P91–P98","P91 + P98") and not attrs.get("script"):
            attrs["script"] = "Linear A"
        g.node(uid,n["type"],n["label"],origin,**attrs)
    for raw,n in nodes.items():
        if n.get("stream") in STREAMS:
            version = "pgkeys:version:rosetta-bm:"+str(STREAMS[n["stream"]][2])
            g.edge(mapping[raw],"section_of",version,origin)
    for e,(a,r,b) in zip(data["edges"],edges):
        attrs = {k:v for k,v in e.items() if k not in ("source","relation","target","type","source_id","target_id")}
        g.edge(mapping[a],r,mapping[b],origin,**attrs)


def _checked_plan(path):
    from ..pg_context_learning.study import ARMS, read_plan
    if path.is_symlink() or any((path/name).is_symlink() for name in ("plan.json","plan.sha256")):
        raise ValueError("Linked plan paths are not eligible")
    plan = read_plan(path)
    phases, arms = plan["phases"], plan["arms"]
    if (not isinstance(phases,list) or not phases or not isinstance(arms,list) or not arms
            or any(not isinstance(p,str) or not re.fullmatch("P[0-9]{1,3}",p) for p in phases)
            or any(a not in ARMS for a in arms) or len(set(phases))!=len(phases) or len(set(arms))!=len(arms)):
        raise ValueError("Invalid study design")
    for phase in phases:
        for arm in arms:
            folder = path/(phase+"-"+arm)
            if (folder.is_symlink() or not folder.is_dir() or any(f.is_symlink() for f in folder.iterdir())
                    or not all((folder/f).is_file() for f in ("results.json","results.sha256"))):
                raise ValueError("Missing or linked study files")
    return plan


def _register(g, path):
    from ..pg_context_learning.study import saved
    plan = _checked_plan(path)
    digest = sha(path/"plan.json")
    runs = saved(path,plan)
    phases = plan["phases"]
    if len(runs)!=len(phases)*len(plan["arms"]):
        raise ValueError("Incomplete study")
    for result in runs.values():
        _development(result["rows"])
    with g.savepoint():
        return _bind(g,plan,phases,digest,runs)


def _bind(g,plan,phases,digest,runs):
    device = "CPU" if plan.get("public_only") else "GPU"
    consecutive = [int(p[1:]) for p in phases] == list(range(int(phases[0][1:]),int(phases[-1][1:])+1))
    span = phases[0]+"–"+phases[-1] if consecutive and len(phases)>1 else " + ".join(phases)
    origin = f"{span} · {device} · {digest[:8]}"
    prior = plan.get("sources",{}).get("memory",{}).get("plan")
    g.db.execute("INSERT INTO run VALUES(?,?,?,?,?)",(digest,encode(phases),device,"development",prior))
    main = g.node("plan:"+digest,"study",span+" · "+device,origin,plan_sha256=digest,previous=prior)
    for name,run in runs.items():
        arm = g.node("plan:"+digest+":"+name,"fit",name,origin,phase=run["phase"],arm=run["arm"])
        g.edge(main,"includes",arm,origin)
        for file,checksum in run["checksums"].items():
            g.db.execute("INSERT INTO artifact VALUES (?,?,?,?)",(digest,name,file,checksum))
            if file.endswith((".npz",".pt",".safetensors","-memory.json")):
                key = g.node("artifact:"+checksum,"checkpoint" if not file.endswith("json") else "training index",
                             file,origin,sha256=checksum,phase=run["phase"])
                g.edge(arm,"saved",key,origin)
        for i,row in enumerate(run["rows"]):
            if "dataset" not in row:
                continue
            entry = {k:row[k] for k in ("dataset","method","metric","status","n","value","control","eval_sha256") if k in row}
            stamp = str(row["dataset"])
            for prefix,script in SCRIPTS.items():
                if stamp.startswith(prefix):
                    entry["script"] = script
                    break
            label = " · ".join(str(row.get(k,"")) for k in ("dataset","method","metric"))
            result = g.node(f"{arm}:{i}","score",label,origin,phase=run["phase"],arm=run["arm"],**entry)
            g.edge(arm,"measured",result,origin)
    return main,prior


def _snapshots(atlas):
    if atlas is None:
        return []
    if not atlas.is_file() or atlas.is_symlink():
        raise ValueError("Select an offline PictoGlyph atlas")
    marker = '<script type="application/json" id="graphs">'
    body = atlas.read_text(encoding="utf-8")
    if marker not in body:
        raise ValueError("Unrecognised atlas")
    docs = json.loads(body.split(marker,1)[1].split("</script>",1)[0])
    if not isinstance(docs,list) or any(not isinstance(doc,dict) for doc in docs):
        raise ValueError("Expected a list of snapshots")
    return docs


def collect(g, root, atlas, info):
    seen = set()
    def include(data, origin):
        digest = _tag([data["nodes"],data["edges"]])
        if digest in seen:
            return
        import_graph(g,data,origin)
        info["graphs"].append(dict(name=origin,content_sha256=digest))
        seen.add(digest)
    include(builder.reference(),"Translation keys")
    for path in builder.series(root):
        if path.name=="graph.json":
            continue
        try:
            if path.name=="evidence-graph.json":
                _checked_plan(path.parent)
            docs = builder.from_file(path,checked=True)
        except (ValueError,OSError,KeyError,TypeError,AttributeError,IndexError) as error:
            info["skipped"].append(path.parent.name+" · graph unavailable")
            print("Skipped graph",path.parent.name,error,flush=True)
            continue
        for doc in docs:
            include(doc,doc["title"]+" · "+path.parent.name)
    for doc in _snapshots(atlas):
        if doc.get("category") not in ("Reference","Discovery","Research","Rosetta"):
            continue
        include(doc,doc["title"]+" · imported atlas")
    linked = []
    for path in sorted((root/"post-submission").iterdir()):
        if path.is_symlink() or not re.match(r"^p\d+-p\d+-",path.name) or not (path/"plan.sha256").is_file():
            continue
        if any((path/name).is_symlink() for name in ("plan.json","plan.sha256")):
            raise ValueError("Linked plan paths are not eligible")
        try:
            linked.append(_register(g,path))
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as error:
            print("Skipped study",path.name,error,flush=True)
            info["skipped"].append(path.name+" · incomplete or incompatible study")
    for fit,prev in linked:
        if prev and "plan:"+prev in g.ids:
            g.edge(fit,"reuses_training_memory","plan:"+prev,"Study lineage")


def bridges(g):
    systems = {name:uid for uid,name in g.db.execute("SELECT uid,label FROM node WHERE kind='script' AND uid LIKE 'pgkeys:script:%'")}
    forms, references = defaultdict(set), defaultdict(set)
    counts = defaultdict(int)
    records = g.db.execute("""SELECT uid,kind,node.label,body,provenance.label FROM node
        JOIN description USING(n) JOIN provenance USING(s)
        WHERE kind IN ('score','subject','pattern','candidate','hypothesis','sign')
        AND (kind!='sign' OR uid LIKE 'sign:linear-a:%')""")
    for uid,kind,label,body,source in records:
        item = json.loads(body)
        script = item.get("script")
        if kind=="score" and uid.startswith("plan:") and isinstance(script,str) and script in systems:
            g.edge(uid,"evaluated_on_script",systems[script],source)
            counts["script_scores"] += 1
        if script!="Linear A" and script!=["Linear A"]:
            continue
        if kind in ("pattern","sign") and isinstance(item.get("catalogue"),str):
            forms[item["catalogue"].replace(" → ","-")].add(uid)
        if kind in ("subject","candidate","hypothesis"):
            references[label.split(" · ",1)[0]].add(uid)
    for label,subjects in references.items():
        matches = forms.get(label,set())
        if len(matches)!=1:
            continue
        for subject in subjects:
            g.edge(subject,"matches_catalogue_label",next(iter(matches)),"Linear A label comparison",
                   label=label,scope="Exact catalogue label only. No meaning or independent replication implied.")
            counts["label_matches"] += 1
    return dict(counts)


def render(g,dest,info):
    here = HERE / "web"
    page = (here/"index.html").read_text().replace("/*STYLE*/",(here/"style.css").read_text())
    js = "\n".join((here/f).read_text() for f in ("map.js","app.js"))
    start,end = page.split("/*GRAPH*/")
    start = start.replace("/*INFO*/",encode(info))
    end = end.replace("/*APP*/",js)
    with dest.open("x",encoding="utf8") as out:
        out.write(start)
        g.dump(out)
        out.write(end)


def build(root,output,*,snapshot=None,maya=None,atlas=None,unicode=False,languages=None):
    from . import catalogues
    from . import snapshot as import_sqlite
    from .study import check_mount,ROOT
    check_mount(root)
    if not (root/"post-submission").is_dir() or (root/"post-submission").is_symlink():
        raise ValueError("Missing post-submission research directory")
    if output.exists() or output.is_symlink() or output.is_relative_to(ROOT) or not output.parent.is_dir():
        raise ValueError("Choose a fresh private output directory outside the checkout")
    info = dict(schema=1, training_approved=False, reserved_test_evaluated=False, graphs=[], skipped=[])
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        g = Graph(stage/"registry.sqlite3")
        try:
            collect(g,root,atlas,info)
            info["catalogues"] = catalogues.ingest(g,root,maya=maya)
            if unicode:
                from . import unicode_index
                info["unicode"] = unicode_index.ingest(g)
            if languages:
                from .languages import ingest
                info["languages"] = ingest(g,languages)
            if snapshot:
                info["snapshot"] = import_sqlite.ingest(g,snapshot)
            info["bridges"] = bridges(g)
            g.finish(info)
            print(f'P99 · {info["node"]:,} nodes · {info["edge"]:,} links · {info["run"]} verified runs',flush=True)
            render(g,stage/"index.html",info)
        finally:
            g.db.close()
        (stage/"manifest.json").write_text(json.dumps(info,indent=2,ensure_ascii=False))
        (stage/"checksums.json").write_text(encode({p.name:sha(p) for p in stage.iterdir()}))
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        os.rename(stage,output)
    print(output/"index.html",flush=True)
