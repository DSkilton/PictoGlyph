"""Run eight studies on pinned public texts with stable query cohorts."""
import hashlib
import io
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from ..pg_canopus_transfer import sources
from ..pg_context_learning.study import ROOT, check_mount, environment as base_environment, lock, read_plan, saved
from ..pg_contextual_research import isicily
from ..pg_extended_research.common import json_write, sha
from ..pg_rosetta_research import corpus
from ..pg_rosetta_research.align import ARMS

PHASES = {"P35": "Expanded word alignment", "P36": "Phrase alignment", "P37": "Multilingual word alignment",
          "P38": "Greek as a pivot", "P39": "Transfer between documents and genres",
          "P40": "Metadata and translation retrieval", "P41": "Adaptive evidence weighting", "P42": "Anonymous token recovery"}
DEPENDENCIES = {"P35": ("rosetta", "canopus"), "P36": ("rosetta",), "P37": ("gold",), "P38": ("gold",),
                "P39": ("rosetta", "canopus", "sicily"), "P40": ("sicily",), "P41": ("rosetta", "canopus", "sicily"),
                "P42": ("rosetta",)}
HERE = Path(__file__).resolve().parent
REV = '71ecd92479ae7025a6d3a3b340edf14ffe148281'
URL = 'https://codeload.github.com/UgaritAlignment/Alignment-Gold-Standards/zip/' + REV
HASHES = {'lat': '281ba6e9b0e49d08c21d0b3b303b76c700dda9f8c098579521395a102a362978',
          'eng': '20f274234b87e05aa04b43f3f7f4a3069e24d792856bfd01f0c5cc5622e2ce45',
          'por': '0bf5c871f19f520efe92195f29760a7f91ea5377ed31c5a11352bd1a9d49c595'}


def environment():
    env = base_environment()
    env["code"].update({str(path.relative_to(ROOT)): sha(path) for path in sorted(HERE.iterdir())
                        if path.suffix in (".py", ".csv", ".json") and path.is_file()})
    return env


def _gold(path, offline):
    acquire = not offline and not path.exists()
    with (urlopen(URL, timeout=90) if acquire else path.open("rb")) as stream:
        if acquire and stream.geturl() != URL:
            raise ValueError("Unexpected redirect for Ugarit archive")
        data = stream.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError("Oversize archive")
    result = {}
    with ZipFile(io.BytesIO(data)) as archive:
        for lang, digest in HASHES.items():
            suffix = f"/grc-{lang}/grc-{lang}-goldstandards.json"
            matches = [i for i in archive.infolist() if i.filename.endswith(suffix)]
            if len(matches) != 1 or matches[0].file_size > 500_000:
                raise ValueError("Unexpected Ugarit archive contents")
            payload = archive.read(matches[0])
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError("Wrong Ugarit gold standard revision")
            result[lang] = json.loads(payload)
    if acquire:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            incoming = Path(tmp) / "verified.zip"
            incoming.write_bytes(data)
            incoming.replace(path)
    return result


def inputs(root, rosetta, phases, public_only, offline):
    base = root / "post-submission"
    cache = base / "contextual-cache"
    data, evidence = {}, {}
    if not offline:
        cache.mkdir(mode=0o700, exist_ok=True)
    for name in sorted({name for phase in phases for name in DEPENDENCIES[phase]}):
        print(f"Checking {name}", flush=True)
        if name == "rosetta":
            data["archive"], data[name], _ = corpus.load(rosetta / "ugarit.zip")
            evidence[name] = dict(url=corpus.URL, xml_sha256=corpus.XML_SHA256,
                                  archive_sha256=hashlib.sha256(data["archive"]).hexdigest())
        elif name == "canopus":
            from .words import canopus_panel
            data[name], _ = sources.load(base / "canopus-source-v1", offline)
            canopus_panel(data[name])
            evidence[name] = {k: dict(url=url, sha256=digest) for k, (url, _, digest) in sources.FILES.items()}
        elif name == "gold":
            data[name] = _gold(cache / f"gold-{REV}.zip", offline)
            evidence[name] = dict(url=URL, sha256=HASHES, credit="Ugarit Alignment Gold Standards")
        elif name == "sicily":
            path = cache / f"isicily-{isicily.REVISION}.zip"
            if not offline and not path.exists():
                isicily.fetch(path)
            corpora, evidence[name] = isicily.load(path)
            data["sicily-greek"] = corpora["sicily-greek"]
            data["snapshot"] = path
    return data, evidence


def evaluate(root, phase, arm, data, device, stage):
    from . import anonymous, context, polyglot, transfer, weighting, words
    methods = dict(P35=words.p35, P36=words.p36, P37=polyglot.p37, P38=polyglot.p38,
                   P39=transfer.p39, P40=context.p40, P41=weighting.p41, P42=anonymous.p42)
    rows = methods[phase](data, arm, device, stage)
    if phase == "P41":
        from . import metadata_gate
        rows.extend(metadata_gate.run(data, arm, device, stage))
    return rows


def prepare(root, rosetta, output, *, resume, offline, public_only):
    check_mount(root)
    if not (root / "post-submission").is_dir():
        raise ValueError("Check PICTOGLYPH_RESEARCH_ROOT")
    protected = [ROOT, rosetta, root / "annotations", root / "releases",
                 root / "post-submission/canopus-source-v1", root / "post-submission/contextual-cache"]
    if output.parent != root / "post-submission" or any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError("Use a separate run directory directly under post-submission")
    if resume != output.exists() or output.is_symlink() or (resume and not output.is_dir()):
        raise ValueError("Choose a new output, or use --resume with an existing run")
    _, evidence = inputs(root, rosetta, PHASES, public_only, offline or resume)
    plan = dict(schema=1, root=str(root), rosetta=str(rosetta), output=str(output), phases=list(PHASES),
                arms=list(ARMS), public_only=public_only, device="cpu" if public_only else "cuda",
                sicily_selected_fraction=.25, section_selected_fraction=.5, sources=evidence,
                environment=environment(), reserved_test_evaluated=False, scope="local noncommercial development")
    path = output / "plan.json"
    if resume:
        if plan != read_plan(output):
            raise ValueError("Inputs, code, environment or scope changed. Use a fresh run directory")
    else:
        output.mkdir(mode=0o700)
        json_write(path, plan)
        (output / "plan.sha256").write_text(sha(path) + "\n")
    return plan


def refresh(output, plan):
    from . import report
    with lock(output / ".report.lock"):
        results = saved(output, plan)
        report.write(output, plan, results)
    print(f"{len(results)}/{len(plan['arms']) * len(plan['phases'])} arms verified · {output / 'index.html'}", flush=True)
    return set(results)


def run_phase(output, phase, expected, worker):
    import torch

    plan = read_plan(output, expected)
    root = Path(plan["root"])
    check_mount(root)
    if (plan["phases"] != list(PHASES) or plan["arms"] != list(ARMS) or phase not in PHASES
            or environment() != plan["environment"]
            or plan["device"] != worker["device"] or plan["public_only"] != (worker["device"] == "cpu")):
        raise ValueError("Phase, checkout, interpreter or device changed since planning")
    torch.set_num_threads(1)
    if worker["device"] == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    with lock(output / f".{phase}.lock"):
        completed = refresh(output, plan)
        if all(f"{phase}-{arm}" in completed for arm in plan["arms"]):
            return
        data, evidence = inputs(root, Path(plan["rosetta"]), [phase], plan["public_only"], True)
        if any(v != plan["sources"][k] for k, v in evidence.items()):
            raise ValueError("Source identity changed since preflight")
        for arm in plan["arms"]:
            name = f"{phase}-{arm}"
            if name in completed:
                continue
            print(f"{name} · {PHASES[phase]} · {worker['device']}", flush=True)
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp)
                if worker["device"] == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                rows = evaluate(root, phase, arm, data, worker["device"], stage)
                if worker["device"] == "cuda":
                    worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                if not rows or environment() != plan["environment"] or read_plan(output, expected) != plan:
                    raise ValueError("Empty arm or configuration changed during evaluation")
                checksums = {p.name: sha(p) for p in stage.iterdir()}
                result = dict(phase=phase, arm=arm, worker=worker, rows=rows, checksums=checksums,
                              reserved_test_evaluated=False, plan_sha256=expected)
                json_write(stage / "results.json", result)
                (stage / "results.sha256").write_text(sha(stage / "results.json") + "\n")
                stage.rename(output / name)
            completed = refresh(output, plan)
