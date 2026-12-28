"""Find equivalent CUDA plans across output names. Submit still verifies every input and result on resume."""
import csv
from pathlib import Path

from pictoglyphml.experiments.pg_context_learning.study import read_plan
from pictoglyphml.experiments.pg_full_library import scope as decisions
from pictoglyphml.experiments.pg_full_library import workflow as full
from pictoglyphml.experiments.pg_image_library import workflow as images
from pictoglyphml.experiments.pg_unified import workflow as unified

SUITES = {"115": unified, "123": images, "131": full}


def _settings(base, phase, library, graph, previous):
    settings = dict(study=SUITES[phase].STUDY, root=str(base.parent), device="cuda")
    if phase == "115":
        return dict(settings, previous=str(previous), extended=False, scope="local noncommercial development")
    settings.update(panel="all", epochs=24, library=str(library), archive=str(base / "images_background.zip"))
    if phase == "123":
        return dict(settings, requested=["auto"], graph=str(graph), resnet18=True)
    return dict(settings, passes=1, seed=119, local_academic=True)


def _scope_matches(plan, base, library, scope):
    if not plan["index"]["sha256"] or "rows" not in plan["parquet"] or "status" not in plan["bullinger"]:
        return False
    path = Path(plan["decisions"]) if plan["decisions"] else None
    if scope is not None and path != scope:
        return False
    if scope is None and path is not None:
        if path.parent != base or path.suffix != ".csv" or path.resolve() != path:
            return False
        if any(row["action"] != "HOLD" for row in plan["scope"]["decisions"].values()):
            return False
    return plan["scope"] == decisions.review(library, path)


def _progress(output, phase):
    if phase == "131":
        folders = [key + "-scores" for arch in full.JOBS for key in full.names(arch)]
    else:
        folders = ["result"] if phase == "115" else [*images.ARMS, "sequence", "result"]
    saved = sum((output / folder / "receipt.sha256").is_file() for folder in folders)
    return saved, (output / "plan.json").stat().st_mtime_ns, output.name


def find_saved(base: Path, phase: str, library: Path, graph: Path, previous: Path, scope: Path | None) -> Path | None:
    """Prefer the most completed matching run, then the newest. Never inherit a private opt-in implicitly."""
    settings = _settings(base, phase, library, graph, previous)
    candidates = []
    for output in base.iterdir():
        try:
            if output.is_symlink() or not output.is_dir() or not (output / "plan.sha256").is_file():
                continue
            images._check_paths(base.parent, output, None)
            if (images._file(output / "plan.json").stat().st_size > 8_388_608
                    or images._file(output / "plan.sha256").stat().st_size > 128):
                continue
            plan = read_plan(output)
            if any(type(plan.get(k)) is not type(v) or plan.get(k) != v for k, v in settings.items()):
                continue
            if phase == "131" and not _scope_matches(plan, base, library, scope):
                continue
            candidates.append((output, plan))
        except (KeyError, OSError, ValueError, TypeError, AttributeError, RuntimeError, csv.Error):
            continue

    if not candidates:
        return None
    environment = SUITES[phase].environment()
    candidates = [(output, plan) for output, plan in candidates if plan.get("environment") == environment]
    if not candidates:
        return None
    print(f"P{phase} · checking sources of {len(candidates)} earlier plan(s)", flush=True)
    if phase == "115":
        settings["sources"] = unified._identity(*unified.inputs(base.parent, previous, False))
    else:
        settings["sources"] = images.sources(base.parent, Path(settings["archive"]), library,
                                             graph if phase == "123" else None, ["auto"], offline=True)
        if phase == "123":
            from pictoglyphml.experiments.pg_image_library import sequence
            settings["sequence"] = sequence.identity(base.parent)
    matches = [output for output, plan in candidates if all(plan.get(k) == v for k, v in settings.items())]
    return max(matches, key=lambda output: _progress(output, phase), default=None)
