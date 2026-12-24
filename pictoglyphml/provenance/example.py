"""Create synthetic PictoGlyph validation results without training a model."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean


_RANKS = {
    "learned_visual": (1, 1, 1, 1, 1, 2, 2, 4, 8, 16),
    "learned_context_layout": (1, 1, 2, 2, 4, 4, 8, 8, 16, 16),
    "learned_joint": (1, 1, 1, 1, 1, 1, 1, 2, 2, 4),
    "learned_late": (1, 1, 1, 1, 1, 1, 2, 2, 4, 10),
}


def _digest(name):
    return hashlib.sha256(f"synthetic:{name}".encode()).hexdigest()


def _observation(number):
    identifier = f"synthetic-{number:02d}"
    relevance = {"observation_id": identifier, "parallel_group": f"group-{number % 5}",
                 "reviewer": "synthetic", "evidence": "Synthetic group assignment"}
    return {"observation_id": identifier, "revision_sha256": _digest(identifier),
            "partition": "reference" if number < 20 else "validation", "relevance": relevance}


def _metrics(ranks):
    hits = {f"top_{k}": fmean(rank <= k for rank in ranks) for k in (1, 5, 10)}
    group_hits = [fmean(rank == 1 for rank in ranks[group::5]) for group in range(5)]
    return {"queries": len(ranks), "unsupported": 0, "top_score_tied_queries": 0, **hits,
            "mrr": fmean(1 / rank for rank in ranks), "macro_top_1": fmean(group_hits)}


def _configuration():
    arguments = {
        "observations": "synthetic-release", "embeddings": "synthetic-embeddings",
        "relevance": "development_relevance.csv", "output": "synthetic-run", "device": "cpu",
        "seeds": [17], "batch_size": 4, "lr": 0.001, "metadata_dropout": 0.15, "late_weight": 0.25,
        "baseline_only": False, "attention": False, "ablation": False, "no_tensorboard": True,
        "modality_fusion": False, "fusion_dimension": 256, "fusion_plots": False,
        "epochs": 10, "patience": 3, "min_delta": 0.001, "lr_patience": 2, "fixed_budget": False,
    }
    profile = {"model": "synthetic", "revision": "v1", "device": "cpu", "count": 30,
               "observations_sha256": _digest("observations"), "vectors_sha256": _digest("vectors"),
               "evidence_sha256": _digest("evidence"), "implementation_sha256": _digest("embeddings"),
               "test_vectors_excluded": True, "torch": "synthetic", "transformers": "synthetic"}
    encoder = {"vocabulary": {"material": ["synthetic"]}, "numeric_mean_scale": {}, "dimension": 1}
    implementation = {name: _digest(name) for name in ("pg_observation_learning.py",
                                                       "pg_observation_embeddings.py", "pg_observation_features.py")}
    return {"arguments": arguments, "profile": profile, "relevance_sha256": _digest("relevance"),
            "shared_encoder": encoder, "individual_encoder": encoder, "implementation_sha256": implementation,
            "reference": 20, "validation": 10, "historical_metadata_available": True, "device": "cpu",
            "note": "Synthetic development fixture. All ranks and source fingerprints are illustrative."}


def _write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def create_run(directory: Path) -> None:
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    seed = directory / "seed-17"
    seed.mkdir()
    comparison = {name: _metrics(ranks) for name, ranks in _RANKS.items()}
    metrics = ("top_1", "top_5", "top_10", "mrr", "macro_top_1")
    aggregate = {name: {key: {"mean": scores[key], "std": 0.0} for key in metrics}
                 for name, scores in comparison.items()}
    _write(directory / "configuration.json", _configuration())
    _write(directory / "vector_index.json", [_observation(i) for i in range(30)])
    _write(seed / "comparison.json", comparison)
    _write(directory / "summary.json", {"per_seed": [comparison], "aggregate": aggregate, "partition": "validation"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create_run(parser.parse_args().directory)
