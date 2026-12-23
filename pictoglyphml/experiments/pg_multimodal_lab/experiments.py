from collections import defaultdict

import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
from sklearn.cluster import KMeans

from .data import META, meta_features, load_view, normalise, pixels, reduce_train, text_features
from .metrics import ranking, ranked_labels, shuffled_indices, summary
from . import sequence


def view(config, cohort, name):
    matrix = pixels(config, cohort, int(name[3:])) if name.startswith("ink") else load_view(config, name, cohort)
    return cohort.split(matrix)


def combine(parts, weights=None):
    weights = weights or [1.] * len(parts)
    return tuple(normalise(np.concatenate([normalise(p[i]) * np.sqrt(w) for p, w in zip(parts, weights, strict=True)], axis=1)) for i in (0, 1))


def supervise(cohort, a, seed):
    keep = np.array([bool(r["label"]) for r in cohort.train])
    labels = [r["label"] for r in cohort.train if r["label"]]
    if len(set(labels)) < 2:
        raise ValueError("Need at least two known classes")
    model = LogisticRegression(max_iter=500, random_state=seed).fit(a[0][keep], labels)
    qrows = [r for r in cohort.val if r["label"]]
    mask = np.array([bool(r["label"]) for r in cohort.val])
    if not qrows:
        raise ValueError("No validation labels")
    return ranked_labels(model.predict_proba(a[1][mask]), model.classes_, qrows, probabilities=True)


def _metadata(job, cohort):
    fields = tuple(job.get("fields", META))
    result = meta_features(cohort, fields, job["seed"])
    if job.get("control") == "shuffle":
        return tuple(array[shuffled_indices(rows, job["seed"] + index)] for index, (array, rows) in enumerate(zip(result, (cohort.train, cohort.val))))
    if job.get("control") == "missing":
        return tuple(np.zeros_like(array) for array in result)
    return result


def visual_experiment(config, cohort, job):
    names = job.get("views", [])
    features = [view(config, cohort, name) for name in names]
    if job.get("use_metadata"):
        features.append(_metadata(job, cohort))
    a = combine(features, job.get("weights"))
    results = {"label_retrieval": ranking(a[1], a[0], cohort.val, cohort.train)}
    if any(r["label"] for r in cohort.val):
        results["linear_probe"] = supervise(cohort, a, job["seed"])
    if job.get("parallel"):
        results["independent_parallel"] = ranking(a[1], a[0], cohort.val, cohort.train, "parallel_id")
    return results


def alignment(config, cohort, job):
    a = view(config, cohort, job["views"][0])
    b = text_features(cohort, job["text_mode"], job["seed"], config)
    if job.get("control") in ("shuffle", "group_shuffle"):
        field = "group" if job["control"] == "group_shuffle" else "source"
        permutation = shuffled_indices(cohort.train, job["seed"], field)
        b = (b[0][permutation], b[1])
    if job.get("control") == "source":
        b = meta_features(cohort, ("source",), job["seed"])
    method, seed = job["method"], job["seed"]
    if method == "ridge":
        left = Ridge(alpha=job.get("alpha", 10)).fit(a[0], b[0]).predict(a[1])
        right = Ridge(alpha=job.get("alpha", 10)).fit(b[0], a[0]).predict(b[1])
        image_query, text_gallery, text_query, image_gallery = left, b[1], right, a[1]
    elif method == "cca":
        a, b = reduce_train(*a, dimension=48, seed=seed), reduce_train(*b, dimension=48, seed=seed)
        dimension = min(12, a[0].shape[1], b[0].shape[1], len(a[0])-1)
        if dimension < 1:
            raise ValueError("Insufficient CCA training samples")
        model = CCA(n_components=dimension, max_iter=700).fit(a[0], b[0])
        left, right = model.transform(a[1], b[1])
        image_query, text_gallery, text_query, image_gallery = left, right, right, left
    else:
        from .neural import contrastive
        left, right = contrastive(*[a[0], b[0], a[1], b[1]], config, seed, method)
        image_query, text_gallery, text_query, image_gallery = left, right, right, left
    return {
        "image_to_text_paired": ranking(image_query, text_gallery, cohort.val, cohort.val, "id", False),
        "text_to_image_paired": ranking(text_query, image_gallery, cohort.val, cohort.val, "id", False),
        "image_to_text_parallel": ranking(image_query, text_gallery, cohort.val, cohort.val, "parallel_id"),
        "text_to_image_parallel": ranking(text_query, image_gallery, cohort.val, cohort.val, "parallel_id"),
    }


def relationship(config, cohort, job):
    a = view(config, cohort, job["views"][0]) if job.get("views") else text_features(cohort, job["text_mode"], job["seed"], config)
    features = normalise(a[1])
    rows, field = cohort.val, job["field"]
    rng = np.random.default_rng(job["seed"])
    pairs = []
    by_source = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get(field):
            by_source[r["source"]].append(i)
    candidates = [indices for indices in by_source.values() if len(indices) >= 2]
    if not candidates:
        raise ValueError(f"No within-source pairs with known {field}")
    def same(a, b):
        if field == "date_min":
            return abs(float(a) - float(b)) <= job.get("year_band", 100)
        return a == b
    for _ in range(config.get("max_pairs", 5000) * 4):
        indices = candidates[int(rng.integers(len(candidates)))]
        i, j = rng.choice(indices, 2, replace=False)
        if rows[i]["group"] == rows[j]["group"]:
            continue
        if job.get("match_script", True) and rows[i]["script"] != rows[j]["script"]:
            continue
        if i > j:
            i, j = j, i
        pairs.append((i, j))
        if len(pairs) >= config.get("max_pairs", 5000):
            break
    pairs = sorted(set(pairs))
    if not pairs:
        raise ValueError("No eligible matched cross-artefact pairs")
    values = [r.get(field, "") for r in rows]
    scores = np.array([float(features[i] @ features[j]) for i, j in pairs])
    actual = np.array([same(values[i], values[j]) for i, j in pairs])
    if len(set(actual)) != 2:
        raise ValueError("Matched pairs lack both positive and negative examples")
    observed = float(roc_auc_score(actual, scores))
    null = []
    for iteration in range(config.get("permutations", 100)):
        keys = [{"block": r["source"] + "::" + (r["script"] if job.get("match_script", True) else "") + "::" + str(bool(r.get(field)))} for r in rows]
        permutation = shuffled_indices(keys, job["seed"] + iteration + 1, "block")
        shuffled = np.array([same(values[permutation[i]], values[permutation[j]]) for i, j in pairs])
        if len(set(shuffled)) == 2:
            null.append(float(roc_auc_score(shuffled, scores)))
    return {"pairs": len(pairs), "positive": int(actual.sum()), "negative": int((~actual).sum()), "auc": observed, "positive_mean_cosine": float(scores[actual].mean()), "negative_mean_cosine": float(scores[~actual].mean()), "null_mean": float(np.mean(null)) if null else None, "permutation_p_exploratory": float((1 + sum(x >= observed for x in null)) / (1 + len(null))) if null else None, "valid_permutations": len(null), "caution": "Pairs are dependent; permutation is a source/script-blocked exploratory null, not historical causation."}


def clustering(config, cohort, job):
    names = job.get("views", [])
    a = combine([view(config, cohort, name) for name in names] + ([_metadata(job, cohort)] if job.get("use_metadata") else []))
    k = min(job["k"], len(cohort.train))
    if k < 2:
        raise ValueError("Need two training observations")
    model = KMeans(n_clusters=k, n_init=10, random_state=job["seed"]).fit(a[0])
    assignments = model.predict(a[1])
    pca = PCA(n_components=2, random_state=job["seed"]).fit(a[0])
    projected = pca.transform(a[1])
    rows = [{"id": row["id"], "group": row["group"], "label": row["label"], "cluster": int(cluster), "pc1": float(position[0]), "pc2": float(position[1]), "source": row["source"], "script": row["script"], "distance_to_centroid": float(np.linalg.norm(feature - model.cluster_centers_[cluster]))} for row, cluster, position, feature in zip(cohort.val, assignments, projected, a[1], strict=True)]
    report = {}
    for field in ("label", "script", "source", "style", "material", "region", "damage", "language", "document_type"):
        known = [(r[field], c) for r, c in zip(cohort.val, assignments) if r.get(field)]
        if len(known) > 1 and len({label for label, _ in known}) > 1:
            labels, clusters = zip(*known)
            report[field] = {"n": len(labels), "ari": float(adjusted_rand_score(labels, clusters)), "nmi": float(normalized_mutual_info_score(labels, clusters))}
    return report, rows


def graph(config, cohort, job):
    a = view(config, cohort, job["views"][0])
    source = a[0].copy()
    keys = [r.get("parallel_id", "") for r in cohort.train]
    if job.get("control") == "shuffle":
        keys = [keys[i] for i in shuffled_indices(cohort.train, job["seed"])]
    links = defaultdict(list)
    for i, key in enumerate(keys):
        if key:
            links[key].append(i)
    counts = 0
    for i, key in enumerate(keys):
        neighbours = [j for j in links.get(key, []) if cohort.train[j]["group"] != cohort.train[i]["group"]]
        if neighbours:
            source[i] = normalise((a[0][i] + job["weight"] * a[0][neighbours].mean(0))[None])[0]
            counts += 1
    if not counts and job["weight"] > 0:
        raise ValueError("No independent training parallel edges")
    results = {"label_retrieval": ranking(a[1], source, cohort.val, cohort.train), "independent_parallel": ranking(a[1], source, cohort.val, cohort.train, "parallel_id")}
    return results, {"modified_references": counts, "weight": job["weight"]}


def transfer(config, cohort, job):
    features = view(config, cohort, job["views"][0])
    rows, results = [], []
    for i, row in enumerate(cohort.val):
        if not row.get("parallel_id"):
            continue
        other = [j for j, ref in enumerate(cohort.train) if ref["script"] != row["script"]]
        if other:
            results.extend(ranking(features[1][i:i+1], features[0][other], [row], [cohort.train[j] for j in other], "parallel_id"))
    if not results:
        raise ValueError("No cross-script queries with independent parallel references")
    return {"cross_script_parallel": results}


def geometry(config, cohort, job):
    from scipy.stats import spearmanr
    a = normalise(view(config, cohort, job["views"][0])[1])
    b = normalise(text_features(cohort, job["text_mode"], job["seed"], config)[1])
    if len(a) < 3:
        raise ValueError("Need at least three aligned observations")
    rng = np.random.default_rng(job["seed"])
    rows = cohort.val
    n = len(a)
    i, j = rng.integers(n, size=(2, min(config.get("max_pairs", 5000) * 4, 100000)))
    use = np.array([x != y and rows[x]["group"] != rows[y]["group"] and rows[x]["source"] == rows[y]["source"] for x, y in zip(i, j)])
    i, j = i[use][:config.get("max_pairs", 5000)], j[use][:config.get("max_pairs", 5000)]
    if len(i) < 3:
        raise ValueError("Too few cross-group, within-source pairs")
    def similarity(x):
        return np.einsum("ij,ij->i", x[i], x[j])
    def finite_correlation(x, y):
        rho = float(spearmanr(x, y).statistic)
        return rho if np.isfinite(rho) else None
    def cka(x, y):
        x, y = x - x.mean(0), y - y.mean(0)
        # Gram form is bounded by the validation cohort, not encoder width.
        k, l = x @ x.T, y @ y.T
        norm = np.linalg.norm(k) * np.linalg.norm(l)
        return float((k*l).sum()/norm) if norm else None
    perm = shuffled_indices(rows, job["seed"] + 1)
    real = finite_correlation(similarity(a), similarity(b))
    shuffled = finite_correlation(similarity(a), similarity(b[perm]))
    overlaps = []
    for index in range(n):
        eligible = [j for j in range(n) if rows[j]["group"] != rows[index]["group"]]
        k = min(10, len(eligible))
        if not k:
            continue
        ix = np.array(eligible)
        aa = ix[np.argsort(-(a[ix] @ a[index]), kind="stable")[:k]]
        bb = ix[np.argsort(-(b[ix] @ b[index]), kind="stable")[:k]]
        overlaps.append(len(set(aa) & set(bb)) / k)
    return {"n": n, "matched_pairs": len(i), "rsa_spearman": real, "rsa_shuffled": shuffled, "linear_cka": cka(a, b), "cka_shuffled": cka(a, b[perm]), "neighbour_overlap_at_10": float(np.mean(overlaps)) if overlaps else None}


def dispatch(config, cohort, job, out):
    family = job["family"]
    extras, predictions = {}, {}
    if family == "visual":
        predictions = visual_experiment(config, cohort, job)
    elif family == "alignment":
        predictions = alignment(config, cohort, job)
    elif family == "geometry":
        extras = geometry(config, cohort, job)
    elif family == "relationship":
        extras = relationship(config, cohort, job)
    elif family == "cluster":
        extras, records = clustering(config, cohort, job)
        from .data import write_rows
        write_rows(out / "clusters.csv", records)
    elif family == "graph":
        predictions, extras = graph(config, cohort, job)
    elif family == "transfer":
        predictions = transfer(config, cohort, job)
    elif family == "visual_neighbour":
        visual = view(config, cohort, job["views"][0])
        predictions = {"image_neighbours_" + job["mode"]: sequence.visual_neighbour_run(cohort, job, visual)}
    elif family == "decode":
        from .data import write_rows
        extras, rows, segments = sequence.decode_run(cohort, job, view(config, cohort, job["views"][0]), config)
        write_rows(out / "decoded_tokens.csv", rows)
        write_rows(out / "decoded_segments.csv", segments)
    elif family == "sequence":
        visual = view(config, cohort, job["views"][0]) if job.get("visual_weight", 0) else None
        predictions = {"next_sign" if job["mode"] == "causal" else "missing_sign": sequence.run(cohort, job, config, visual)}
    else:
        raise ValueError(f"Unknown family {family}")
    from .data import write_rows
    for key, rows in predictions.items():
        write_rows(out / f"{key}.csv", rows)
    return {"metrics": {key: summary(rows, job["seed"]) for key, rows in predictions.items()}, "diagnostics": extras}
