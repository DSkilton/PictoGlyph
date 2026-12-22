from itertools import product


def build(config):
    views = sorted(config.get("views", {}))
    if config.get("image_root"):
        views += ["ink16", "ink32"]
    seeds = config.get("seeds", [17, 41, 83])
    text_modes = ["words", "chars"] + ["cache:" + name for name in sorted(config.get("text_views", {}))]
    splits = ["fixed"] + ["source:" + s for s in config.get("holdout_sources", [])]
    jobs = []

    def add(family, subset="all", splits_to_use=None, **params):
        for split, seed in product(splits_to_use or splits, seeds):
            jobs.append({"family": family, "subset": subset, "split": split, "seed": seed, **params})

    for name in views:
        add("visual", views=[name])
        for k in (8, 32):
            add("cluster", views=[name], k=k)
        for control in ("real", "shuffle", "missing"):
            add("visual", views=[name], use_metadata=True, control=control, weights=[1., .25])
        for fields in (["date_min", "date_max"], ["region", "latitude", "longitude"], ["material", "style"], ["source"]):
            add("visual", views=[name], use_metadata=True, fields=fields, weights=[1., .25])
        for mode in text_modes:
            add("geometry", "linked", views=[name], text_mode=mode)
            for method in ["ridge", "cca"] + (["infonce", "sigmoid"] if config.get("deep") else []):
                for control in ("real", "shuffle"):
                    add("alignment", "linked", views=[name], text_mode=mode, method=method, control=control)
            add("alignment", "linked", views=[name], text_mode=mode, method="ridge", control="source")
        for field in ("date_min", "region", "material", "style", "script", "language", "damage"):
            add("relationship", views=[name], field=field, match_script=field != "script")
        for weight, control in ((0., "real"), (.25, "real"), (.25, "shuffle"), (1., "real"), (1., "shuffle")):
            add("graph", views=[name], weight=weight, control=control)
        add("transfer", views=[name])
        for mode, radius in product(("causal", "masked"), (1, 2)):
            for control in ("real", "shuffle"):
                add("visual_neighbour", "sequence", views=[name], mode=mode, radius=radius, control=control, text_weight=0.)
            add("visual_neighbour", "sequence", views=[name], mode=mode, radius=radius, control="real", text_weight=.5)
        for weight in (0., .25, .5, 1.):
            add("decode", "sequence", views=[name], radius=2, lm_weight=weight)

        if config.get("partial_target_views", []) and name in config["partial_target_views"]:
            for weight in (.25, .5, .75):
                add("sequence", "sequence", views=[name], mode="masked", radius=2, method="ngram", visual_weight=weight)
    if len(views) > 1:
        add("visual", views=views, parallel=True)
        add("cluster", views=views, k=32)
        for left, right in product(views, views):
            if left < right:
                add("visual", views=[left, right], weights=[1., 1.], parallel=True)
    add("visual", views=[], use_metadata=True, control="real")
    add("visual", views=[], use_metadata=True, fields=["source"])
    add("visual", views=[], use_metadata=True, control="shuffle")
    for mode, field in product(text_modes, ("date_min", "region", "material", "style", "script", "language")):
        add("relationship", "linked", text_mode=mode, field=field, match_script=field != "script")
    for mode, radius in product(("causal", "masked"), (1, 2, 4)):
        for method in ("unigram", "ngram") + (("transformer",) if config.get("deep") else ()):
            add("sequence", "sequence", mode=mode, radius=radius, method=method, control="real")
            if method != "unigram":
                add("sequence", "sequence", mode=mode, radius=radius, method=method, control="shuffle")
    return [{"id": f"pgx-{i:05d}", **job} for i, job in enumerate(jobs, 1)]
