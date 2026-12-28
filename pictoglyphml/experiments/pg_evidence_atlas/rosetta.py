"""Offline views of the P28 primary overlap matrices and the P29 combined retrieval panel."""
from itertools import combinations

from ..pg_rosetta_research.corpus import STREAMS


def _graph(title, note, nodes, edges, **details):
    return dict(title=title, note=note, nodes=nodes, edges=edges, scope="descriptive development comparisons",
                reserved_test_evaluated=False, training_approved=False, **details)


def _sections(summary, stream, pair, panel):
    sections = panel["sections"]
    n = len(sections)
    matrices = panel["graphs"]
    if (not n or n != panel["n"] or len(matrices) != 2 or
            any(type(i) is not int or i < 1 for i in sections) or sorted(set(sections)) != sections):
        raise ValueError("Invalid Rosetta section inventory")
    matrix = matrices[pair.index(stream)]
    if len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError("Incomplete Rosetta overlap matrix")
    for i, row in enumerate(matrix):
        if (row[i] != 1 or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in row)
                or any(v != matrix[j][i] for j, v in enumerate(row))):
            raise ValueError("Expected a symmetric matrix of Jaccard overlaps")
    files = summary.get("corpus", {}).get("section_files", {})
    language = STREAMS[stream]
    nodes = [dict(id=f"rosetta:section:{s}", type="section", label=f"Section {s}", section=s,
                  stream=language, ugarit_id=files.get(str(s), files.get(s))) for s in sections]
    edges = [dict(source=nodes[i]["id"], target=nodes[j]["id"], relation="shares_forms", directed=False,
                  weight=matrix[i][j], evidence=f"{language} · Jaccard overlap {matrix[i][j]:.5f}")
             for i, j in combinations(range(n), 2) if matrix[i][j] > 0]
    note = (f"{n} editorial sections shared with {STREAMS[pair[1-pair.index(stream)]]}. Each undirected link "
            "shows the fraction of distinct word forms in common within this version, measured by Jaccard overlap. "
            "Zero overlaps and self-links are omitted. The links do not establish translations.")
    return _graph(f"P28 · {language}", note, nodes, edges, directed=False, stream=stream,
                  evidence=f"overlap_graphs.primary.{pair}", xml_sha256=summary.get("inputs", {}).get("xml_sha256"))


def _neighbours(summary, table):
    witnesses = {w["id"]: w for w in table["witnesses"]}
    rows = table["queries"]["combined"]["all"]
    ids = {row["id"]: "pgkeys:artefact:" + row["id"] for row in rows}
    if len(witnesses) != len(table["witnesses"]) or len(ids) != len(rows) or not ids.keys() <= witnesses.keys():
        raise ValueError("Expected unique, documented P29 witnesses")
    nodes, edges = [], []
    for row in rows:
        source = row["id"]
        item = witnesses[source]
        neighbours = row["neighbours"]
        if (not neighbours or len(set(neighbours)) != len(neighbours) or source in neighbours
                or row["n_candidates"] != len(ids)-1 or not set(neighbours) <= ids.keys()):
            raise ValueError("Invalid P29 neighbour set")
        nodes.append(dict(id=ids[source], label=item["label"], type="artefact", date=item["date"],
                          genre=item["features"]["genre"], place=item["features"]["place"],
                          evidence=" | ".join(s["url"] for s in item["sources"])))
        for target in neighbours:
            edges.append(dict(source=ids[source], target=ids[target], relation="nearest_by_context",
                              evidence="P29 · combined place, date and genre", directed=True,
                              tied_leaders=len(neighbours), candidates=row["n_candidates"]))
    note = (f"{len(nodes)} of {len(witnesses)} witnesses have all three fields. Arrows point to the closest "
            "other records by place, date and genre. All ties and same-series neighbours remain. "
            "Similar catalogue context cannot establish historical contact.")
    return _graph("P29 · Contextual neighbours", note, nodes, edges, directed=True,
                  evidence="P29.queries.combined.all", catalogue_sha256=summary.get("reference", {}).get("catalogue_sha256"))


def from_summary(summary: dict) -> list[dict]:
    """Load saved diagnostics only. A common section ID represents an editorial alignment."""
    if summary.get("reserved_test_evaluated") is not False or summary.get("status") != "COMPLETED_DEVELOPMENT":
        raise ValueError("Use a completed Rosetta development study with reserved tests excluded")
    primary = summary.get("overlap_graphs", {}).get("primary", {})
    graphs = []
    for stream, pair in (("H", "HD"), ("D", "DG"), ("G", "DG")):
        panel = primary.get(pair, {})
        if panel.get("status") == "COMPLETE":
            graphs.append(_sections(summary, stream, pair, panel))
    table = summary.get("P29", {})
    if table.get("status") == "COMPLETE" and table["queries"]["combined"]["all"]:
        graphs.append(_neighbours(summary, table))
    return graphs
