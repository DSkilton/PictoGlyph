"""Optional primary-script reference index for the local Python and FontTools data."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import unicodedata

SCRIPT_KEYS = {
    "Hira":"hiragana", "Latn":"latin", "Grek":"greek", "Copt":"coptic",
    "Phnx":"phoenician", "Lyci":"lycian", "Armi":"aramaic", "Syrc":"syriac",
    "Lina":"linear-a", "Linb":"linear-b", "Hluw":"anatolian-hieroglyphic",
    "Egyp":"egyptian-hieroglyphic", "Xpeo":"old-persian-cuneiform", "Xsux":"cuneiform",
}
EXCLUDED = {"Zyyy", "Zinh", "Zzzz"}


def _tables():
    try:
        import fontTools
        from fontTools import unicodedata as scripts
    except ImportError as error:
        raise RuntimeError("Install fonttools in the active Python environment for --unicode, or omit that flag") from error
    table = getattr(getattr(scripts, "Scripts", None), "__file__", None)
    version = None
    if table and Path(table).is_file():
        with Path(table).open("rb") as stream:
            match = re.search(rb"Scripts-([0-9.]+)\.txt", stream.read(2048))
            if match:
                version = match[1].decode("ascii")
    return scripts, dict(fonttools_version=fontTools.__version__, unicode_version=unicodedata.unidata_version,
                         script_version=version)


def _identity(code, name):
    from .catalogues import LABELS, _script

    key = SCRIPT_KEYS.get(code)
    if key:
        return _script(key), key, LABELS[key]
    return "unicode:script:" + code, "unicode-" + code, name


def _index(g, points):
    scripts, report = _tables()
    source = f"Unicode {report['unicode_version']} · FontTools {report['fonttools_version']}"
    names, counts, categories = {}, Counter(), Counter()
    reused = new_scripts = unnamed = 0
    digest = sha256()
    for value in points:
        char = chr(value)
        category = unicodedata.category(char)
        if category[0] not in "LMNPS":
            continue
        code = scripts.script(char)
        if not code or code in EXCLUDED:
            continue
        if code not in names:
            title = scripts.script_name(code)
            sid, key, label = names[code] = _identity(code, title)
            new_scripts += int(sid not in g.ids)
            g.node(sid, "script", label, source, script=label, script_code=code, unicode_script=title,
                   scope="reference", training_approved=False)
        sid, key, label = names[code]
        point = f"U+{value:04X}"
        uid = f"sign:{key}:{point}"
        reused += int(uid in g.ids)
        name = unicodedata.name(char, "")
        unnamed += int(not name)
        display = "◌"+char if category.startswith("M") else char
        g.node(uid, "sign", f"{display} · {name or point}", source, script=label, codepoint=point,
               category=category, representation="Unicode character", scope="reference", training_approved=False)
        g.edge(uid, "in_script", sid, source)
        digest.update(f"{point}\t{category}\t{code}\t{label}\t{name}\n".encode("utf-8"))
        counts[label] += 1
        categories[category] += 1
    total = sum(counts.values())
    return dict(report, characters=total, scripts=dict(sorted(counts.items())), categories=dict(sorted(categories.items())),
                reused_characters=reused, added_characters=total-reused, new_scripts=new_scripts, unnamed=unnamed,
                assignments_sha256=digest.hexdigest(), source=source, training_approved=False, reserved_test_evaluated=False,
                scope="Assigned L/M/N/P/S characters with a specific primary Script. No inferred languages or readings.")


def ingest(g):
    """Extend a graph once. The caller writes the report to the snapshot manifest."""
    return _index(g, range(0x110000))
