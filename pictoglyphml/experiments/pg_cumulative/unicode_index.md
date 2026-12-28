# Additional Unicode script inventory

The optional `--unicode` flag extends the existing catalogue with a local reference inventory. It uses the active Python interpreter and the installed FontTools package. No extra network request is made by the indexer. To check the dependency in the active environment, run `python -B -m pip show fonttools`. If missing, the version tested here can be installed with `python -B -m pip install fonttools==4.61.1`.

Each character must meet both of these conditions.

1. Python's [Unicode database](https://docs.python.org/3/library/unicodedata.html) assigns the character a letter, mark, number, punctuation or symbol category.
2. The [FontTools script lookup](https://fonttools.readthedocs.io/en/latest/unicodedata/) gives it a specific primary [Unicode Script](https://www.unicode.org/reports/tr24/) value. Unknown, Common and Inherited do not qualify. The importer does not infer secondary assignments from Script Extensions.

Each qualifying code point has a sign node and an `in_script` edge. The same script and code point reuse catalogue IDs where the definitions align. Some characters may already appear in the original sources under different inclusion criteria. An earlier observation keeps its own label and provenance. No equivalence between distinct code points, historical forms or readings is inferred. Han is distinct from the project's historical Chinese records. Old Italic is distinct from the Etruscan catalogue. The index creates no language assertions.

Marks have a dotted circle for display. Missing names fall back to the code point. A missing display font may leave the glyph unreadable even when the ID is present.

The manifest records the interpreter's Unicode version, FontTools version, script-table version when available, counts by script and general category, number of shared identities and a digest of the assignments. Versions may differ across machines. Compare digests before combining counts. This reference layer does not cover every historically attested sign or language, and its entries do not confer training rights.
