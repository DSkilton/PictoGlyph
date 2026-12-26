# PictoGlyph P27–P30 · Rosetta Stone

Can a model recover correspondences across versions of the same decree? The three streams are hieroglyphic Egyptian (H), Demotic Egyptian (D) and Ancient Greek (G). The two Egyptian versions represent different registers. The study separates the evidence available in an edited parallel corpus from what a model can infer when a target version is anonymous.

## Run from the repository root

Use Python 3.11 with NumPy. This is a small CPU study. The launcher checks the translation-key export and writes a new private directory each time. It never opens the large SQLite snapshot, uses a reserved release or updates graph edges. It expects a verified copy of the reference subgraph in graph.json with a matching catalogue fingerprint in summary.json. Zero bridges are fine. The reference subgraph supplies comparison metadata for P29 only.

```bash
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export OUT_KEYS="$PICTOGLYPH_RESEARCH_ROOT/post-submission/translation-keys-20261226-112106"
export ROSETTA_OUT="$PICTOGLYPH_RESEARCH_ROOT/post-submission/rosetta-$(date +%Y%m%d-%H%M%S)"
LAB=pictoglyphml/experiments/pg_rosetta_research
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" &&
cat "$ROSETTA_OUT/summary.csv"
```

The standalone command uses the bundled reference catalogue when no export is available.

```bash
python -B -m pictoglyphml.experiments.pg_rosetta_research --output ./rosetta-run
```

Leave the sources outside version control. Once the two files are cached, an offline replay also enables the optional integration test.

```bash
export PG_ROSETTA_DATA="$ROSETTA_OUT"
export ROSETTA_OUT="$PG_ROSETTA_DATA-replay"
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" --archive "$PG_ROSETTA_DATA/ugarit.zip" --tei "$PG_ROSETTA_DATA/berlin.xml" &&
diff -u "$PG_ROSETTA_DATA/summary.csv" "$ROSETTA_OUT/summary.csv"
```

The runner rejects existing output paths. After an interrupted download choose a new output path. It rejects changed XML even if a provider updates a file in place. The HTML uses vector glyphs when fontTools and Noto Sans Egyptian Hieroglyphs are installed at the standard Ubuntu path. Otherwise it uses the browser's Unicode fonts.

## How to read the evidence

| Phase | Supplied information | Question | Control |
| --- | --- | --- | --- |
| P27 | Encoded signs, separately paired sections | Which strings recur, and which word occurrences correspond? | Hidden cartouche labels, position alone and shuffled training pairs |
| P28 | Training section pairs | Can a model retrieve the correct passage from held-out choices? | Length, chance and shuffled training pairs |
| P29 | Context of multilingual witnesses | Which witnesses share known scripts or languages? | All eligible alternatives and removal of decree-series neighbours |
| P30 | Anonymous tokens in the same 19 sections | Can profiles identify the Egyptian pair or locate a counterpart? | Balanced counts, alternative segmentation, length and permutations |

### P27 and P28

The sign search reads only the hieroglyphic zone of the Berlin TEI. It keeps encoded damaged and uncertain signs, splitting at gaps, unencoded references and line breaks. It ignores spatial layout. For each set of at least three distinct lines keep one longest repeated string of length four or more. Rank by (length − 1) × (line count − 1). Check cartouche containment afterwards. The illustrated fragment is selected after inspection. Co-occurrence candidates use Jaccard overlap between lines and broad section windows. Sections can span lines. These are clues for review and cannot identify a sign's meaning.

For the separate lexical study we use the Ugarit transcriptions and Greek text. English blocks, punctuation-only tokens, line labels and the contents of square or curly brackets are omitted. Token identities are local to each stream. Only the expert links between retained tokens score predictions. Unlinked tokens remain in their passages. Multiple target occurrences are allowed, with fractional top-choice credit for ties. The Ptolemy example is a post-hoc spelling-specific diagnostic, separate from the repeated glyph fragment.

Every direction uses three contiguous folds over mutually available sections. Each section is scored once per arm. The selected arms sample half the remaining sections, rounded down, at seeds 17, 42 and 73. Full uses all remaining sections. Every arm must have the same evaluation fingerprint. The observations are correlated within one decree. Seeds measure sensitivity to training selection.

Five rounds of soft alignment learn positive log lift over target frequency with smoothing and a relative-position prior. P27 adds log lift to a positional score within the supplied partner passage. P28 combines bidirectional maxima of this evidence with a log length-ratio penalty. The lexical column omits the extra scoring prior but retains position during fitting. A shuffled control deranges training partners. Different directions have different candidate pools.

An additional descriptive P28 check uses all editorial section pairings. It compares within-version Jaccard graphs of distinct token forms by Pearson correlation on their upper triangles. Compare against 1,999 whole-section permutations, both unrestricted and within four length bands in the second stream. This exploratory analysis has access to passage alignments. It cannot independently recover or verify those alignments. Formulaic repetition, editorial divisions, length and missing text can all influence the result.

### P29 and P30

P29 scores the overlap of language and script sets after retrieval. Ranking uses a catalogue country, interval-aware date and document type. Missing fields change eligibility. Removing same-series candidates also changes the random baseline. With only eight curated witnesses this is descriptive. It cannot demonstrate origin or contact.

P30 first compares sorted token frequencies using the Bhattacharyya coefficient. It then equalises pooled token counts by sampling without replacement 200 times. These samples overlap. The main and bracket-inclusive readings are compared with one joining dot-separated forms. For the separate retrieval challenge the other two versions retain their correspondence. The target version is shuffled with its spelling hidden behind independent IDs. Each passage is represented by its sorted cosine overlaps with other passages of the same version. Distances from both visible versions are averaged. Compare against centred log length, uniform guessing and 1,999 random assignments. A hidden version is available as anonymous tokens. No picture recognition or translation generation occurs.

## Outputs

Open index.html for the portable report. The twelve rows in summary.csv compare selected and full P27 and P28. P27-predictions.csv and P28-predictions.csv give scored queries, including target indices or predicted sections. Indices start at zero. P29-context.csv covers contextual controls. summary.json records provenance, folds, sensitivities, graphs, signs and P30 scores. A blank word prediction indicates a tie. Archive bytes can change with ZIP packaging, so the importer pins the ordered XML inventory and content as well as recording the downloaded ZIP hash.

## Sources

- [Digital Rosetta Stone Project, Ugarit synoptic version II](https://github.com/digitalRosettaStoneProject/Ugarit-XML-Files/tree/fa4c3961c27656b6177f594bd66024313beb6b27). Josephine Hensel, with updates by Franziska Naether and Tariq Yousef. The source download contains English by Quirke and Andrews, excluded from all analyses. [Project data plan](https://github.com/digitalRosettaStoneProject/Reports-and-Data-Management-Plan/blob/main/Data%20Management%20Plan).
- [Berlin Rosetta Stone edition](https://rosettastone.hieroglyphic-texts.net/) and [TEI file](https://osf.io/download/uepv6/), Humboldt-Universität zu Berlin. Edited by Daniel A. Werning, Eliese-Sophia Lincke and Thanasis Georgakopoulos. Hieroglyph encoding by Lincke, Dora Ehrensperger, Andrea Magliocchi and Werning. Greek encoding by Tobias Paul and Georgakopoulos.
- [PictoGlyph translation-key catalogue](../pg_translation_keys/catalogue.json) with object references. The catalogue remains reference-only. Keep local copies and source acknowledgements. Filtered and linearised examples and adapted figures are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
