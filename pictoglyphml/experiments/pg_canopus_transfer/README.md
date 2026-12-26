# PictoGlyph · From Rosetta to Canopus

Can the P27–P28 association model trained on the Rosetta Stone retrieve parallel passages in a different decree? This is a small, exploratory CPU study. It never submits to gpuq, loads CUDA, opens the production graph or evaluates a protected test release. It needs Python 3.11, NumPy and PyArrow. FontTools and Noto Sans Egyptian Hieroglyphs are optional for inline SVG rendering.

## Run from your existing checkout

Use a clean checkout on the Canopus branch. The P27–P30 run supplies summary.json, ugarit.zip and berlin.xml. Set ROSETTA_OUT to the directory containing those three files. The first run downloads about 30 MiB to canopus-source-v1 beside the output using revision, size and SHA-256 checks. No source files are added to Git.

```bash
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
base="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
export ROSETTA_OUT="$base/rosetta-20261226-115950"
export CANOPUS_OUT="$base/canopus-$(date +%Y%m%d-%H%M%S)"
LAB=pictoglyphml/experiments/pg_canopus_transfer
mountpoint -q /srv/research &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" &&
cat "$CANOPUS_OUT/summary.csv"
```

The shell launcher prints a Windows path to the offline HTML report when wslpath is available. Choose a fresh output directory on every rerun. Existing output and mismatched inputs are refused. Two integration checks needing cached data are optional. To enable both and compare the replay in the same shell, use

```bash
export PG_ROSETTA_DATA="$ROSETTA_OUT"
export PG_CANOPUS_DATA="$base/canopus-source-v1"
python -B -m unittest discover -s "$LAB/tests" -v &&
CANOPUS_OUT="$CANOPUS_OUT-replay" bash "$LAB/launch.sh" --offline &&
diff -u "$CANOPUS_OUT/summary.csv" "$CANOPUS_OUT-replay/summary.csv"
```

## Design

1. Load the same pinned training texts as the earlier Rosetta run. Refit from the editions because the earlier run evaluated held-out sections. Freeze the resulting arrays before opening the Canopus files. Save the Rosetta input IDs, shuffled pairings and model fingerprints in training.json. In each direction, the full arm uses 46 paired sections and the selected arms independently draw 23 each with seeds 17, 42 and 73. These draws overlap.
2. Reuse the original five-iteration lexical association learner with its weak within-section position prior. For passage retrieval, add the mean best association in each direction, averaged over the two sides, to the log-length penalty used in P28. Keep all unknown words. The ranker sees the candidate texts, with query and candidate orders independently shuffled. It never sees the modern glosses, topics, proposed answer links, dates or catalogue identifiers. Passages have already been segmented. Ties share credit, including at the top-three boundary.
3. Compare length, lexical evidence, literal spellings plus length, mapped spellings plus length and a separate supervised model using the editors’ Rosetta word links plus length. The spelling lookup tries exact matches first. Otherwise it case-folds, strips outer punctuation, removes Greek diacritics and nonletters, or maps ꞽ to i and strips parentheses and a final .w for Demotic. Collisions take the most frequent Rosetta spelling, with first occurrence breaking ties. These conventions reflect the two editions and can conflate distinct forms. The spelling adapter is an informed design choice. The learner does not estimate it from Canopus.
4. For each full direction, repeat training with 99 deterministic single-cycle permutations of the target sections, keeping vocabulary and the original length penalty. The shuffled row of by-arm.csv is the first draw. The summary reports the mean of all 99 full-arm controls. Results are descriptive and correlated. The post-hoc four-token overlap analysis keeps the entire candidate pool. A shorter formula can still help.
5. Score 40 proposed pairs with the Greek Kôm el-Hisn version. Repeat on 39 shared pairs using both Greek copies. C26 is excluded from both smaller pools because the I.PHI Tanis text lacks the temple ordinals. The two copies are versions of one decree. The related Rosetta and Canopus texts share conventions. This study cannot establish transfer to an unrelated genre or unedited inscriptions.
6. Separately supply the proposed passage pair and rank 29 selected name, place and title occurrences in each direction. Zero lexical support means abstention with zero credit. The position and combined arms still choose. Separately search for the longest exact part of five supplied hieroglyph sequences in the Rosetta edition without crossing a line or gap. Compare against 999 seeded reorders per sequence. These curated examples measure recurrence. They do not demonstrate automatic segmentation, person identification or translation.

## Evidence and review

All panels are **provisional**. The Demotic export lacks manuscript IDs. The TLA date range alone cannot identify a decree. The proposed links use AI-assisted comparison of the transliterations, German glosses, Greek text and Spiegelberg’s parallel edition, before model scoring. The sample favours recognisable passages. It requires specialist confirmation of each attribution and boundary. The panel uses only publisher train files as evaluation material and is excluded from model fitting. The hieroglyphs are separate linearised transcriptions of two printed editions of the same Tanis witness. No graph edge, release approval or interpretation is promoted automatically.

Use index.html for the readable report. The first-choice and top-three retrieval results are in summary.csv. DG means Demotic Egyptian to Ancient Greek, GD the reverse. For each query, predictions.csv records all tied first choices and the proposed answer’s rank interval. by-arm.csv retains all controls. word-probes.csv gives the in-passage choices. audit.csv contains row references, exceptions and contiguous run lengths. phrase-overlap.csv gives the sensitivity comparison. summary.json includes the individual shuffled scores, sign matches, provenance and data hashes. All offsets are zero-based, ends exclusive. TLA rows index train.jsonl, Greek offsets index whitespace-separated I.PHI text, and word offsets are local to each passage.

## Credits and source locations

- [Digital Rosetta Stone Project · Ugarit synoptic version II](https://github.com/digitalRosettaStoneProject/Ugarit-XML-Files/tree/fa4c3961c27656b6177f594bd66024313beb6b27), Josephine Hensel, Franziska Naether and Tariq Yousef. English translation excluded. [Berlin TEI](https://rosettastone.hieroglyphic-texts.net/), Daniel A. Werning, Eliese-Sophia Lincke and Thanasis Georgakopoulos. Hieroglyph encoding by Lincke, Dora Ehrensperger, Andrea Magliocchi and Werning.
- [Thesaurus Linguae Aegyptiae, Demotic v18 premium](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-demotic-v18-premium), Günter Vittmann, Simon D. Schweitzer, AV Altägyptisches Wörterbuch and AV Wortschatz der ägyptischen Sprache. [I.PHI](https://huggingface.co/datasets/GBaker/I.PHI), Sommerschield, Assael et al. and Packard Humanities Institute via GBaker. Greek identifiers 218981 and 218656.
- [Spiegelberg (1922)](https://archive.org/details/derdemotischetex00spie), pp. 66–76. [Budge (1904)](https://opusmagnum.org/wp-content/uploads/2018/05/The-decrees-of-Memphis-and-Canopus-3.pdf), vol. III, pp. 36–40. [Sethe, Urk. II](https://archive.org/details/urkundendesaegyp01stei), pp. 125–127. See snippets.json for normalisation, source-page coordinates and PDF fingerprints.
- Retain the original acknowledgements and source terms. Adapted examples, panel annotations, linearised transcriptions and diagrams are provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep cached files local.
