# PictoGlyph · Comparing evidence at two training scales

P11–P18 are local development experiments. They use the P5–P10 catalogue and optionally the verified restoration-recognition run. They do not change the application database, production models, release approvals or reserved tests.

## Run from the repository root in WSL

Use the existing pictoglyph Conda environment, Python 3.11+, NumPy, SciPy, scikit-learn, Pillow, Matplotlib, Bash and GNU coreutils. The image study also needs the same PyTorch version, checkpoint files and device as the earlier recognition run.

```bash
conda activate pictoglyph
export ROOT=/srv/research/PictoGlyph/research
export BASE="$ROOT/post-submission"
export REC="$BASE/restoration-recognition-20261224-182701"
export OUT="$BASE/integrated-$(date +%Y%m%d-%H%M%S)"
export LAB=pictoglyphml/experiments/pg_integrated_research
export CUDA_VISIBLE_DEVICES=0
mountpoint -q /srv/research &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT" --recognition "$REC"
```

The default sources are sicily, lire and hiragana. Supplying the completed recognition folder adds the GPU study for the entire approved development image split. The launcher prints a worker ID and a unique log. Ctrl+C detaches from the log. Leave WSL running. To pause, use a second terminal with the same variables. Pause is checked between CPU arms, while waiting for the shared GPU lock and between image batches. Resume rechecks completed tasks. The current unfinished task restarts, including the reference bank if interrupted during construction.

```bash
touch "$OUT/PAUSE"
cat "$OUT/summary.csv"
wslpath -w "$OUT/index.html"
```

Once the worker reports PAUSED, continue in the original environment with the same output path and options.

```bash
rm -f "$OUT/PAUSE"
bash "$LAB/launch.sh" "$OUT" --recognition "$REC" --resume
```

For a public-only comparison use a separate output. The default archive cache is under the research root at post-submission/contextual-cache. You may relocate it with --cache. Use --offline after the first successful download. --no-routes skips only the secondary ORBIS study. No local annotations or images leave the machine.

```bash
bash "$LAB/launch.sh" "$BASE/public-$(date +%Y%m%d-%H%M%S)" --sources sicily
```

## Comparison design

Each corpus uses its original development groups. Rank whole training groups by a deterministic digest of sample seed and group identity. Use the nearest whole-group count to 25% with a minimum of one group and leave at least one out. The three draws use seeds 17, 42 and 73. They can overlap. Change with --fraction and --samples. The complete arm uses every eligible training group once. For every comparison, validation groups and eligible queries stay fixed, including unsupported cases. Shared masks and controls use seed 17 where applicable. The image masks and NCA update stream instead replay the recognition protocol. All controls are exploratory. Do not treat training draws or letters within the same inscription as independent replications.

The training pool counts on the cards refer to the source. Tasks requiring translations, editorial spans, dates or coordinates have smaller eligible samples. Inspect runs.csv and summary.json for effective counts. Small comparisons can be blocked. A missing contrast is never evidence of no relationship. For geography, time and site links, report the gain over the full fixed panel with unsupported groups contributing zero and also report the intersection with complete support in every arm. These are cosine differences, not percentages. Report no matched comparison if any arm has fewer than two supported groups.

## Source boundaries

- [I.Sicily](https://github.com/ISicily/ISicily/tree/baab6679196e9281716de86af73a26c43d681041), University of Oxford, Jonathan Prag and contributing editors. [Project archive](https://doi.org/10.5281/zenodo.2556743). Verify all 5,136 XML files before applying the existing licence, language and component filters. Use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) editorial data only. Changes include normalisation, component grouping, span extraction, translation filtering and scoring. Preserve editor and record IDs in groups.jsonl. No ancient photographs. The aligned transliteration subset is a separate low-support reading experiment.
- [ORBIS v2](https://github.com/emeeks/orbis_v2/tree/65881112a6e5246d0bf3a90ac22dad7a2728cc2d), Elijah Meeks, 2013. Fetch and verify the MIT licence, site table and route topology. Modelled direct coastal connections are a sensitivity analysis. Exact ancient place IDs, recorded modern localities and proximity within 5 km constrain five site mappings. Require intervals wholly in 100–300 CE that overlap each other. Match alternatives within a factor of 1.5 of the direct distance.
- [LiRE](https://doi.org/10.5281/zenodo.7577788) uses releases/lire-pilot-v1-approved/sequences.jsonl with the existing release, approval, review and component checks. Preserve the approved Latin sequence order. These are editorial transcriptions.
- [Jibo-labelled classical Hiragana](https://doi.org/10.5281/zenodo.18765466), Zeng, Chau and Atkins. [NIJL et al., processed by CODH](https://doi.org/10.20676/00000340), CC BY-SA 4.0. Verify releases/hiragana-v1-approved/manifest.csv and annotations/hiragana-context/context-approved.csv. Use labelled occurrences without inventing reading order. The optional photographic study verifies actual files and frozen weights through the P1–P4 and recognition checks. The full arm includes 261,164 training images and 33,064 validation images. No test pixels are read.
- CATMuS and the QA library stay outside the experiment. The former still requires manuscript review. QA success gives no training approval to a library image. No new approval is inferred.

## What each test measures

| Study | Signal and control | Limits |
| --- | --- | --- |
| P11 | Modern printed Greek and Latin capitals, 14 curated resemblance pairs against 26 candidates, pixel and edge cosines, shuffled control. Optionally add left and right neighbour statistics from LiRE and Greek training editions. | The public-only alphabet control does not depend on training scale. A shape match gives no evidence of shared origin or meaning. |
| P12 | Compare sign profiles with the nearest distinct catalogue locality against all distinct localities. Use same vs different regions without coordinates. | Recorded origin can differ from production location. No diffusion direction. |
| P13 | Compare usage with earlier intervals wholly in the preceding 150 years against older intervals. | Dates can reflect handwriting. This measures usage, not physical shape changes or ancestry. |
| P14 | Connect sites sharing training personal-name forms. Compare with unlinked sites matched approximately by distance and volume. Remove tagged personal names from scored text. P14b checks an independent transport model. | A shared spelling need not identify the same person. Neither test proves trade, migration or a cultural link. |
| P15 | Character n-grams and balanced logistic regression on five editorial span categories. Compare length and word count. | Known span boundaries, no dictionary sense inference. Rare classes make the macro score unstable. |
| P16 | Rank candidate modern English and Italian translations via training Greek similarities and paired translation similarities. Compare shuffled pairs and report unseen translations. | Normalise case-sensitive tokens, remove capitalised tokens and bracketed text, collapse identical candidates and average reciprocal rank across ties. Parallel editorial text, not ancient bilingual inscription discovery. |
| P17 | Replace signs with opaque IDs. Use labelled training translations to predict six lexical cue families. Compare shuffled anchors, length and a constant prior. | Cues were chosen after vocabulary inspection. Validation answers enter scoring only. This simulates missing readings with supervision, not unsupervised decipherment. |
| P18 | Hide one interior sign at a time. Compare training frequency, neighbour probabilities, sign co-occurrence, catalogue location, 200-year period, material and shuffled metadata. Also test noisy modern renderings with 60% expected missing cells. | Date and place are supplied context. The renderings share a font with the templates. Neither represents physical inscription restoration. |
| P18b | Remove the middle letter in every complete disjoint triple within each eligible segment. Feed the damaged reading and each fill variant through the same P17 cue scorer. | Compare with intact and unfilled input. This measures the effect of reconstruction on documented translation clues. |

P18 smooths one-sided neighbour counts towards training frequency with weight five, then smooths the joint counts towards this distribution with weight five. The graph counts a sign pair once per group and requires two occurrences for a self-pair. Metadata distributions use 50 prior observations. Known intervals must fit within one period bin. Starting with neighbour log probability, add 0.25 times the graph log ratio and 0.35 times the catalogue log ratio relative to frequency. Unknown metadata backs off to the prior. Ranked evidence includes adjustments and up to three training witnesses. A suggested reading needs score above 0.5 and support from at least two groups. Scores are uncalibrated. Fixed and broken counts use sequence-only as the reference. Equal-group differences use 1,000 bootstrap resamples of validation groups. The readings file has up to 60 examples per outcome for review.

## Frozen image comparison

Supply --recognition to use the existing full-size64-s17 classifier and NCA 8 → 16 checkpoints. Keep their training fixed. Vary only the retrieval and catalogue reference bank. Build per-class centres from clean, approved training images and compare cosine retrieval, restored classification, combined scores and relative-confidence gating on the same validation images. No validation neighbour enters the bank. The original 2,000 validation IDs lead the panel, with a separate report for the remaining 31,064. Both are development subsets. The pilot square predictions must match the saved recognition predictions. Each of five synthetic damage types is tested at nominal 40% for each NCA seed. Narrow the run with --shapes square scratch if needed.

Combine restored logits with three times the centred prototype cosine, assigning no adjustment to unseen prototypes. Use 0.35 times a clipped log prior correction for training manuscripts sharing known fields, compared with shuffled profiles. The strict gate changes a prediction only if restored classifier confidence increases and the combined result agrees with prototype retrieval. Fixed and broken compare each method to the damaged prediction. Bank support and classifier support differ. No model is retrained on the smaller bank. This experiment cannot estimate the effect of training the CNN on fewer photographs.

## Outputs

- index.html is the local comparison sheet. Open the cards for ablations and support.
- summary.csv pairs the mean sample with the full arm. runs.csv contains individual draws and validation fingerprints. ablations.csv includes baseline and combined results. Accuracy is stored as a fraction.
- summary.json contains nested metrics, per-source exclusions, status, controls, warnings about interpretation and matched sets. FINISHED refers to execution. Inspect BLOCKED_DATA before drawing conclusions.
- run.json stores code hashes and package versions. Each task has a checksummed results.json. Rerunning with --resume requires the same code, models, inputs and comparison settings. A change requires a fresh output.
- The image bank and per-case arrays remain private. Read arrays with NumPy and allow_pickle=False. Images, caches, approval files, manuscript identities and generated results should never be committed.
