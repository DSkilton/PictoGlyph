# What does this sign contribute here?

The same sign can have several uses. The unit in this pilot is **one reviewed occurrence on one artefact**. Each field has a separate set of eligible examples, candidate list and score. The pilot retrieves values seen on training artefacts. It has no free translation step.

## Read the output

Start with `overview.csv`. Compare the image, metadata and image-plus-metadata top-one scores **within each row**. Also check the number of reviewed validation occurrences and distinct artefacts, the frequency baseline and the fraction of cases where the system suggested an answer. An empty score means no evaluation. All rates are fractions between zero and one.

For sense selection, inspect `image_metadata_ambiguous_top1`. This restricts the comparison to signs with more than one reviewed sense in training. A high overall score could otherwise come from always giving a common sign its usual interpretation. The reviewed sign ID defines this diagnostic subset only.

| Target | Question | Source of answers |
| --- | --- | --- |
| `sense_id` | Which established sense applies to this use? | Reviewed vocabulary key for that occurrence |
| `semantic_category` | Which broader concept does this use convey? | Reviewed category |
| `sign_function` | Does the sign represent a sound, a word, a classifier or another role? | Reviewed function |
| `reading` | Which reading applies here? | Reviewed transcription |
| `script`, `language` | Which script and language are attested? | Separate reviewed fields |
| `period` | Which historical period applies to the artefact? | Reviewed period category |
| `material`, `location`, `route` | Which recorded context value is missing? | Reviewed cohort context, one task per field |

Use a stable vocabulary across artefacts. An editorial word gloss belongs to its word. Do not assign it to every sign in that word. For a purely phonetic use, the sign may have a reading and function but no separate lexical sense. Leave the sense empty or mark it `NOT_APPLICABLE`. Whole words and phrases need reviewed span boundaries and their own evaluation. For unknown scripts, a distributional resemblance can motivate a hypothesis without establishing a translation.

## Run locally in WSL

Use the repository root on `feature/issue31-interpretation-pilot` with the existing [CPU requirements](requirements.txt). The workflow writes private files on I:. Use a fresh run directory for each review or experiment. Start with the [reviewed release and decision worksheets](ARCHAEOLOGICAL_COHORT.md#prepare-the-worksheets). Use the actual reviewed paths. If you already built a cohort with the original tool, use its directory as `COHORT` and skip the build command.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
mountpoint -q /mnt/i || exit 1
LAB=pictoglyphml.experiments.pg_baselines
WORK=$(mktemp -d -p /mnt/i 'PictoGlyph-interpretation-XXXXXXXX')
printf '%s\n' "$WORK"
COHORT="$WORK/cohort"
python -B -m "$LAB.archaeological_cohort" build --for-interpretation \
  --observations "$OBS" --decisions "${RUN}-decisions.csv" \
  --holdout-audit "${RUN}-holdout.csv" --image-root "$SOURCE_IMAGES" --output "$COHORT"
```

Here `OBS`, `SOURCE_IMAGES` and `RUN` come from the worksheet instructions. The optional build mode allows a single reviewed sign class, missing fields and empty validation context. It keeps the original approval, revision, image and partition checks. The original #31 comparison still requires its own coverage and symbol support.

Record the reviewed cohort checksum separately. Keep that value fixed for the run. The worksheet contains only development IDs, crop checksums, observation revisions and field names. It contains no answers or approvals.

```bash
COHORT_SHA=$(sha256sum "$COHORT/validation.json" | cut -d ' ' -f 1)
REVIEWS="$WORK/interpretations.csv"
python -B -m "$LAB.meaning" template --cohort "$COHORT" --cohort-sha256 "$COHORT_SHA" --output "$REVIEWS"
```

Complete only known fields. For a scorable interpretation supply one value, `VERIFIED`, reviewer and a citation or record reference. Leave other rows blank or omit them. The worksheet accepts `UNCERTAIN`, `AMBIGUOUS`, `MODEL_SUGGESTED`, `SOURCE_RECORDED`, `NOT_RECORDED` and `NOT_APPLICABLE` as unscored statuses. Preserve the original evidence for disagreements. Avoid deriving the answer from a catalogue sign name or copying the same dictionary meaning to all occurrences. Record the reviewed worksheet checksum before predicting. A file hash detects changes after that point and cannot establish that a reading is correct.

```bash
REVIEWS_SHA=$(sha256sum "$REVIEWS" | cut -d ' ' -f 1)
python -B -m "$LAB.meaning" run --cohort "$COHORT" --cohort-sha256 "$COHORT_SHA" \
  --reviews "$REVIEWS" --reviews-sha256 "$REVIEWS_SHA" --output "$WORK/results"
```

The report identifies fields with fewer than two distinct training answers or fewer than two training artefacts as `BLOCKED_DATA`. Where training is possible, the system ranks the answers for each validation occurrence, including ones with no known value. Fields without reviewed validation answers are `UNSCORED`. The three context tasks can run with a blank interpretation worksheet. These tasks measure agreement with the reviewed catalogue entries, which can contain errors.

## How the comparison works

- **Frequency** gives one vote to each training artefact, shared between its distinct answers.
- **Image** uses cosine similarity between the existing D1 normalised 16 × 16 greyscale crop vectors.
- **Metadata** compares exact location, material and route values and checks whether date intervals overlap. Each visible query field contributes equally. A missing reference field earns no match. A query without any available fields gets no metadata vote.
- **Image and metadata** averages the two similarities. If the query has no visible metadata, it uses the image alone.
- **Image, metadata and companion signs** adds a third similarity when available. It compares the normalised means of other approved crop vectors in the same observation. It excludes the query itself. This is an unordered view, with no inferred reading order. It cannot distinguish changes of word order.

For period prediction, dates are hidden. For either location or route prediction, both location and route are hidden. Material is hidden when predicting material. The seven interpretation fields, symbol labels, catalogue names, IDs and review text are never similarity features. Only information available at prediction time belongs in the context CSV. Audit whether remaining fields encode the answer indirectly.

For each similarity method the closest example from each training artefact determines its vote weight. Tied examples split the vote across distinct answers. Retain up to five closest positive-scoring artefacts plus boundary ties. Similarities are rounded to seven decimal places for ties. A unique leader with support from at least two voting artefacts gives a suggestion. Otherwise the system abstains. This is an exploratory rule. The vote shares are relative support, with no probability calibration.

## Audit a result

- `predictions.jsonl` lists validation cases, ranked alternatives through the third-place tie, decisions, and up to three example IDs per candidate. Follow each ID into `training_evidence.jsonl` and the pinned cohort provenance. The frequency control uses the full reference inventory for that task. The other methods use the closest voting artefacts.
- `metrics.json` records training support, validation coverage, source and output hashes, versions and per-method results. Top-one and top-three use fractional credit for ties and count unseen answers as misses. Rows with no reviewed answer receive no score. Group macro top-one weights each validation artefact equally. Coverage and accuracy on suggested answers are shown separately from ranking scores.
- `vectors.npz` contains the development images encoded by D1. Keep all outputs local. The runner trains on reference artefacts and evaluates only validation artefacts. It does not write predictions back into the evidence or use reserved test crops.

Run the software checks from the repository root using `python -B -m unittest discover -v -s pictoglyphml/experiments/pg_baselines/tests`. The fixtures test behaviour and supply no archaeological findings.
