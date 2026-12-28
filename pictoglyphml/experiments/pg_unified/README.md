# PictoGlyph P115 · Joint prediction and image routing

Open the generated HTML locally in a browser with JavaScript enabled. No server, upload, external font service or API key is required. Keep the HTML and models private. The pages contain learned weights, counts, validation examples and source credits for local noncommercial development.

## What you can do

* **Sequence** accepts one or two known tokens to the left, and up to two to the right. It ranks the next token or fills a single gap. Try Linear A with AB81, change the surrounding signs or select the recorded metadata. Expand a candidate to see counts and the two scores. Counts explain support, not causation.
* **Image** is an optional second tab. Choose Omniglot handwriting or the separate Noto experiment. Try one of eight held-out examples or open a tightly cropped dark character on white. Keep to one sign, PNG or JPEG, up to 8 MiB and 4,096 pixels per side. Compare the candidates with the training examples and reveal the answer. Low contrast or nearly empty images can be rejected. Each model assumes a closed set of four scripts. An unknown script can still receive a high score.
* On a rendered sign, **Use as neighbour** sends its proposed ID into Sequence to suggest a continuation. This treats the sign as a hypothesis. Handwritten IDs remain local to Omniglot until an independent mapping has been verified. The software does not translate scripts or assign a date or location to a photograph.

## Run on WSL

Use the existing project checkout. These instructions assume the pinned P107 graph inputs and the earlier I.Sicily and Ugarit caches are still available. Wait for other jobs using this checkout before switching branches. The existing results remain unchanged.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
git fetch origin &&
git switch --no-overwrite-ignore research/unified-pictoglyph-p115 &&
git pull --ff-only

export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export BASE="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_unified
export MODULE=pictoglyphml.experiments.pg_unified
export OUT114="$BASE/p107-p114-20261228-163257"
export OUT115="$BASE/p115-$(date +%Y%m%d-%H%M%S)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$OUT115"

mountpoint -q /srv/research &&
test -f "$OUT114/plan.sha256" &&
python -B "$GPUQ" status &&
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT115" --previous "$OUT114"
```

For the larger **11-stream** run, append `--extended` to the launch line before submitting. This explicitly requires the approved LiRE pilot in `$PICTOGLYPH_RESEARCH_ROOT/releases/lire-pilot-v1-approved`, including its signed-off review and approval. It checks authority IDs for shared LiRE and I.Sicily records and drops affected Greek groups. Some cross-source near duplicates may remain. Compare methods on identical panels within a run. LiRE provides Latin text, separate from handwriting.

One GPU queue job trains the joint model and the specialist loop on the full eligible training partitions. It needs the existing worker and 4 GiB free on GPU 0. Keep the branch in place until completion. Check progress without re-submitting.

```bash
python -B -m "$MODULE" status --output "$OUT115"
python -B -m "$MODULE" predict --output "$OUT115" --corpus linear-a --left AB81 --mode soft
cat "$OUT115/result/summary.csv"
wslpath -w "$OUT115/result/explorer.html"
wslpath -w "$OUT115/result/index.html"
```

The two Windows paths open the sequence model and the results report. If Windows interop is unavailable, paste a printed path into File Explorer. In a new terminal restore the original OUT115 string. To retry a failed job with unchanged inputs, use `bash "$LAB/launch.sh" "$OUT115" --resume`. A completed fit is checked and reused. A new fit needs a fresh directory.

For a CPU replay of the ten public streams, select a fresh OUT115 and run the following command. It reads the pinned local caches without requiring the P107 snapshot or gpuq.

```bash
python -B -m "$MODULE" public-check --research-root "$PICTOGLYPH_RESEARCH_ROOT" --output "$OUT115"
```

## Add the image experiments

The optional browser builder runs the small image studies locally on CPU. It checks the P115 receipt, uses the verified vocabulary for the font control and creates a separate folder. It leaves the queue and the original run alone. The sequence model needs the existing PictoGlyph environment. The image tests also use Pillow and fonttools. Node is optional for the JavaScript parity test.

The [Omniglot authors](https://github.com/brendenlake/omniglot) distribute the background archive under the MIT licence. Use an existing copy or fetch the pinned 9 MiB file below. The loader verifies its size and SHA-256 before reading any PNG. The evaluation archive is never needed.

```bash
export PG_OMNIGLOT_BACKGROUND="$BASE/images_background.zip"
export VIEW115="${OUT115}-browser"
(
  set -euo pipefail
  umask 077
  mountpoint -q /srv/research
  if [[ ! -e "$PG_OMNIGLOT_BACKGROUND" ]]; then
    tmp=$(mktemp "$BASE/omniglot.XXXXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    url=$(python -B -c 'from pictoglyphml.experiments.pg_unified.handwriting import URL; print(URL)')
    curl -fL --retry 3 -o "$tmp" "$url"
    echo "ad41ab679c8b5d90b271ef46be6987cc81211774a695c29dcc5367b2b26ee640  $tmp" | sha256sum -c -
    mv -nT -- "$tmp" "$PG_OMNIGLOT_BACKGROUND"
  fi
  args=(--handwriting "$PG_OMNIGLOT_BACKGROUND")
  fonts=/usr/share/fonts/truetype/noto
  if [[ -f "$fonts/NotoSans-Regular.ttf" && -f "$fonts/NotoSansEgyptianHieroglyphs-Regular.ttf" &&
        -f "$fonts/NotoSansCuneiform-Regular.ttf" && -f "$fonts/NotoSansCoptic-Regular.ttf" ]]; then
    args+=(--fonts "$fonts")
  else
    echo "Building with handwriting only. The four Noto fonts are optional."
  fi
  python -B -m "$MODULE.browser" --output "$OUT115" --destination "$VIEW115" "${args[@]}"
  wslpath -w "$VIEW115/index.html"
)
```

The browser is portable. Choose **Image** at the top, or open the page with `#image` appended to its browser URL. See `vision.json` for the data and full per-script metrics. Handwriting and rendered data are separate experiments. Differences between the two scores are confounded by class inventories, visual sources and data volume.

## Reading the evidence

### Sequence studies

Ten development streams include Linear A, Linear B, Indus, Coptic, SAAo cuneiform, Egyptian tomb texts, Greek letters from I.Sicily, and three Rosetta editions. The Rosetta inputs are editorial words. They share held-out sections across all three editions. Other sources retain the previous development split and intact sequence boundaries. No held-out answers, suggested links, translations or previous performance figures are imported as training observations. The P107 order projection is checked against the six source editions. The other sources come from verified archives. Catalogue-only entries such as Maya need ordered examples. Isolated image crops carry no sequence order.

One neural scorer with 400 parameters ranks all streams. It uses a smoothed local count score with a learned correction from 23 features. These include neighbour counts, repeated tokens, two-token contexts, the pattern across a gap and available site, period, object type or motif evidence. Equal total loss weight per stream limits domination by the largest corpora. Separate training inventories prevent accidental matching of identical codes. Greek and Egyptian hieroglyphs each share specialist weights across two inventories. Every specialist uses the same algorithm.

The training loop holds out one of five source-group folds for gate calibration. It constructs count features for the other four folds using only the remaining reference groups. After calibration it refits the networks with the extra training fold and rebuilds the inventory from all eligible training records. Up to twelve candidates are sampled per supported training example. Validation uses the full observed inventory. Unseen targets count as misses, tied candidates get fractional credit and validation never chooses the gate. The report shows top-one accuracy by stream, an equal-stream average and a query-weighted average. The 95% paired Bayesian bootstrap intervals use 2,000 draws with one exponential weight per validation record, shared across Rosetta versions of a section. They condition on the trained models and represented sources. Multiple comparisons and variation across training runs remain unmeasured.

The hard gate picks the scorer with better calibration top-one accuracy for each stream and task. Ties favour shared. The soft gate tries specialist weights from 0 to 1 in steps of 0.1 using log loss with a small penalty away from 0.5. Both fall back to shared with fewer than 20 supported examples or three records. The Linear A transfer check excludes Linear A from fitting neural weights while retaining its local training counts. Masking metadata at inference is a sensitivity check. These diagnostics cannot establish meaning or shared origins.

`result/model.pt` stores the shared network, specialists, memory tables and gate decisions. Only load a trusted model. Use `--corpus auto` for unique exact token inventories. Ambiguity causes abstention. Supply `--right` for a gap. Other options include `--site`, `--period`, `--object-type`, `--motif` and `--mode shared|specialist|hard|soft`.

### Image studies

The Omniglot pilot uses 135 character classes across Latin, Greek, Cyrillic and Hiragana. Each class contributes 12 images to training, four to calibration and four to development validation in suffix order. The loader rejects identical pixels across splits. Writer independence is unverified. Character IDs belong to their individual alphabets. They do not establish Unicode, pronunciation or language.

The optional font control uses 40 training, six calibration and eight validation renderings per supported training type in four Noto fonts. Template identities and fonts recur across splits. Only variation under simulated damage is measured. A font without full coverage cannot stand in for the whole inventory.

Each study trains one universal image classifier, a script classifier and four sign classifiers using the same two-convolution architecture. The total parameter counts and compute budgets differ. Calibration chooses a temperature per network. Hard routing selects one script. Soft routing ranks across the top two using the script probability times the within-script probability. Adaptive routing uses one or two based on calibration accuracy minus 0.01 per additional specialist. Combined blends the universal distribution with the renormalised two-script distribution, selecting a weight by calibration log loss. These scores share input evidence and are dependent. The development set also compares supplying the correct script. Its result measures a different task.

The weak-evidence warning is a display heuristic. It is not a validated unknown-script detector. Before using photographs, verify labels, map character IDs and evaluate unseen writers, manuscripts, institutions, scripts and damage types. A line or region can supply context for script selection, with separate regions on multilingual objects.

### Attribution

Omniglot data by Brenden M. Lake, Ruslan Salakhutdinov and Joshua B. Tenenbaum (2015), *Human-level concept learning through probabilistic program induction*, Science 350(6266), 1332–1338. The loader and generated browser include the original MIT notice. Noto glyphs are rendered locally using installed fonts. Source credits and checksums are recorded in the private outputs.
