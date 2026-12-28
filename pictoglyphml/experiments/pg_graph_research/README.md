# PictoGlyph · Graph discovery · P107–P114

Start with an existing P99 cumulative atlas. These experiments ask which sign relationships recur on other objects, which are specific to the source, and which help predict the next sign. The program chooses candidates. The research design determines the families it searches and how it challenges them. These are exploratory development studies using material already examined in earlier phases.

## Run all eight studies on gpuq

Use the existing checkout with the P99 inputs mounted. Keep this branch checked out until all eight jobs finish. In WSL, set KNOWLEDGE to the directory containing the original registry.sqlite3, manifest.json and checksums.json.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export BASE="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
export KNOWLEDGE="$BASE/knowledge-20261228-144038"
export OUT114="$BASE/p107-p114-$(date +%Y%m%d-%H%M%S)"
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_graph_research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "$OUT114"
mountpoint -q /srv/research &&
test -f "$KNOWLEDGE/registry.sqlite3" &&
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT114" --graph "$KNOWLEDGE"
```

The tests use a disposable queue and keep CUDA free. Two device tests skip with CUDA hidden. The launch command submits eight jobs to the existing shared worker. Each runs selected-17, selected-42, selected-73 and full. The three smaller sign panels each use about 25% of training parents. The Rosetta experiment preserves P27's half of available training sections per fold. Full uses every eligible training parent or training section. The same development questions are used for comparison. Test sets are excluded.

The worker checks its assigned device and the shared GPU lock. Search, scoring and model fits use PyTorch. Parsing, some shuffles, audits and reporting run on the CPU. Low GPU utilisation can occur, especially for a period panel with insufficient data.

## Read the results

Keep the original OUT114 value, including its timestamp. If you close the shell, restore the variables above with that exact directory. Do not create a new timestamp to check an existing study.

```bash
python -B "$GPUQ" status
python -B -m pictoglyphml.experiments.pg_graph_research status --output "$OUT114"
cat "$OUT114/highlights.csv"
wslpath -w "$OUT114/index.html"
```

Check for 32 verified arms and all eight jobs succeeded. The report updates after every saved arm. It can show fewer comparisons than completed arms. A blocked comparison means data or controls are insufficient. Use summary.csv for every comparison, including reasons, and arms.csv for individual measurements. Each study folder also contains machine-readable evidence. The report provides links to these files. Use the printed Windows path in File Explorer if shell integration is unavailable.

For an interrupted submission, keep the same checkout, environment, graph and run directory. Resume verifies existing evidence, skips finished arms and leaves queued or running jobs alone.

```bash
bash "$LAB/launch.sh" "$OUT114" --resume
```

## Browse a new 3D atlas

Run this once after completion. Choose a fresh sibling directory. The exporter verifies the source graph, study, original projection and every saved result. It adds the study, scores, replay artefacts and review proposals to a private copy. The original P99 database remains unchanged.

```bash
export ATLAS114="$OUT114-atlas"
python -B -m pictoglyphml.experiments.pg_graph_research atlas --output "$OUT114" --destination "$ATLAS114" &&
wslpath -w "$ATLAS114/index.html"
```

Choose **Record type** and **proposal**, then **Records**. Search by catalogue code or inspect an object. The evidence filter includes proposed structural comparisons, challenged patterns and editorial disagreements. Select a proposal to see its signs and witnesses. Full-arm candidates have links to their source fits. P113 revisits P107, so each pair appears once with the challenge outcome. P108 and P111 each show one review example per script pair or direction. The smaller fits provide sensitivity checks, not independent confirmations. No proposal becomes a direct equivalence, translation or training label.

## Coverage and safeguards

No new downloads are required for a complete P99 installation. The six P57–P58 inputs come from discovery-cache-v1. Rosetta uses the verified Ugarit XML from catalogues-v1/ugarit.zip or the existing dated Rosetta cache. Keep source attributions and derived outputs on the private research drive. This package supplies no datasets or private results.

* The preflight counts weak components, isolated nodes, relation types, sign coverage and bridge counts in connectivity.json. Shared reference nodes can connect unrelated scripts.
* An ordered projection reconciles each original object, sign identity, source count, split and permitted metadata with P99. The original source partitions and gap rules apply. Each occurrence in occurrences.sqlite3 identifies a parent, intact run, position and sign. The next_sign view only joins consecutive positions in one run. These are positions within parsed sequences, not image coordinates. P99 inventory totals span both partitions and are never used to fit a model.
* P99 is reference-only. Scores, graph hypotheses, arbitrary metadata, editorial neighbours, Unicode-only inventories and private source labels are excluded from model inputs. P111 separately verifies the Rosetta word inventory and rebuilds training-only paths from paired sections with editorial links hidden. Demotic contributes word forms. Maya has reference identifiers without an ordered development panel.
* [P107, P109, P110 and P113](discovery.md) search for co-occurrence, order, site and period effects. Candidate discovery uses training records. The study tests fixed candidates against 499 shuffles and checks whether claims depend on formulae or a single site. A missing period is unknown. Site effects can still reflect date or genre.
* [P108 and P111](profiles.md) test structural roles across six corpora and recover editorial Rosetta word links separately. The two Egyptian versions represent different scripts for Egyptian. The Greek version is in another language.
* [P112 and P114](models.md) compare graph learners with successor counts, then test reuse of earlier training relationships. Saved memory contains counts and provenance. Models refit from those counts. This does not update a production model or turn validation discoveries into facts.
* Full and selected gains are descriptive. Do not interpret these as estimates on untouched test data or proof of meaning, sound, contact, shared ancestry or origin.

For a separate offline CPU verification use a fresh output and the same local inputs.

```bash
python -B -m pictoglyphml.experiments.pg_graph_research public-check \
  --graph "$KNOWLEDGE" --output "$BASE/p107-p114-cpu-$(date +%Y%m%d-%H%M%S)"
```
