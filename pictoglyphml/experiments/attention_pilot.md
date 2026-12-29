# Does sharing attention heads help fill a gap?

This optional CPU pilot trains one small bidirectional attention block from scratch. It compares **how many ways the model can look at its neighbours** and **how much information those heads share**. Each input has at most nine positions, including the masked centre.

| Method | Query heads | Key/value heads | Features per head | Total query width |
| --- | ---: | ---: | ---: | ---: |
| `mha4` | 4 | 4 | 16 | 64 |
| `mha8` | 8 | 8 | 8 | 64 |
| `mha16` | 16 | 16 | 4 | 64 |
| `gqa8_2` | 8 | 2 | 8 | 64 |
| `mqa8_1` | 8 | 1 | 8 | 64 |

The first three rows hold the parameter count fixed. As the number of heads increases, each sees a narrower projection. The last two rows share each key/value pair across four or eight queries. This reduces the number of learned parameters. Compare those rows with `mha8` and check the parameter counts in the report.

The design borrows [multi-head attention](https://arxiv.org/abs/1706.03762), [grouped-query attention](https://arxiv.org/abs/2305.13245) and [multi-query attention](https://arxiv.org/abs/1911.02150). The head counts were chosen to divide a small width evenly. No Qwen, Llama or DeepSeek model, weights, tokenizer or exact configuration is used. There is no autoregressive decoding, KV cache, multi-head latent attention or mixture of experts. Repeating the shared keys and values makes the computation easy to inspect. This implementation cannot measure the cache savings of an optimised decoder.

[View the results and reproduce the public development run](#public-development-results)

## Try it locally

Run from the repository root in the existing PictoGlyph research environment with NumPy and CPU PyTorch. The pilot downloads no models or data, writes a new JSON summary and never submits a job. The generated fixture uses repeating numbers and one validation-only token to check the scoring path.

```bash
python -m pictoglyphml.experiments.attention_pilot --fixture --seeds 17 29 43 --output smoke.json
```

To compare approved development data, choose **one** source. The first example reuses the existing local P123 research root and its verified source loader. The second uses already split JSON Lines records.

```bash
python -m pictoglyphml.experiments.attention_pilot --cache "$PICTOGLYPH_RESEARCH_ROOT" --seeds 17 29 43 --output cache-run.json
python -m pictoglyphml.experiments.attention_pilot --records development.jsonl --seeds 17 29 43 --output split-run.json
```

For JSON Lines, supply one parent per line using a [recognised stream key](pg_unified/features.py). This example illustrates two synthetic parents. Each inner list contains an intact run. Break runs at damage and line boundaries.

```jsonl
{"corpus":"linear-a","group":"example-a","split":"train","sequences":[["a","b","c","d"],["b","c","a"]]}
{"corpus":"linear-a","group":"example-b","split":"validation","sequences":[["c","a","b"]]}
```

Supply both splits for each corpus. Use unique parent identifiers across streams. Rosetta editions must use group IDs such as `rosetta-H:section-7` and `rosetta-D:section-7` so the partition check can detect shared sections. The loader validates the supplied split labels and group keys. It cannot detect wrongly labelled data or the same artefact given unrelated IDs. Keep the reserved test partition out of the input.

## What stays fixed?

- The [P123 window builder](pg_image_library/sequence.md) supplies all internal gaps with at least one intact token on either side and up to four on each. It removes the answer before embedding. The reader inserts a learned mask, adds learned positions and ignores padding when attending. Unknown context has a separate input code.
- Each stream has its own training-only vocabulary, embedding and output layer. The attention block and feed-forward layer are shared. Training uses eight epochs by default, AdamW at 0.006 and the P123 batch schedule of at most 1,024 positions per corpus. Each seed gives every trainable model the same batches. The default seed is 17.
- `--arm full` uses all training parents. Run a separate command with `--arm selected` and a fresh output path to use the P123 fixed hash selection of roughly one quarter. Small datasets may leave too few selected examples. Validation positions stay the same.
- Controls include training target frequency, the P123 two-sided count model and a freshly fitted P123 BiGRU. The BiGRU has a different parameter budget. This pilot makes no changes to [P138](pg_resnet_research/sequence.md) and does not replay its checkpoints, metadata blends or uncertainty intervals.

## Read the result

The report records the source fingerprint, settings, training inventory sizes, parameter counts and per-corpus scores. `n` counts validation questions. `unsupported` counts answers outside the training vocabulary, which score zero. Top-one and top-three values are fractions with shared credit for ties. The deterministic count rows appear once per corpus. Trainable methods appear once per corpus and seed.

Compare the same corpus and seed first, then check whether the direction holds across seeds and corpora. Adjacent windows overlap, so question counts overstate the number of independent examples. The fixture checks the implementation only. A useful result on development data still needs independent evaluation before selecting a model.

```bash
python -m pytest -q --import-mode=importlib pictoglyphml/experiments/tests/test_attention_pilot.py pictoglyphml/experiments/pg_image_library/tests/test_sequence.py pictoglyphml/experiments/pg_resnet_research/tests/test_sequence.py
```

## Public development results

The two-sided count model led on mean top-one and top-three accuracy for every script at both training sizes. The count model combines the training frequency of each sign with the counts for matching left, right and surrounding sequences. This is a strong comparator on short, repetitive texts.

The first run trained a shared model on Linear A and Indus. A second run included Linear B. Within each run, all methods faced the same gaps in the same held-out parent objects. The table gives mean top-one accuracy in percent for seeds 17, 29 and 43, with one deterministic score per control. The [aggregate scores](attention_metrics.csv) include top-three accuracy, sample standard deviations across seeds, unseen targets and vocabulary sizes.

| Training scripts | Size | Evaluated on | Gaps | Frequency | Two-sided counts | BiGRU | 4 heads | 8 heads | 16 heads | GQA 8/2 | MQA 8/1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A and Indus | selected | Linear A | 708 | 3.95 | 7.06 | 3.72 | 3.81 | 3.67 | 3.72 | 3.15 | 3.58 |
| A and Indus | selected | Indus | 95 | 15.79 | 18.95 | 11.58 | 10.53 | 13.33 | 11.93 | 7.72 | 11.58 |
| A and Indus | full | Linear A | 708 | 3.95 | 13.42 | 6.50 | 4.52 | 4.76 | 5.04 | 4.94 | 4.00 |
| A and Indus | full | Indus | 95 | 15.79 | 26.32 | 14.74 | 19.30 | 16.14 | 17.54 | 17.19 | 16.84 |
| A, Indus and B | selected | Linear A | 708 | 3.95 | 7.06 | 3.20 | 3.34 | 3.44 | 2.87 | 3.39 | 3.53 |
| A, Indus and B | selected | Indus | 95 | 15.79 | 18.95 | 11.93 | 10.88 | 11.93 | 13.33 | 12.28 | 9.47 |
| A, Indus and B | selected | Linear B | 2213 | 5.24 | 37.28 | 16.49 | 18.95 | 20.03 | 20.65 | 18.99 | 17.41 |
| A, Indus and B | full | Linear A | 708 | 3.95 | 13.42 | 7.86 | 5.18 | 4.28 | 4.19 | 3.95 | 4.71 |
| A, Indus and B | full | Indus | 95 | 15.79 | 26.32 | 18.60 | 9.82 | 14.04 | 11.23 | 8.07 | 13.33 |
| A, Indus and B | full | Linear B | 2213 | 5.24 | 55.45 | 34.28 | 38.11 | 40.49 | 41.78 | 37.84 | 35.22 |

On full Linear B, 16 heads scored 3.68 percentage points above four. For Linear A in that same run, four heads led 16 by 0.99 points. The Indus panel has just 95 gaps across 30 contributing objects. One extra correct answer moves its score by about 1.05 points. The results provide no reliable universal head count.

With all training parents, adding Linear B raised mean BiGRU accuracy on both Linear A and Indus. The larger training run also changed the number of updates and the random initialisation of some layers, so these comparisons cannot isolate cross-script transfer. An equal-update replay with independent parent splits would be a better test. An accurate prediction of a missing catalogue sign alone cannot establish its meaning.

### Reproduce these four comparisons

Use the existing research environment at the repository root. This recipe separately downloads the three [pinned development sources](pg_discovery_research/sources.md) and writes inputs and results to a fresh temporary directory. SigLA by E. Salgarella and S. Castellan and DĀMOS by F. Aurora, University of Oslo, come via pyaegean under CC BY-NC-SA 4.0. CISI by A. Parpola and colleagues uses the partial digitisation by Michael Carlson (2024) under MIT. The repository contains only aggregate metrics from this pilot.

The development loader removes duplicate transcriptions, including reversed Indus copies, before assigning parent groups. Each selected run uses the P123 hash selection within the training subset. No reserved tests enter the procedure. The recorded CPU environment used PyTorch 2.16.0+cpu and NumPy 2.3.5, with eight epochs per fit. Versions and hardware can affect the last digits.

```bash
export STUDY=$(mktemp -d)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -B - <<'PY'
import hashlib
import json
import os
from pathlib import Path
from pictoglyphml.experiments.pg_discovery_research import sources

root = Path(os.environ["STUDY"])
rows = []
for name, key, reader in (
    ("linear-a", "sigla-corpus.json", sources.catalogues.linear_a),
    ("indus", "cisi.zip", sources.catalogues.indus),
    ("linear-b", "damos-corpus.json", sources.catalogues.linear_b),
):
    archive = sources.cached(root / "cache", key, offline=False)
    records, _ = sources.rows_for(name, reader(archive))
    rows.extend(dict(corpus=name, group=r["group"], split=r["split"], sequences=r["sequences"]) for r in records)
    if name == "linear-a":
        continue
    output = root / ("joint.jsonl" if name == "indus" else "three.jsonl")
    with output.open("x", encoding="utf-8") as stream:
        for row in sorted(rows, key=lambda r: (r["corpus"], r["group"])):
            print(json.dumps(row, sort_keys=True), file=stream)
    print(output, hashlib.sha256(output.read_bytes()).hexdigest())
PY
for panel in joint three; do
    for arm in selected full; do
        python -B -m pictoglyphml.experiments.attention_pilot \
            --records "$STUDY/$panel.jsonl" --arm "$arm" --seeds 17 29 43 \
            --output "$STUDY/$panel-$arm.json" || break 2
    done
done
```

The recorded SHA-256 digests for the generated inputs are `dc21918ce6157e13f4e36c428acd7c29e7f5108ae9169528b5e53ce6e239d88c` for `joint.jsonl` and `db8bcbda2d40bd83cedfc3f3317432aabf8f321e6632b4dfc6a4587d13ba2e4a` for `three.jsonl`.
