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
