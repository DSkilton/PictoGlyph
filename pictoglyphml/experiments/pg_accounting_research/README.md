# PictoGlyph · Linear A accounts and blind discovery, P83–P90

The eight studies revisit the accounting questions raised by six mismatches in P75. These are development checks. The people designing the rules have seen the material, including HT118 and HT122. The blind search hides sign names from the ranking algorithm. It tests whether a marker can be recovered by structure within this corpus. An independent test of an accounting function requires new documents.

| Study | Question | Comparison |
| --- | --- | --- |
| P83 | Where does a list start? | Fit one boundary rule on training objects. Keep the eight original checks separate from the expanded set. |
| P84 | Does a recurring label have its own subtotal? | Separate the matching entries and compare with pooling. Audit the side sum against all equally sized subsets. |
| [P85](amounts.md) | Could alternative fractions remove the discrepancies? | Retain all training ties on a grid of positive twelfths and test both boundary conventions. |
| [P86](amounts.md) | Can a hidden component or total be reconstructed? | Exact arithmetic versus visible and training modes. Every eligible list stays in the evaluation. |
| [P87](blind.md) | Can two subtotals and an extra entry make a grand total? | Test both the top equation and the preceding lists. Keep the two faces on one tablet. |
| [P88](context.md) | Does an attributed hand predict a numerical convention? | Compare with site alone and shuffled hands. |
| [P89](context.md) | Do recorded item markers help? | Predict fractional use and amounts of ten or more against matched controls. |
| [P90](blind.md) | What if we hide all marker names? | Freeze rankings of opaque IDs before validation, then reveal names and compare to shuffled searches. |

## Launch on the GPU queue

Use the existing CUDA environment and gpuq session. Let jobs using the same checkout finish before switching branches. Keep the checkout unchanged while work is queued. In the PictoGlyph checkout on this branch, run

```bash
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_accounting_research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUT90="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p83-p90-$(date +%Y%m%d-%H%M%S)"
echo "$OUT90"
mountpoint -q /srv/research &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT90"
```

One submission queues eight jobs. Each executes selected-17, selected-42, selected-73 and full. The selected runs use quarter samples of the same eligible training parents. The validation parents and scoring rules stay fixed. Full uses all 334 eligible training groups. Only a subset has eligible quantities. Repeating a fixed rule across arms adds no independent evidence. The scripts use GPU 0 via the assigned worker for tensor operations. Document parsing, exact rational arithmetic, parts of the randomisation and report generation run on CPU. These small studies may show little GPU utilisation.

```bash
python -B "$GPUQ" status
python -B -m pictoglyphml.experiments.pg_accounting_research status --output "$OUT90"
cat "$OUT90/highlights.csv"
wslpath -w "$OUT90/index.html"
```

Check for 32 verified runs and eight successful jobs. Partial reports can have empty tables. For a retry with the original output path, use `bash "$LAB/launch.sh" "$OUT90" --resume`. This verifies the original sources, environment, plan and saved checksums before continuing. Active tickets remain in place. A new output is required after code or data changes.

## Data and reproducibility

Only the previously pinned SigLA corpus and the normalised GORILA entries are needed. The launcher verifies both in `post-submission/discovery-cache-v1` and fetches missing inputs. Append `--offline` to forbid downloads. A corrupt file stops the run. No previous experiment output, unapproved library material, separate credentials or manual data preparation is needed. The run reads neither reserved tests nor manuscript images. Its plan records URLs, credits, hashes, cohort identities and environment. All derived output including the graph stays under the new study directory.

For a separate CPU replay on the same sources and panels, choose a fresh path and run

```bash
export CPU90="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p83-p90-cpu-$(date +%Y%m%d-%H%M%S)"
python -B -m pictoglyphml.experiments.pg_accounting_research public-check --output "$CPU90"
```

## Reading the evidence

Start with the ledger and blind search in `index.html`. Select a tablet for supporting observations, counterexamples and proposed checks. The graph preserves a single physical parent across faces and runs. Only validation observations contribute to the object counts. Training-only nominations remain visible. The graph describes evidence, without writing new meanings into the production knowledge graph.

* `highlights.csv` compares each focal method with a control only when they share a validation panel. `summary.csv` includes blocked and pending rows. `arms.csv` retains every individual score.
* `evidence-graph.json`, `hypotheses.csv` and `observations.csv` link claims to individual audits, alternatives, sources and shared witnesses. P90 links to the frozen training ranks. Evidence labels are descriptive.
* Each phase directory retains the cases and checksums. The status check revalidates every saved audit. `BLOCKED_DATA` means there is insufficient evidence for that metric. The corresponding case may still be useful to inspect.
* A fraction of exact sums among triggered markers differs from the P90 score in the comparisons table, which keeps abstentions in the denominator. The blind broad rule excludes damaged labels. P83's expanded sample additionally tests a rule permitting a damaged compound label.

## P83 and P84 methods

P83 fits one shared rule on the original training checks, first maximising exact matches and then closeness with equal weight per parent. Closeness is the smaller amount divided by the larger. Abstention scores zero on both metrics. Further ties favour earlier rules. With fewer than two training parents the original rule is retained.

1. **Strict** preserves the original P75 prefix with matching qualifiers and at least two terms.
2. **Divider** may add the one immediately preceding row separated by a word divider under the P75 compatibility check.
3. **Wider** takes contiguous labelled amounts across qualifiers and internal dividers. A prior total or unreadable amount breaks this window.
4. **Uncertain** also admits a labelled compound ending in `+[?]` when the quantity is readable. Different labels and units may not be additive.

The expanded comparison includes any KU-RO check with a readable target and at least one eligible window. Every method receives the same expanded panel. Gaps in the audit are recorded minus predicted. The fitted window is fixed before scoring. Earlier inspection suggested these rules, so a more accurate sum on the same cases is exploratory.

P84 uses only the original prefix. When the next readable label immediately after KU-RO has matching qualifiers, appears at least twice in the prefix and leaves at least two other entries, separate that label. The two recorded amounts do not decide membership. Otherwise retain pooling. For the side sum the descriptive control enumerates every same-size subset of positions up to 100,000 combinations. A separate comparison needs two eligible validation tablets. One KI example cannot establish a general rule.
