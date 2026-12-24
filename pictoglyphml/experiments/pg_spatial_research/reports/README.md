# Local research review

Run this from the project root with Python 3.11 or later in the PictoGlyph research environment.
Pass any combination of the three input directories. Use a new private output directory each time.

```bash
python -B -u -m pictoglyphml.experiments.pg_spatial_research.reports \
  --nca "$NCA_ROOT" --context "$P2" --library "$LIBRARY" \
  --output "$REVIEW"
```

Open `$REVIEW/index.html` locally. The HTML embeds validation images and CATMuS previews. Keep it on a private drive for local non-commercial research. There are no remote assets, uploads, downloads, approvals or training runs. Evidence links open external sites only when selected. Each finished section has its own JSON file. The command writes the page after each section and exits with a non-zero status if a section fails. Refresh the page after completion if you opened it early.

## Restoration

The report checks cohort hashes, completed jobs, paired seeds, development splits, saved mask counts and matching example inputs. The score table averages the saved per-seed pixel metrics. A dash indicates an undefined metric in one or more runs. Mask selectors change only the score table. All saved images are from the nominal 40% setting at the trained step counts. At 64 pixels the square is 40 × 40, or 39.06% by area.

Compare MAE against the saved blank fill. Compare ink IoU against the fraction of target ink in the hidden pixels, the IoU from predicting ink everywhere. Expand the step table to see the same eight-step networks evaluated at 16 steps. Comparing these with a network trained at 16 helps distinguish extra updates at inference from longer training rollouts. Review the examples for invented strokes. These are synthetic gaps on known validation glyphs.

## CATMuS

The context directory must contain `catmus-source/download.json`, `catmus-staged-v2` and the previous `catmus-review/audit.json`. Only the protected input references and checksums carry over. The first run makes a new `catmus-review-v2` alongside the staged data, scanning the inventory and protected identity records. Later runs verify those inputs and preserve the existing review. Inspect any matches in `audit.json`. A manuscript flagged for conflicting dates stays undated.

Review the evidence for each manuscript in `catmus-review-v2/rights-review.csv`. The report displays up to eight of the 25 closest staged validation-to-training matches from `cross-partition-candidates.csv`. The ranking uses cosine similarity of centred, resized ink images, taking the closest training line per nonconstant validation line. This may miss related images. It does not search the protected images for visual matches. Check source item rights, shared parent pages, versions and near duplicates independently. Leave unresolved decisions pending. The report never invokes the approval command.

## Library

The library directory must contain the existing `library.sqlite3`. The command reads it in a single read-only transaction. The query can take a while on millions of records. The optional source ledger can count a shared image under multiple paths. The collection view attributes each candidate to a single selected locator. The Bullinger breakdown shows up to ten paths by selected count, when the collection and source CSVs include Bullinger. Treat decoded and contrast-checked images as review candidates only.
