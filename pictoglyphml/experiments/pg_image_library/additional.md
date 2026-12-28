# Additional local image sources

The image study can use any subset of these three sources alongside the chosen Omniglot panel. Each source retains its own alphabet and class identities. Classical and Omniglot Hiragana have different label inventories. Corpus Litterarum and Omniglot Latin also have separate labels. A routing score can reflect scan style, cropping and label conventions as well as script.

| Source option | Route | Training target | Group held together |
| --- | --- | --- | --- |
| `devanagari` | `devanagari` | Reviewed Unicode mapping for 46 publisher classes | Exact image hash |
| `hiragana` | `classical-hiragana` | Publisher variant code point | Manuscript |
| `litterarum` | `litterarum` | Annotated Latin letter, abbreviation or scribal sign | Page when identifiable, otherwise line |

## Local checks before queuing

The research root contains `releases/modern-v1-approved` and `releases/hiragana-v1-approved`. Each supplies a frozen `manifest.csv` and its `approval.json`. The matching image directories are `releases/modern-v1-candidate` and `releases/hiragana-v1-candidate`. The loader verifies the existing local research scope and release checksums. It reads development images only, verifying each against its manifest entry. If present, `annotations/hiragana-context/context-approved.csv` must match the reviewed metadata and the development manuscripts. Edition dates describe the source edition. They cannot date the invention of a sign.

For Latin, `--library` selects the preparation folder. Its `configuration.json` records the data root containing `overnight-images-batch2`. The three files needed under `overnight-images-batch2/corpus-litterarum` are `train-images.zip`, `train-labels.zip` and `data.yaml`. Leave them compressed and unchanged. This option requires PyYAML. From the project directory in the active environment, check the available files without launching a job.

```bash
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export LIBRARY="$PICTOGLYPH_RESEARCH_ROOT/post-submission/library-preparation-20261223-191658"
python -B -c 'import yaml' || python -m pip install PyYAML

python -B - <<'PY'
from pathlib import Path
from pprint import pprint
import json
import os
from pictoglyphml.experiments.pg_image_library.additional import preflight

root = Path(os.environ["PICTOGLYPH_RESEARCH_ROOT"])
library = Path(os.environ["LIBRARY"])
data = Path(json.loads((library / "configuration.json").read_bytes())["data_root"])
pprint(preflight(root, data, ["devanagari", "hiragana", "litterarum"]))
PY
```

The check verifies SHA-256 pins, the 73-class publisher list, line and label filenames, normalised YOLO boxes or polygons and class support. It reads the training ZIP index and annotations without decoding photos. The explicit check above fails on a changed hash or incompatible layout. Automatic source selection in the queue workflow lists any unavailable source and proceeds with the others. No images are downloaded. Keep model outputs, examples and source paths private.

## Reading the results

- For the two frozen benchmarks, the original validation split stays fixed. Calibration uses the first 15% of the training groups in a deterministic hash order, rounded down with at least one group. The remainder supplies training. Test rows serve only for integrity checks. Test images stay unopened.
- For Corpus Litterarum, both development holdouts come from the publisher **training** set, each using the same 15% rule on disjoint groups. The publisher validation and test archives stay unopened. Internal validation scores are unsuitable for direct comparison to the published test benchmark.
- The Latin adapter matches image and annotation stems. It recognises common page, folio and line suffixes and strips Roboflow aliases for grouping. Check `page_grouped_lines` and `line_grouped_lines` in the source details. The fallback can put lines of a page into different partitions. The two codices can occur in multiple partitions. None of these sources guarantees independent writers.
- Latin character boxes are supplied by the publisher. This study evaluates recognition given a crop. Recognising whole lines from unsegmented scans would require a detector as well. P123 orders boxes by horizontal centre within each line, then vertical centre and annotation order for ties. Overlapping abbreviations can make that order ambiguous. Blank crops leave gaps. Neither benchmark supplies ordered neighbours.
- The loader retains source archive, member, parent, digest and available catalogue fields per example. Latin crops additionally retain their line, source annotation, box and position. Blank crops are counted and excluded. Each grayscale sign is trimmed, scaled with preserved aspect ratio and padded to 24 × 24 with zero background.
- Exact image identity or group overlap across partitions stops loading. The combined panel also filters identical processed tiles across splits, keeping validation first, then calibration. This does not detect every near duplicate. Vocabulary comes from training only. Unseen validation classes stay in the denominator with label `-1`.

## Attribution

- Acharya and Gyawali, [Devanagari Handwritten Character Dataset](https://doi.org/10.24432/C5XS53), CC BY 4.0.
- Michael R. Zeng, Herman Chau and Paul S. Atkins, [Jibo-labeled classical hiragana image dataset](https://doi.org/10.5281/zenodo.18765466), CC BY-SA 4.0. Also retain the [NIJL and other collections processed by CODH](https://doi.org/10.20676/00000340) credit from the original release.
- Phillip Benjamin Ströbel, curator, [Corpus Litterarum v2](https://doi.org/10.5281/zenodo.16995048), CC BY 4.0. The source lines are from Codices Sangallenses CSG 11 and CSG 70 via e-codices. The study crops and rescales their annotated signs.
