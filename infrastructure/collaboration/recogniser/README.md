# Private Hiragana inference

This optional CPU service ranks labels for a single, tightly cropped Hiragana sign. The reference is PictoGlyph's `pg_extended_research.baseline.GlyphCNN`, trained on the approved development split at 64 pixels with seed 17. Photographs may differ substantially from the manuscript training data. The network always ranks known classes. It cannot identify an unknown script or translate an inscription. Softmax scores are uncalibrated and must not be presented as a probability of correctness.

## Prepare a private model bundle

Use the machine with the trusted local experiment and a Python 3.11 or newer environment containing that experiment's PyTorch, NumPy and Pillow. Set `RESEARCH_ROOT` to the checkout containing the original training code. Set `CLASSIFIER` to the completed `full-size64-s17` run directory, `RELEASE` to the manifest in `hiragana-v1-approved`, `RELEASE_SHA` to its independently recorded SHA-256 and `OUT` to a fresh directory outside all repositories and public assets. Run these commands from this recogniser directory.

```bash
python -m pip install onnx==1.20.1 onnxruntime==1.24.4
python -B export_model.py --research-root "$RESEARCH_ROOT" --classifier "$CLASSIFIER" --manifest "$RELEASE" --release-sha256 "$RELEASE_SHA" --output "$OUT"
```

Supply `--checkpoint-sha256` when a trusted digest for `best.pt` is available. Otherwise the exporter records the checkpoint digest on first use. It checks the original baseline source, development membership, class order, release digest and completion records. It loads only the trusted state dictionary with strict matching. It verifies six synthetic inputs against PyTorch before writing the export. These checks establish numerical parity on those probes. They do not measure accuracy on photographs. No reserved or training images are opened.

Transfer only `model.onnx` and `model.json` over a private connection. Both contain class information. Keep them outside Git and the website's static assets. Use the bundle only where the model and labels are approved for that audience. The model directory must be traversable and the files readable by container UID 10001. For example, on the VPS save both files in a directory with group 10001, directory mode 0750 and file mode 0640. Mount that directory read-only at `/model`. Restart the recogniser after switching versions.

## Internal service

Run on a private Docker network with no published ports. Enforce user permissions and request limits at the portal. The service itself has no account system. Run a single worker and keep the administrator-controlled bundle read-only.

- `GET /model` on port 8091 reports readiness, model name, script, version and class count. The version is the first 16 hex digits of the model file digest.
- `POST /predict` accepts raw `image/jpeg` bytes up to 220 KiB. Supply a square 64–1024 pixel crop. The service applies EXIF orientation, converts to RGB, resizes to 64 × 64 using Lanczos and scales channels to [0, 1], matching the original pipeline for square RGB inputs. A successful response includes model, script, version and three ordered candidates with a label and score each.
- Unsupported formats, excessive size, malformed images, nearly uniform crops and saturation return 415, 413, 422, 422 and 503 respectively. The service does not write submitted images or predictions to disk. Its default command disables access logs.

## Test

In a clean Python 3.12 environment, install `requirements.txt` plus `onnx==1.20.1` and `httpx==0.28.1`. Run `python -B -m unittest test_recogniser -v`. These tests use a synthetic ONNX graph independent of private files. Before any demonstration, test the actual exported model on an approved development example and a known photograph. Keep these checks separate from reserved evaluation data.

## Local validation pack

Use Python 3.11 or newer with Pillow on the research PC. Supply the approved release and exported model SHA-256 digests independently, along with the original development run. PG_IMAGE_ROOT can point to a relocated image directory. The output must be a new private file on a filesystem that enforces Unix permissions.

```bash
python -B validation_pack.py --research-root "$PICTOGLYPH_RESEARCH_ROOT" --run "$CLASSIFIER" --model "$OUT" --release-sha256 "$RELEASE_SHA" --model-sha256 "$MODEL_SHA" --output "$HOME/PictoGlyph-validation.json"
```

The script selects the 32 lowest validation image hashes, checks the approved split, hashes and checkpoint, and produces a local JSON containing small metadata-free PNGs, expected labels and 16-digit image hash prefixes. Its size limit is 12 MiB. Only distribute crops where the source terms permit it. Never use this file as the hosted findings release. The model readiness endpoint includes class labels for the optional expected sign menu when the list fits the response limit. The UI falls back to text for larger models.

Run both Python suites with the test dependencies from the previous section.

```bash
python -B -m unittest test_recogniser test_validation_pack -v
```
