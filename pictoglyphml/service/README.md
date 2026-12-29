# Local language prediction

This CPU baseline compares the **appearance** of symbol images against reviewed language labels from PostgreSQL. A high vote share describes a neighbourhood of similar images. It does not establish the language, meaning, or origin of a symbol. Scripts can be shared by several languages. The index uses only `symbol.language_id` joined to `language.id` and never infers labels from scripts or predictions.

## Run from `pictoglyphml/service`

Use Python 3.11 or later. These dependencies support language ranking and the service tests. Existing SigLIP 2 routes still require their original model, PyTorch, Transformers and GPU environment for inference. The CPU route loads no model weights and makes no network requests to external model providers.

```bash
python -m pip install -r requirements-language.txt
export PICTOGLYPH_IMAGE_STORAGE_ROOT=/absolute/path/to/symbols
export PICTOGLYPH_LANGUAGE_INDEX=/absolute/path/to/private/language-index
export PICTOGLYPH_LANGUAGE_DSN='host=127.0.0.1 port=5432 dbname=pictoglyph user=pictoglyph'
python -m app.language embed "$PICTOGLYPH_IMAGE_STORAGE_ROOT/query.png"
python -m app.language train --train-ids /absolute/path/to/train.txt --neighbours 5
python -m app.language predict query.png --top-k 3
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Use the same Java application database and absolute image root in both services. Supply database credentials through libpq configuration such as a password file. The training account needs read access to `symbol`, `language`, and `model_version` plus permission to insert model versions and use the identity sequence. The API reads the registered version at startup.

The training file contains one distinct positive **symbol ID** per line, with no header. Keep validation and test images, related copies, and unreviewed labels outside this file. Explicit selection rejects missing, unlabelled and unreadable rows. For an isolated development database containing only training fixtures, `python -m app.language train --all-labelled` reads every labelled row with a nonblank path, counting unreadable files as skipped. Both modes collapse byte-identical files with the same label and stop on conflicting labels for the same file.

## Predict and interpret

```bash
curl --fail-with-body http://127.0.0.1:8001/predict/language \
  -H 'Content-Type: application/json' \
  -d '{"image_path":"query.png","top_k":3,"symbol_id":42}'
```

The response identifies the saved model by `model_version_id` and `model_version`. Each ranked entry in `candidates` includes `language_id`, `score`, `distance` and the supporting `symbol_ids`. The optional `symbol_id` excludes the submitted symbol. Byte-identical copies of the query are always excluded. Both absolute and relative paths must resolve inside the configured image root.

1. The local encoder reads a single PNG, JPEG, GIF, WebP, BMP or TIFF frame, up to 20,000,000 bytes and 4,000,000 pixels. It corrects orientation, composites transparency onto white, converts to greyscale, resizes to 16 × 16 and flattens to 256 float32 values in [0, 1]. The Python entry point is `app.services.language_embedding.embed_image(path)`.
2. Exact nearest-neighbour search uses root-mean-square pixel distance in [0, 1]. The default neighbourhood contains up to five symbols. Equal distances are ordered by symbol ID.
3. Each neighbour contributes `1 / max(distance, 0.000001)` to its language. The score is that language's share of all selected votes. Distance is the closest supporting distance. Ties use smaller distance, then smaller language ID. Scores are uncalibrated and sensitive to the mix of training examples.
4. `top_k` limits the number of languages returned after voting (default 3, allowed 1–50). Omitted languages retain their vote share, so displayed scores can sum to less than one.

| HTTP status | Meaning |
| --- | --- |
| 404 | Image file missing |
| 409 | No independent labelled neighbours remain |
| 422 | Request invalid, file outside the root, too large, unreadable or unsupported |
| 503 | Index disabled, unavailable, or failed startup verification |

## Save, restart and check

Training saves a versioned NumPy archive with vectors, image hashes, labels and symbol IDs. This is the full fitted state for exact search. Training registers the version and configuration in `model_version` before atomically replacing `metadata.json`. A running process keeps its current index until restart. At startup FastAPI checks the database record and archive checksum, then loads the arrays with pickle disabled. No source training images or training run are required at restart. Leave `PICTOGLYPH_LANGUAGE_INDEX` unset to disable the feature. Check startup logs if prediction returns 503. The existing `/health` route indicates service liveness only.

```bash
python -m pytest -q tests
PICTOGLYPH_TEST_LANGUAGE_DSN='host=127.0.0.1 dbname=disposable' python -m pytest -q tests/test_language_postgres.py
```

PostgreSQL tests use a new temporary schema in the explicitly selected test database. They check CLI training, held-out labels sharing a script, restart with the training files removed, registration failures and tamper detection. Without the test DSN those tests are skipped. Synthetic fixtures verify the implementation and provide no estimate of accuracy on historical writing.
