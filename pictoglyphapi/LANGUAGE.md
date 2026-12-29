# Symbol language history

The [Python service](../pictoglyphml/service/README.md) and the Java API must use the same PostgreSQL database. Configure the same absolute image root in both services and set `PICTOGLYPH_ML_BASE_URL` on Java if FastAPI is outside `http://localhost:8001`. Keep these development endpoints on loopback.

| Request | Result |
| --- | --- |
| `POST /symbols/{symbolId}/predict-language` | 201 with a new prediction. The caller supplies only the symbol ID. |
| `GET /symbols/{symbolId}/predictions` | 200 with newest first or an empty list for a known symbol with no predictions. |
| Missing symbol | 404 |
| Unavailable image or invalid input | 422 |
| No independent neighbours or changed image path | 409 |
| Invalid ranking, model registration or supporting IDs | 502 |
| Service offline or model unavailable | 503 |
| Prediction read timeout | 504 |

The response includes `id`, `symbolId`, `predictedLanguageId`, `modelVersionId`, `modelVersion`, `score`, `createdAt` and `details`. Each candidate in `details.candidates` records the training symbol IDs, nearest distance and share of votes. These are similarity scores. Inspect the individual examples before interpreting a language assignment. A prediction never replaces the symbol's recorded language.

## Reproduce the local check

Use Java 21, PostgreSQL server tools on PATH and a separate Python 3.11+ environment. Run as a normal user. The check starts its own temporary PostgreSQL cluster on loopback, starts both HTTP services twice and uses only generated images. It requires no GPU, shared database, local research disk or API keys.

```bash
python -m pip install -r pictoglyphml/service/requirements-language.txt
(cd pictoglyphapi && bash gradlew test --tests '*LanguagePredictionClientTest' bootJar)
python -B tools/check_language_stack.py
```

The query is outside the training set. The two fixture languages use the same script and the query has a different recorded language from the expected winner. Missing files and offline inference must leave history unchanged. The check compares model metadata before and after restart.
