# GPT mapping review

`POST /ingestion/mappings/propose/gpt` evaluates an inline sample and returns candidates for a person to review. It has no dependency on a source downloader, repository or approval service. It cannot create a profile, approve a suggestion or import a record.

The route is disabled by default. A server operator can enable it with `PICTOGLYPH_OPENAI_ENABLED=true` and `PICTOGLYPH_OPENAI_MAPPING_REVIEW_ENABLED=true`, a configured `PICTOGLYPH_OPENAI_MODEL` and the server environment variable `OPENAI_API_KEY`. The existing automatic fallback switch is independent and can stay off. Enabling this route allows billable requests. Restrict access to trusted reviewers and use only field names cleared for external processing.

## Request

Send JSON with exactly these two properties. The source name identifies the local review. Only the discovered field paths are sent as source data to the advisor. The sample values and source name stay on the server during analysis. The response includes the source name so reviewers can match it to the correct collection.

```json
{
  "sourceName": "Museum sample",
  "sampleItems": [
    {"accession_number": "EA123", "metadata": {"display_name": "Object one"}, "image_url": "https://example.test/a.jpg"}
  ]
}
```

The request is limited to 32 KiB, 1–20 inline objects and 1–64 distinct scalar field paths. Objects can nest three levels deep. Source and key names allow up to 64 letters, digits, underscores, spaces and hyphens and must begin with a letter, digit or underscore. Omit arrays, source URLs, credentials and sensitive information. Local image reference checks inspect strings without fetching them.

## Review

All successful responses have status `PENDING_REVIEW`. Each candidate includes a target, discovered source field, confidence and explanation with sample coverage. The response also records model, prompt version, sample and field counts and the number of accepted and rejected suggestions. Here, accepted means a suggestion passed automated checks for presentation. Human approval is a separate step. Inspect the original records and independently verify identifier roles before using the normal profile review workflow. An accession number identifies a collection object and cannot serve as a sign identifier.

Invalid input returns 400, oversized input returns 413, disabled or unconfigured service returns 503 and an advisor failure returns 502. Provider errors and sample values are excluded from review logs.

Run `./gradlew test --tests '*Gpt*' --tests '*OpenAiResponseClientTest'` from the API directory. These tests use fake credentials, local samples and mocked HTTP responses.
