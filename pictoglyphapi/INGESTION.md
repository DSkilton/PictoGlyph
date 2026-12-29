# Folder imports and artefact metadata

## Import a folder

Send a JSON body to `POST /ingestion/folders`. The folder must be visible to the API server and the language must already exist.

```json
{"languageId": 3, "folderPath": "/data/signs"}
```

The importer scans regular files in the folder in filename order. It uses the extension to recognise PNG, JPG, JPEG, SVG, TIFF, TIF and WebP files. It registers each path and derives a code from the filename. For example, `A 1.PNG` becomes `A_1`. A second import skips codes already registered for the same language.

| What happens | Result |
| --- | --- |
| Unknown language, missing directory or a regular file supplied as the directory | The job fails before moving files. The API returns HTTP 400. |
| Unsupported extension or failed save | The importer logs a warning, moves the file to `_manual_processing` and continues. Existing review files are preserved. |
| Duplicate check or review move fails | The importer logs a warning, leaves the file in place and continues. |

For `COMPLETED_WITH_MANUAL_PROCESSING`, check `manualProcessingFiles`. Each item reports its original path, current path and reason.

## Record archaeological context

The following optional keys belong in `archaeologicalContext` on `POST /ingestion/research-records`.

```json
{
  "material": "clay",
  "discovery_date": "1903-05",
  "current_institution": "Example Archive",
  "source_dataset": "Excavations volume II",
  "provenance_notes": "Excavation register, page 12"
}
```

Use the discovery date as recorded, including a year or month when that is all the source provides. The API keeps the artefact's historical date and the recording institution separate. The required `sourceId` identifies the source. The optional `source_dataset` can identify a specific volume or edition.

The API stores these keys in the existing JSONB context. Older records need no backfill. Source suggestions identify the source field and carry `SOURCE_RECORDED` status. Reviewed observations also accept these keys in `context` with supporting `contextEvidence`.
