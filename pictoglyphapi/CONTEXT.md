# Reviewing archival context

The Spring service `MetadataEnrichmentTool` suggests uses of source material. It never assigns beliefs to people. A language name, script, place or time period alone produces no suggestion.

| Target | Where the tool looks |
| --- | --- |
| `SYMBOL` | `symbol.meta` and its original `sourceItem` |
| `LANGUAGE` | `language.notes` |
| `PLACE` | `place.meta` |
| `ARTEFACT`, `INSCRIPTION` | The matching type of `research_source_record`, including archaeological context and raw source fields |
| `SCRIPT`, `TRANSLATION_KEY` | A reviewer can supply a cited proposal through `ContextReviewService.propose`. Automatic extraction is unavailable for these targets. |

Query URLs and URLs containing credentials are replaced with a local record reference. Use a catalogue citation in `sourceReference` or an existing source URL. Explicit `context`, `contextType`, `context_type`, `usage` and `function` labels can contain a single value or a list. A `culture` entry is preserved as the source's wording. The tool also recognises a short list of complete object labels such as “funerary inscription”. It does not search arbitrary prose for keywords.

The initial scores are review priorities. Explicit fields receive 0.70 and object labels receive 0.50. These weights have no statistical calibration. Reviewers can record `UNKNOWN` and give their own confidence with a citation and explanation.

## Review workflow

1. Call `tool.suggest(targetType, targetId)` to store pending proposals and return those still awaiting a decision.
2. Check the source behind each proposal. Use `reviews.pending(targetType, targetId)` to see all pending proposals for that record.
3. Call `reviews.review(suggestionId, ReviewStatus.APPROVED, reviewer, reason)` or use `ReviewStatus.REJECTED`. Both decisions require a reviewer and an explanation.
4. Use `tool.approved(targetType, targetId)` to read reviewed evidence for the agent. Approval leaves the original record, confidence and training eligibility unchanged.

Identical proposals reuse their previous decisions. A second source or a different interpretation can be reviewed independently. Decisions cannot be overwritten. These methods are local Java services with no HTTP write endpoint.

## Illustrative records

These fictional catalogue entries show how two sources can support different uses. Each example depends on an explicit source field.

| Record | Source field | Suggested context |
| --- | --- | --- |
| Ancient Egyptian tablet | Catalogue A, object name “Funerary tablet” | Funerary |
| Same tablet | Register B, usage “Administrative” | Administrative |
| Coptic manuscript | Catalogue C, context “Literary” | Literary |
| Latin seal | Catalogue D, function “Legal” | Legal |
| Bengali or Bangla document | Catalogue E, usage “Trade” | Trade |

## Use in investigations

Only approved records appear as reviewed evidence. An exact shared use such as a trade or administrative context can support a candidate language when the symbol and language have different source citations. The lower confidence sets the strength. Different citation strings do not guarantee independent sources, so check the references. Broad cultural and religious categories remain background evidence. A missing or different use is neutral because one object can serve several purposes. Investigation never creates or approves suggestions.
