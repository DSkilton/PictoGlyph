# P98 · Test frozen patterns on new objects

The normal queue run saves `P98-<arm>/p98.json` for each of the three selected training sets and the full one. Each file records a fixed rule and replays that arm's P91 shortlist against the existing development parents. One parent offers an opportunity if any one intact run contains all the signs of a candidate, including repeats, in any order. A hit requires the exact consecutive order in one run. Each parent counts once towards either coverage measure, even with several matches.

**The independent test stays `BLOCKED_DATA` until a genuinely new collection is available.** The four arms share development parents. Their coverage figures cannot provide four confirmations. A completed queue job means the lock and coverage checks ran successfully.

## Collect a separate panel

Complete the original study first. Send the two pinned file digests to an independent curator **before anyone inspects the new panel for candidate matches**.

```bash
sha256sum "$OUT98/plan.json" "$OUT98/P98-full/p98.json"
```

Use a new edition covering physical objects absent from all prior research. Include all eligible parents under a documented sampling rule, even those with no candidate signs. Exclude reserved tests. Reject fragments, copies, reproductions and re-catalogued versions of old objects. Review ownership, rights and aliases manually. The curator supplies a UTF-8 JSON file and its SHA-256 through a trusted channel.

| JSON field | Required content |
| --- | --- |
| `plan_sha256`, `lock_sha256` | The two lowercase digests above, in order |
| `source`, `edition`, `licence`, `reviewer` | Nonempty provenance, edition identifier, permission basis and review reference |
| `script`, `unit` | `"linear-a"` and `"sign"` |
| `approved_local_research`, `reserved_excluded`, `overlap_reviewed`, `new_physical_parents`, `frozen_before_access` | Each must be JSON `true` following review |
| `objects` | Array of one record per physical object, including all known aliases and faces |

Each object has exactly these five fields. This example only illustrates the format.

```json
{"group":"EXAMPLE 7","aliases":["EX 7"],"ordered":true,"split":"replication","sequences":[["AB81","AB2"],["A301"]]}
```

Use unpadded A or AB identifiers only. Split runs at uncertainty, damage, faces and other breaks. Preserve order within each run. Do not include readings or meanings. The screen checks parent and alias keys against the pinned SigLA and GORILA sources and the rest of the new collection. It compares full flattened sign streams, including reversed copies. It rejects exact copies, one edit for lengths 5–19 and up to one edit per ten signs for longer streams. This screen may reject genuine formulaic parallels and miss unreported aliases or alternate encodings. GORILA comparisons use explicit A/AB Unicode signs. The review statements are attestations. Neither those statements nor file integrity checks can prove independence or usage rights.

## Score once after review

In the original project environment set `OUT98` to the completed study, `PANEL` to the approved file outside that study, and `PANEL_SHA256` to the curator's digest. The destination must be a new sibling of the original study. This optional CPU replay fits no weights and submits no new jobs.

```bash
python -B -m pictoglyphml.experiments.pg_pattern_research replicate \
  --output "${OUT98:?Set the completed study directory}" \
  --panel "${PANEL:?Set the approved independent JSON file}" \
  --sha256 "${PANEL_SHA256:?Set its independently supplied SHA-256}" \
  --destination "${OUT98%/}-replication"
```

Read `replication.json` in the new directory. The original queue report remains frozen. `graph.json` connects each full-arm assessment to its pattern and matching objects. `checksums.json` pins both outputs. Keep these local under the panel's terms.

The full arm alone tests for a positive excess in distinct matching parents against 999 within-run shuffles. Each shuffle contributes the largest centred support across the **entire** frozen full shortlist. `p_max` compares the candidate's centred support to that distribution with a one-draw correction. The three selected arms are sensitivity analyses on the same panel.

| Decision | Interpretation |
| --- | --- |
| `INSUFFICIENT_OPPORTUNITIES` | Fewer than two parents could have matched. |
| `NO_POSITIVE_EXCESS` | Hits did not exceed the shuffle mean. |
| `SUPPORTED` | At least two parents matched, hits exceeded the shuffle mean and `p_max` was at most 0.05. |
| `INCONCLUSIVE` | Positive excess fell short of the support rule. |

Support concerns repeated sign order under this control. It cannot establish meaning or a reading. Repeatedly changing the panel or rerunning on hand-picked subsets invalidates a prospective interpretation.
