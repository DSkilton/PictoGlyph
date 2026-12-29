# Language and script discovery

The [catalogue](discovery.json) proposes **14 language–script pairs** for comparison across 12 cases. Japanese contributes three pairs. Every row is a research lead. Nothing here authorises a training label, image download, or change to an observation.

## Which materials should we compare?

These are approximate **sampling windows** for selecting evidence. They say nothing about when a language began or ended. The modern controls share an intentionally chosen 2000–2025 window. The historical windows narrow the scope to particular examples, genres or periods.

| Modern control | Region | Writing system | What to check |
| --- | --- | --- | --- |
| [Bengali / Bangla](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-12/) | Bangladesh and West Bengal | Abugida | A dependent vowel can surround the consonant cluster. Keep the whole cluster and check for other languages using the script. |
| [Arabic](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-9/) | Egypt | Abjad | Compare connected forms in the same position and record optional vowel marks. |
| [Modern Greek](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-7/) | Greece | Alphabetic | Compare letterforms with Coptic and preserve accents and case. |
| [Mandarin Chinese / Hanzi](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-18/) | Mainland China | Logographic | An isolated character cannot distinguish Mandarin, another Chinese variety or Japanese. Require documented text context. |
| [Japanese / Kanji, Hiragana and Katakana](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-18/) | Japan | Mixed | Track logographic Kanji and each of the two syllabaries separately. Keep the surrounding text for reading order. |

| Historical control | Region and window | Writing system | What to check |
| --- | --- | --- | --- |
| [Coptic](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-7/) | Egypt, 4th–10th centuries CE | Alphabetic | Greek-derived letters occur alongside additions from Demotic. Check legacy Greek encodings and keep dialect and supralinear marks visible. |
| [Latin](https://romaninscriptionsofbritain.org/inscriptions/TabVindol291) | Vindolanda, Roman Britain, 97–105 CE | Alphabetic | Tablet 291 allows comparison of two hands in the same letter. Distinguish editorial restorations from visible strokes. |

| Ancient target | Region and window | Writing system | What to check |
| --- | --- | --- | --- |
| [Ancient Egyptian / hieroglyphs](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-11/) | Egypt, 2000–1700 BCE | Mixed | Pictorial signs can serve as sounds, words or classifiers. Preserve grouping and direction. |
| [Ancient Egyptian / Hieratic](https://www.ucl.ac.uk/museums-static/digitalegypt/writing/hieratic.html) | Lahun, Egypt, 2000–1700 BCE | Mixed, cursive | Match the hieroglyphic sampling window. Keep evidence of handwriting alongside transcriptions. |
| [Demotic Egyptian / Demotic](https://www.ucl.ac.uk/museums-static/digitalegypt/writing/demotic.html) | Egypt, 650 BCE–450 CE | Mixed, cursive | Record the language stage and script independently, with document genre and date. |
| [Classic Mayan / Maya glyphs](https://maya.nmai.si.edu/calendar/reading-calendar-glyphs) | Maya lowlands, 250–900 CE | Logosyllabic | **Low confidence in the language link.** Several Mayan languages appear in the record. Check the individual inscription and block order. |
| [Akkadian / cuneiform](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-11/) | Babylonia, 2004–1595 BCE | Logosyllabic | This selection covers Old Babylonian Akkadian. Other languages used the same script. |

## How the records fit together

Keep scripts as separate entities. The [observation schema](../../pictoglyphapi/sql/001_observation_foundation.sql) already links languages and scripts through an evidence-bearing many-to-many relation. For example, the shared `han` key links to two language candidates, and Japanese links to three scripts. The older Java `Language.scriptName` is a single display field and cannot express both relationships.

The catalogue reuses the observation and [review](../../pictoglyphapi/sql/002_review_script_catalogue.sql) script keys where available. `coptic` and `demotic` are proposed script keys. Language keys are local identifiers. Resolve them against reviewed language records before any database import. The catalogue makes no database writes.

- `reference` and `medium` identify a source-backed comparison proposal. A reviewer still needs to verify each object, transcription and language association.
- `hypothesis` and `low` identify a provisional attribution. Keep new machine-generated associations here until a reviewer supplies independent evidence.
- `sample_years` uses negative years for BCE and positive years for CE, with no year zero. Regions are sample locations.
- `script_family` groups writing traditions. `language_family` draws on the [UD language catalogue](https://universaldependencies.org/languages.html) and specialist references. A corpus may be transliterated, so its script column alone cannot identify the original script.
- `ltr` and `rtl` describe horizontal reading order. `ltr-or-vertical` allows vertical lines read downwards in columns progressing right to left. `paired-columns` describes the common Maya pattern of reading each pair across, then down. `variable` requires inspection of the layout.

## Read and validate

From the repository root, the first command validates every candidate and prints one JSON record per line with its source URLs. The second runs the catalogue checks.

```bash
python -m pictoglyphml.research.discovery
python -m pytest -q pictoglyphml/research/tests/test_discovery.py
```

Python callers can import `load_candidates` from `pictoglyphml.research.discovery`. To extend the catalogue, reuse existing keys, add the source URLs and describe the comparison in a candidate note. Keep conflicting readings and object-specific evidence in the review workflow.
