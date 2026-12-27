# Reading the Greek context experiments

Both studies use the verified I.Sicily primary Greek editions and the inscription and text identity groups already used in P31–P34. Each selected arm takes a quarter of training groups **before** looking for annotations. This can leave very different counts of usable examples. The full arm uses all eligible training groups. Every arm scores the same held-out occurrences. Multiple editions of one group stay on the same side.

## P47 · Where do words begin and end?

Use only uninterrupted sequences of at least two explicitly marked Greek words (`w`). Exclude damaged or expanded words. Interrupt the sequence at unmarked text, gaps, line and block boundaries, uncertainty or other excluded markup. Strip diacritics, fold case and map final sigma to sigma. Strip spaces and editorial word markers from the model input.

- **Boundaries** asks whether each gap between letters fell between words or within one word. The model receives up to eight letters on each side of the queried gap. Other word breaks are hidden too.
- **Endings** asks which of three written endings (ος, ον, ου) completed a word of at least three letters. This task supplies the word location and restricts evaluation to the three alternatives. The context model hides the entire word. The form model sees only the letters preceding the suffix in that word. The combined model sees both. These endings can reflect inflection, but multiple grammatical analyses are possible. The score measures spelling recovery and cannot establish case, syntactic function or part of speech.

The main comparison is balanced accuracy for boundaries, using visible letters versus the amount of available context on either side. Check the sensitivity panel too. In the pinned edition one group, ISic001174, contributes 5,199 of the 7,841 boundary examples and 388 of the 485 ending examples.

## P48 · What might a missing span represent?

Predict the broad editorial category of a supplied span. The P32 protocol supplies the extraction rules for personal names, numbers, roles, places and organisations. A `name` requires a surrounding `persName`. Keep only simple, certain annotations. Exclude supplied text, expansions, uncertain readings and translations. Boundaries, unclear passages and punctuation stop the context window. Neighbouring text contributes letters without tags.

In the main comparison both models hide the spelling, length and category of the query span. The context model sees up to eight Greek letters on either side. The position control sees only the two flank lengths. The separate form and combined comparisons make the target spelling visible. These use the same 901 cases as the hidden comparison. The model receives no translation, catalogue attributes or inscription identifier. Recovering a broad editorial category does not identify the individual, translate the span or discover a sign's dictionary meaning.

Both context and position abstain if neither flank has visible letters. That occurs in 325 of the 901 validation cases. These remain in the scores. Only five validation occurrences are labelled organisation, so small changes in this category can move balanced accuracy substantially.

## Scoring and evidence

Character unigrams, bigrams and trigrams use training-only TF–IDF vocabularies, capped at 1,024 features per input source. A separator identifies the queried location. The model reuses the class-weighted P32 classifier on the assigned device. A fixed permutation of the training labels supplies a negative control for the context model. Each method trains separately. No validation labels enter the fit.

Top-1 gives the first choice credit divided equally across exact ties. Classes absent from training and abstentions receive zero. Balanced accuracy averages recall across the represented validation categories. Equal-group top-1 averages the within-group top-1 scores. The `-omit-largest` panel rescores unchanged predictions after removing the most frequent validation group for the task, using group ID to break count ties. Its balanced accuracy uses the categories remaining in that panel. This check is descriptive. Occurrences within one inscription share evidence.

Open `boundaries.jsonl`, `endings.jsonl` or `categories.jsonl` for each location's observation, label and predictions. The index is the zero-based extraction order within an edition for the phase. Left and right denote visible character sequences. Form is empty for boundaries, the stem for endings, and the marked text for categories. The corresponding `*-support.json` lists class counts, validation group sizes and recall per category. Missing training or evaluation evidence blocks a panel.

The Greek letters and labels are adapted from [I.Sicily](https://doi.org/10.5281/zenodo.2556743), Jonathan Prag and contributing editors, University of Oxford, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep the edition IDs, release credit and normalisation details with any permitted reuse.
