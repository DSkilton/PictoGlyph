# P75 and P76 · Reading the accounting evidence

The earlier inspection of HT 88 and HT 122 informed these follow-ups. We specify KI-RO, KU-RO and PO-TO-KU-RO in advance. These are exploratory tests on existing development tablets. They cannot independently establish a translation or the value of a sign. The [P67 rules](../pg_semantic_discovery/arithmetic.md) supply the exact arithmetic, the development groups and the normalized GORILA rows.

## P75 · Every eligible KU-RO sum

Open `p75-ku-ro.json`. Look in `validation.checks` for every P67 match and mismatch ending in KU-RO. The signed difference is the recorded amount minus the predicted amount. A positive difference could reflect omitted inputs. A negative difference could reflect a narrower list. All misses remain misses. Arbitrary missing amounts could explain any discrepancy and give us no testable evidence.

- The original prefix starts with the first compatible entry. A blank qualifier means unknown units. Keep proper fractions exact. The input numbers, row references, boundary and qualifier are recorded.
- Two competing rules reset the list after an earlier KU-RO or add only the last two inputs. A proposed block with fewer than two inputs receives zero. The control computes the exact chance of a match with the same numbers randomly reordered within the block. With positive amounts a match requires half their combined value in the last position.
- Choose the rule maximising training accuracy minus its permutation control, giving each tablet equal weight. Ties favour the first listed rule. With fewer than two training objects retain the original prefix. Compare the frozen rule and its control on all fixed validation checks. Two or more held objects are required. The original rule and its control appear alongside them. Calculations on the queue batch the averages in double precision on CUDA.
- `divider_test` is a post-inspection sensitivity check. If the immediately preceding row is one label, a divider and a clean amount with no qualifiers, record what adding it would do. This never changes the scores. A divider may mark a real boundary. Uncertain marks and unparsed material do not prove damage. `validation.excluded` lists out-of-scope KU-RO rows separately.

## P76 · Relationships in lists and across faces

Open `p76-ledger.json`. Use the P72 lists, with an intact unnumbered heading followed by three or more consecutive labelled integer rows. Predict whether the final row starts with KU-RO. Compare the training frequency against that for headings containing KI-RO. Each training tablet has unit weight. Smooth the conditional estimate with two pseudo-observations at the base rate. Other headings use the base rate. Missing KI-RO training evidence therefore produces identical predictions.

Higher is better for `one_minus_brier`, one minus the mean squared probability error across all held lists. Two eligible tablets are required on either side for scores. Inspect individual observations even on blocked panels. Only the lists headed by KI-RO can distinguish the forecasts.

Test the [P67 cross-face calculation](../pg_semantic_discovery/arithmetic.md) with KU-RO fixed as a proposed subtotal. Check PO-TO-KU-RO as the combined sum only under the intact-tail rule. Inspect `component_checks` and `joint_exact` separately. A combined match can conceal two inconsistent component sums. Unknown components never produce joint support. The graph includes inconclusive records for untestable KI-RO and PO-TO-KU-RO rows. Both faces retain one parent ID. Repeated checks and training subsets share objects.
