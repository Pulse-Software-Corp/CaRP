# Word confidence alignment

[Back to README](../README.md)

`align-words` uses the existing Pulse text matcher to label each native word before attaching its confidence. It runs entirely offline. The target is **normalized agreement under the selected alignment**, not independently verified transcription at a physical word location.

```bash
uv run carp align-words \
  --input data/word-alignment-input.jsonl \
  --output-dir runs/word-alignment --workers 4

uv run carp evaluate-confidence \
  --input runs/word-alignment/labels.jsonl \
  --output runs/word-metrics.json --html runs/word-metrics.html
```

The output directory must be new. It contains `labels.jsonl`, `evidence.jsonl`, and `manifest.json`. Evidence preserves native IDs, normalized tokens, edit operations, reference IDs, reference deletions, exclusions, and document accounting. The manifest records the protocol, scorer revision and input hash. When source text is supplied, it also records the parent assignment policy. An interrupted or failed run retains an `incomplete.json` marker and must not be treated as complete.

`labels.jsonl` contains emitted words only. Consequently, `evaluate-confidence` excludes inputs with no emitted words from its document count, and its reported omission count does not include reference deletions stored only in `evidence.jsonl`. Report those omissions and zero-output inputs from the evidence alongside the metrics; the manifest counts all input document/provider/signal records.

## Exact reference joins

The optional review protocol runs `carp.word_joins.align_words` with protocol `pulse_word_alignment_v13_joins_v6`. The base v13 matcher chooses the reading and assigns words. The command-line scorer and frozen results keep the original protocol.

The matcher keeps controls available for locating labels, then excludes verified form checkboxes from word accuracy. The original reference tokens remain at their positions with operation `excluded`. A marker-only native word keeps its ID, confidence and box with reason `unscored_checkbox` and no correctness label. A marker split across native words needs a common owner. In a word such as `Yes[]`, the label still counts. Missing control symbols do not count as omitted words. The rule applies to annotated choices and standalone control markers in forms and tables. Literal brackets in code, prose and formulas stay outside this rule.

The matcher preserves printed asterisks next to table line breaks and emphasis tags. When adjacent cells wrap, native words may arrive in physical line order. On verified pages the matcher can restore cell order before alignment if the complete table agrees with the PDF glyphs, rows and columns are disjoint, and word boxes establish the cell assignments. It returns labels, confidences and source assignments in native order.

After resolving conflicting links, the matcher checks newly available omissions against the printed word positions again. Each occurrence can be claimed only once.

The matcher checks for complete out-of-order fields, interruptions in a table cell spanning rows, and short lines nested inside a paragraph. A repair must account for the original token owners and any new omissions. Spelling and punctuation differences in an identifiable nested line remain incorrect. Escaped opening brackets in code arguments and URLs are compared as printed characters.

A cross-page link can be released when verified local boxes identify an exact phrase or place at least 95% of its box inside a figure or chart with no competing text region. A figure word becomes unscored. Its former reference token becomes an omission unless a local word takes its place. Uncertain regions, competing owners and ambiguous repeated phrases prevent reassignment.

Some OCR arrays interrupt a title with words from the following paragraph. On verified word-only pages that lack global anchors, the matcher can repair a pair of disjoint regions whose interleaved words form one contiguous span. Each region must reproduce its complete token sequence in local order. The pair needs an existing exact match and cannot displace a claim outside the pair. The page keeps its original trust status.

A single substitution may match two or three consecutive reference tokens in one certain prose region when every other token in the span is omitted. The original prediction must exactly equal their concatenation, including case and punctuation. The reference phrase must be unique, separated by horizontal spaces on one line and free of competing claims. The page must have trusted geometry and every region needs a box. Alphabetic joins require at least 90% of the provider box inside the target region, with less than 50% in each other region. For a matching word and terminal mark, allow the box to extend into the margin. Require at least 80% in the target and less than 20% in each other region.

At the start of a new caption line, 40% coverage suffices for a punctuation join when the previous line ends with an exact match and the next two words match consecutively. All three neighboring words need at least 80% coverage in that caption. The competing-region limit still applies.

The rule accepts alphabetic joins of at least five letters with one part of at least three letters. It also accepts a word of at least three letters followed by a separate period, comma, colon, semicolon, question mark or exclamation point. A changed or missing mark still counts. For example, `Notice .` matches `Notice.` and differs from `Notice!`.

A number can share a native word with an opening or closing square bracket, or both. In a table, the number and every joined bracket must occur in the same cell of the selected reading. A bracketed word inside the horizontal bounds needs at least 75% coverage. Missing brackets, extra copies, changes to an exponent and different digits still count as errors. Footnotes also allow a separate terminal mark to join its word.

An `exact_joined_tokens` label has one native ID and confidence. Its component token links account for each reference once. For similar spellings that still differ, the reviewer's **Reference context** can show adjacent omissions. The linked token and score remain visible in Score details.

A detached terminal mark can overlap the end of an italic word. It must extend past the word’s right edge, share its line and have the same unambiguous owner. The joined spelling must match the visible reference at that token, including any punctuation removed during numeric normalization. A neighboring token must match unless the reading contains only one token. For an already matched word, a unique printed run confirming both positions can also establish the link when a neighbor is unavailable or the mark extends into the margin. Both native words retain their own confidence.

For a separate percent sign, verify the complete number, sign and closing punctuation. When the provider supplies a block, its transcript must include the percentage with a matching neighbor or contain just the single expected percentage.

A page header may attach a slash to either adjacent word or number. The reference must contain that exact pair once on one line, and both neighboring words must already match in the same header. Alternate readings can differ only in the spacing around slashes. A missing slash still counts as an omission. A joined footer counter must give the actual page number and document length. A table label ending in a slash needs a unique cell and a matching numeric identifier in that cell.

### Line breaks inside a word

A dashed number can wrap between the dash and the following digits. Require the complete number in the reference and provider transcript, a matched preceding word, opposite line margins and a unique PDF line break at the split. For word-only OCR, require two adjacent matches and verify both fragments against the printed positions. Preserve the dash, allowing equivalent dash glyphs.

A printed URL or email address can span up to eight native words, including a bare domain followed by a path. Check the complete visible spelling, including any final punctuation, against one isolated run of PDF glyphs. Each fragment must match its own position. If the PDF text layer omits a hyphen between letters at a line break, both transcripts must retain it and the next fragment must start on the following line to the left. Require an exact neighbor and, when supplied, one unambiguous source block with the whole address.

For other literal splits such as a signed table value, the two fragments must reproduce the reference spelling and occupy consecutive PDF glyph runs on successive lines. A table split also needs a matching source cell. Competing ink claims prevent the join.

The matcher keeps both native boxes and confidence values when a provider splits a word across lines. A line-end hyphen may be omitted when the reconstructed spelling agrees with the reference. Native block context and the return to the next line can confirm a wrap that the initial alignment missed.

On tilted pages, the end of one line and the start of the next can be at nearly the same height. For an unmarked wrap, check the line step at the left margin. The provider block must confirm the complete word and both neighboring words must already match.

A verified scan without PDF glyphs may have too few matches to establish page trust. The matcher can still join unmarked fragments at opposite margins when the second fragment is lower and both neighbors already match. All four boxes must belong to one unambiguous provider block and one reference region with a single reading. The joined word and its neighbors must occur together exactly once in each transcript. Both fragments receive credit for the same reference word. Page trust stays unchanged.

A wrap can also leave the remainder of the line unlinked. Restore that suffix only when it accounts for all remaining reference tokens and all remaining words in the same provider block, on the same baseline or across another verified wrap. A phrase of four or more tokens can contain one letter substitution, which keeps its error.

When one fragment is exact and the other has a small spelling error, the exact part receives credit only with a clear line transition and unambiguous local ownership. The other fragment keeps its error. The review card shows both fragments together and the original reference spelling.

### Split provider words

When a provider splits one word on the same line, both parts can link to the same reference token. Both keep their own confidence and count as errors. The letters, case and trailing punctuation must agree. The two parts need adjacent boxes, two exact neighboring words and a unique reference word in the region.

On a verified page with too few matches to trust its coordinates, the matcher also checks that one provider block contains all four word boxes and the complete phrase exactly once. This extra check also applies when a space replaces a hyphen at the split. Neither repair changes page trust.

The matcher preserves each native word and its confidence. In both block and word scores, `‘‘` and `’’` each count as one double quote (`"`). In prose blocks, straight pairs can also surround a complete quoted word or phrase, as in `''final order.''`. Individual OCR words retain straight apostrophes. A lone apostrophe or a trailing pair in `sin''(x)` stays distinct.

For measurements in prose, `7frac12`, `7 frac12`, `7½` and `7 1/2` represent the same mixed number. Each stream must contain the fraction. Single and double prose dashes are equivalent. A middle dot used as a period also matches a full stop. For a dotted initial, the letter and its following stop can match even if a preceding separator was omitted. The omission stays visible. A space inserted inside the next word still counts as a difference.

When a provider splits an identifier at missing underscores, each fragment keeps its own confidence and error. For example, `@EU` and `Eurostat` link to the single token `@EU_Eurostat`. Repeated identifiers require a unique assignment by position on a trusted page.

When a heading sits inside a larger illustration, a single OCR word may be the only evidence for the heading. Require a trusted page, one empty figure, at least 95% word coverage by the heading and a unique exact match among omitted words. The rest of the heading remains omitted.

For word-only OCR, a phrase can fall outside its expected position in the provider list. Recover two to six consecutive unclaimed words only when they fill the gap between two matched neighbors on the same line. The entire phrase must be unique and exact, with no competing word or region.

A single displaced word can also fill a gap if it reproduces an explicitly subscripted symbol on the baseline and every reference reading agrees. Exact neighbors and the word position must identify one gap. The word remains incorrect because the subscript was lost. For example, `ne` links to `n<sub>e</sub>` as a substitution. Unicode `nₑ` matches exactly. In a Unicode superscript run, an explicit superscript keeps adjacent Latin modifier letters raised, so `nₑᵒʳⁱ` matches `n<sub>e</sub><sup>ori</sup>`.

When two columns interrupt a line, the matcher can realign an entire two-line source block on a trusted page. The first line must reproduce complete reference regions in order. The second must continue the line already started by the preceding column. Each word needs a unique region, and every previously correct prediction must stay correct. A repeated caption line still counts as extra provider output. The viewer shows which copy matched.

If a parenthesis keeps a number and percent sign in a single reference token, adjacent provider words can still match when the complete literal token occurs between two exact anchors in a single provider block. Signs, digits, punctuation and brackets must agree.

On a verified page the matcher can join up to eight consecutive parts split at printed dashes, or a number and its raised suffix when the reference marks it as a superscript. The words must agree with the reference and their boxes must support one reading. If an insertion displaced the preceding word, the matcher restores the substitution to that word.

The same boundary checks apply before and after a page is confirmed. On trusted pages each repaired word needs at least 80% coverage by its reference and a 20 percentage point lead over other regions. Without verified coordinates the matcher uses only provider-side geometry. It can repair a short run between exact anchors when one provider block contains the complete phrase exactly once and only one partition fits. Each word must have a unique native parent. At most one single-letter substitution can remain and it still fails. For a detached final table number, require the entire native HTML table to agree with the selected reading, all prior words in order, matching alternative lengths and endings, and a neighboring number box on the table edge. These checks leave page verification unchanged.

### Signatures beside paragraphs

On a trusted page, an overlapping paragraph and signature can both claim the signature’s first word. The matcher releases the paragraph’s claim only when its final token is a single letter and a separate provider block reproduces the entire signature exactly. The signature must have one reading and at least two consecutive native words. Each word must identify that block as its parent and overlap the signature box by at least half its area. All words after the first must already match. The first word keeps its confidence and counts as correct once. The paragraph’s final letter becomes an omission.

### Printed word positions and token boundaries

On trusted pages the matcher can recover two to four adjacent boxes that spell a single reference token, or up to eight for a verified address. The group needs one substitution, otherwise unlinked fragments, a matched neighbor and a unique location. A same-line split needs a punctuation boundary. Line wraps require supporting print evidence. A sign on the preceding line of a table interval needs the matching lower endpoint in the same cell. The matcher shows the parts together as `exact_fragments` and keeps a separate confidence and outcome for each.

In the other direction, a returned word can match consecutive reference tokens across punctuation or a grouping space in a number. A table join must stay in one cell. If the PDF instead confirms a missing printed space, both tokens link to the word as `joined_word_spacing`. This counts as one wrong prediction at its original confidence.

A word can acquire two conflicting claims when the matcher splits its characters between regions. The matcher checks the complete spelling against PDF glyphs and requires a unique box on both sides. A replacement can move to an omitted token or exchange places with other verified replacements. A surviving owner blocks the move. Each displaced reference without a new owner becomes an omission.

### Repeated table headers

On verified pages the matcher can locate repeated headings by comparing all leading HTML header rows with the beginning of the PDF text in the table. The complete sequence must be unique, cells must be spatially coherent and ordered, and positions must be free of competing regions. Each changed link needs a unique reciprocal word box. Moving an existing link requires a valid replacement at both ends. An alphabetic superscript can match its visible spelling only with explicit markup and a raised PDF glyph. Letter case remains significant. Body cells do not participate.

## Optional attribution check

Use `carp align-words --check-attribution` or pass `check_attribution=True` to `align_words` to inspect possible word-order errors. For example, a provider may report the value printed in one table cell while alignment compares it with a different cell. A box for the entire table cannot identify the intended cell.

This check runs after v13 selects readings and assigns tokens. It requires approved page geometry and boxes for every region on the page. A disputed word must fall at least 95% inside one region and touch no other region. Already matched words can count toward that region’s spelling total at 50% coverage. The normalized spelling counts must balance. Each disputed token needs a counterpart that alignment deleted or paired with a different spelling. Partial matches, extra copies and independently located words keep their penalties.

The diagnostic records candidate counts and any unique counterpart’s token index in `attribution_conflicts`. A disputed word with no other error receives `correctness: null` and reason `ambiguous_word_attribution`. The original token edits and reference omissions remain in the evidence. Report `ambiguous_attribution_tokens` and scored coverage with metrics.

The diagnostic uses protocol `pulse_word_alignment_v13_attribution_v1` and target `pulse_aligned_native_word_agreement_checked_attribution`. Evaluate it separately. Default alignment and published scores are unchanged.

## Comparing transcript and word-at-location outcomes

Use `carp align-words --local` for a separate experiment with two targets. Run it separately from `--check-attribution`. Each native word ID and its confidence appear once in each output. Run `evaluate-confidence` on each file separately.

| Output | What a 1 means | When an outcome is available |
| --- | --- | --- |
| `labels.jsonl` | The normalized provider word agrees with the region transcript under the local alignment. | A verified page usually needs one eligible text region containing at least 95% of the word. Pages without usable reference geometry use page-local text alignment. |
| `at-box.jsonl` | The normalized provider word agrees with the checked word at its reported coordinates. | The native box and the checked word box must identify each other uniquely in the verified page frame. |

For example, a parser can return the words `cat sat` in the correct order with their two boxes exchanged. Both transcript outcomes can be 1 while both location outcomes are 0. A provider's claim about word transcription can therefore have a different interpretation from its claim about text at a location.

For location scoring, add `reference_words` to the document input. Each entry identifies a checked source word and its enclosing reference region.

```json
{"word_id":"w17","region_id":"paragraph-a","page":1,"text":"cat","bbox":[0.10,0.20,0.16,0.23]}
```

Check the transcription and coordinates independently of the parser being evaluated. Include neighboring and competing words in each checked area so the matcher can detect ambiguous pairings. A neighboring word with a checked box and unknown transcription can use an empty text string. It competes for a location and supplies no scored outcome. Coarse region boxes and unverified PDF text layers alone do not establish a word location. Without anchors, every location outcome is unknown.

**Local transcript matching.** On a page with usable geometry, the matcher selects the innermost eligible annotated text region by containment and compares its primary transcript. Overlaps with competing regions and excluded content can leave the word unscored. If only some reference regions on a verified page have boxes, the whole page abstains from local transcript scoring. Checked word boxes remain eligible for the independent location target. For a word that overlaps a candidate region by at least half its area but cannot be assigned, the matcher also checks the alignment with those neighbors included. An affected outcome or token placement becomes unknown. The neighbors earn no labels. A table with only an outer rectangle supplies a table transcript. Cell-level localization requires separate cell boxes. After ordering words by their provider parents when supplied, the matcher tests all minimum-cost token edit alignments within the region. It credits a token at a unique equal position. A unique substitution or insertion can establish an error. Repeated occurrences, conflicting reading order and recognizable rejoined line fragments can leave an edit unresolved. One established error makes a multi-token native word incorrect. A region exceeding the edit-matrix budget remains unresolved. On a text-only page, repeated spellings with conflicting fallback labels are unscored.

An unambiguous insertion of every token in a native word has status `spurious`. The text-only fallback keeps the original scorer’s status. A detached terminal mark and its adjacent stem can share one reference token when their spelling, source order and geometry agree. The same rule applies to an exact visible superscript split licensed by explicit prose markup. A recognized two-part checkbox stays unresolved if the parts have different provider parents or only one part qualifies. Each native record retains its own confidence.

**Location matching.** Two boxes are contenders when their intersection covers at least 30% of the smaller box. An accepted pair must be each other's only contender, have IoU of at least 0.50, and overlap along at least 75% of the larger width and 55% of the larger height. The matcher examines spelling only after establishing correspondence. It preserves diacritics under the existing word normalization. Both diagnostics use the parent region’s footnote and empty-control conventions. Supply native and checked words in their own reading order so each stream can establish currency context independently. Both targets respect explicit and inferred provider parent boundaries.

The local manifest reports scored and emitted counts for each target. Compare coverage as well as errors, including high-confidence errors on the same word IDs. The evidence file gives each word's local alignment reason and location decision. For reference-token deletion accounting, use the original alignment protocol described below.

## Input

Supply one document/provider/signal object per JSONL line. This is a synthetic example; serialize it onto one line:

```json
{
  "provider": "example-parser",
  "document_id": "document-a",
  "signal": "native-ocr",
  "cohort": "challenge",
  "annotated_pages": [1],
  "geometry_pages": [],
  "references": [
    {"region_id": "paragraph-a", "page": 1, "text": "cat on mat", "category": "Text"}
  ],
  "words": [
    {"unit_id": "word-a", "page": 1, "text": "cat", "confidence": 0.95},
    {"unit_id": "word-b", "page": 1, "text": "on", "confidence": null},
    {"unit_id": "word-c", "page": 1, "text": "hat", "confidence": 0.90}
  ]
}
```

- Preserve the provider's original word order and use the text its confidence actually accompanies. OCR text can differ from the final refined parse.
- Optional `source_regions` is the provider’s ordered list of `{region_id, page, bbox, text}` objects. A declared native parent can omit its box. Block `text` is optional and must come from the provider. Supply the empty string for an observed empty block. Use the provider’s original word and block coordinates in the same frame. Words may declare `source_region_id` for their original parent.
- `annotated_pages` declares the reference scope, including annotated empty pages. Pages are positive integers.
- Words and reference regions optionally include `bbox: [left, top, right, bottom]`. Coordinates on a page must use the same frame and units. `geometry_pages` explicitly permits their use; its default is empty, so matching uses text alone. Missing boxes stay `null`.
- Reference regions optionally include `uncertain: true`. Figures, charts, formulas, images, uncertain regions, and empty reference text are excluded from the transcription target.
- Native `unit_id` values are unique within a document; reference `region_id` values are unique within a page. Every word explicitly includes a finite confidence in `[0,1]` or `null`.
- Optional document fields are `cluster_id`, `strata`, and `score_semantics` (`probability_correct` by default, or `ranking`).

## Alignment and labels

1. **Project the text.** Apply Pulse normalization and tokenization, then serialize tokens with single spaces on both sides. This makes CJK and Thai character tokens, and precomposed Hangul syllables, independent of whether a native record contains one character or several. The adapter also separates currency symbols and trailing percent signs from supported numeric amounts on both sides. Digits, signs, and decimal/group separators stay together. Retain each native word as a separate output block with its original ID. Group words using their provider-owned source regions as described below. Project eligible reference regions to text blocks; project table captions, individual cells, and outside-table text separately. Include numeric and checkbox tokens, unlike the Pulse accuracy scorer's words-only category. These projections evaluate text content, not table structure or formatting.
2. **Find reference spans.** Call Pulse's existing `matched()` procedure. It places reference blocks into output text streams, prevents overlapping character claims, and can use coordinates after validating agreement from near-exact text matches. It searches the reference page and the adjacent pages. The wrapper does not change these matching rules.
3. **Align tokens.** Within each claimed span, use the same unit-cost word Levenshtein alignment as Pulse's word-error scorer. Preserve equal, replacement, insertion, and deletion operations and their native-word provenance. A match to only part of a native token cannot certify the entire token.
4. **Recover case differences in unplaced text.** On pages explicitly approved for geometry, consider only non-table regions whose reference tokens are all unclaimed deletions. A previously unclaimed native word must have at least half its box inside exactly one eligible region on the same page. Excluded or unresolved words stay out. Compare the two token sequences in order using Unicode case folding. Ignore tokens with unequal occurrence counts and skip the region if the remaining order disagrees. Recover only runs contiguous on both sides with at least one spelling difference. A pair with different original normalized strings receives `replace`, even if the folded strings agree. An identical token in the same run receives `equal`. A recovered pair removes one reference omission. Existing matches and partial claims are preserved.
5. **Check detached punctuation.** On a geometry-approved page only, a single following period, comma, semicolon, colon, exclamation mark, question mark, ideographic period or ideographic comma can complete a word. The two adjacent native records must each contain one complete normalized token. The first ends in a letter or digit. Joining the tokens must reproduce the entire case-sensitive reference token exactly. One record must already be linked as a substitution and the other must be free. An existing match, missing mark, wrong mark or ambiguous assignment cannot qualify.
6. **Check line breaks.** Link fragments of a single reference token only when verified positions show a line break and the entire spelling agrees under the version 9 rules below.
7. **Check prose superscripts.** Revisit substitutions only when the visible spelling matches and explicit markup identifies a supported prose form.
8. **Label each emitted unit.** A nonempty native record is correct only when every normalized token is an equal match. Any replacement, insertion, or partial-token match makes it incorrect. Records with unresolved tokens and no established error remain unknown. Confidence is attached afterward by native ID; missing confidence never changes alignment.

For an eligible native record `u` with normalized-token index set `J(u)` and token operations `op(j)`, the binary label is:

```text
Y_u = 1     if op(j) is equal for every j in J(u)
Y_u = 0     if op(j) is replace or insert for any j in J(u)
Y_u = null  otherwise, or if the record is outside the declared scope
```

A partial-token match is recorded as `replace`. This is one label per native record, including when normalization produces several tokens. Reference deletions are recorded separately in the evidence and never receive fabricated confidence. Entirely inserted native records have `status: spurious`; a substituted record remains `predicted` with correctness zero.

For inline math, an explicit LaTeX tilde on a single letter renders as the letter with a combining tilde. For example, $\tilde{x}_i$ compares as x̃_i. The Unicode subscript ᵢ has the same spelling as a tagged subscript i. A baseline i, a missing tilde, and a different case retain their distinctions. Literal identifiers such as tildex in prose stay literal. This conversion leaves display formula tokens unchanged.

The current protocol is `pulse_word_alignment_v13`. It adds optional PDF evidence for the order of words in form fields. The command-line JSONL path does not supply this evidence. To enable the rule in Python, pass `field_resolver=make_field_resolver(regions, glyphs)` to `align_words` on pages approved in `geometry_pages`. Import `make_field_resolver` from `carp.study.word_positions` and use the original PDF glyphs from the same document and coordinate frame as the reference.

Under `verified_form_fields_v1`, the PDF characters inside a `form_field` box must reproduce the entire reference after removing whitespace from the reference. This check preserves case, punctuation and the printed control characters. An uncertain region or one with alternate readings cannot qualify. The resolver supplies only the glyph centers in PDF order. The ordering step never compares the native prediction with a reference string, consults a confidence or tries alternative orders to maximize the score.

Each native word must have at least half its area in exactly one reference region, including competing excluded boxes. Every glyph center must belong to exactly one word in the field, and its owner sequence must agree with the spatial order of the words. The matcher groups words into horizontal rows using half the shorter word height as the minimum vertical overlap, then sorts each row from left to right. It rejects words in one row that overlap by more than 20% of the narrower word’s width. Adjacent rows must overlap horizontally and share less than half the shorter row’s height. The vertical distance between their tops cannot exceed 2.5 times the taller row’s height. A continuous vertical gutter wider than twice the tallest row disqualifies the field. Split controls move as a unit.

The matcher gathers the words of each qualifying field at their first occurrence on the same page and within one provider parent. Without provider regions, each page supplies a single stream. A missing box, ambiguous owner or unresolved parent inside the interval blocks the move. When several interleaved fields have overlapping intervals, all must qualify together. Intact intervening phrases retain their order. The evidence lists native IDs in the field’s matching order in `field_order_unit_ids`, separately from the earlier checkbox rule’s `form_order_unit_ids`. The labels remain in provider order. A reordered word still undergoes the usual text comparison and retains its original confidence.

Version 12 introduced checkbox equivalence in the base matcher, before the matcher excludes control marks from word accuracy. Word scoring treats `[ ]`, `[]`, `()` and `( )` as alternative spellings of a confirmed empty checkbox. Both halves of a split pair link to the same reference token. Each keeps its own ID and confidence. A mark attached to a label must also match the label, including case. Checked marks remain distinct and omitted boxes remain reference omissions. A literal bracket inside an expression is outside this rule.

On pages with approved coordinates, the matcher can regroup interleaved option rows within one provider parent when each row belongs to a distinct, nonoverlapping field. For an explicit grid in a table cell, require the complete printed rows of option labels to agree with the grid derived from their boxes. The output retains the provider's native ordering.

The optional `position_resolver` can repair conflicting reading order on trusted pages. Build it with `carp.study.word_positions.make_resolver` from reference regions and the original PDF glyphs, independently of the model predictions. A whole region or a unique complete cell must agree with the PDF. Require mutually unique boxes with both centers inside the other box, at least 70% overlap of the smaller and 40% of the larger. A competing half-overlap or an unresolved displaced link disqualifies the repair. Correct links can only swap with identical words. The scorer compares the linked text case-sensitively and preserves native confidence values.

The `pdf_token_v2` position check can undo a split across columns or table cells when all the old links are replacements. Every affected word must have a unique PDF position and match the complete reference at that position exactly. A missing proposal or a spelling difference leaves the whole chain unchanged.

An unlinked insertion and a remaining omission can also pair on a verified page when the native word, selected token and print inside the native box agree exactly. Locate the token using the complete region or a unique surrounding phrase in the PDF. A repeated table phrase requires two already linked words bracketing the run, each verified at its printed position. The same reciprocal box checks apply. Competing regions, uncertain text and alternate readings disqualify the recovery. The original confidence stays with the word.

For non-table regions, a rounded coordinate can clip a character and invalidate every token. If the original lookup fails, retry within one thousandth of the page on each edge. Require an exact reading of the entire region and preserve prior claims on the glyphs. A short table label above a longer line can span up to three line heights when both lines form one unique cell, the lower line spans the upper word, and the gap is empty.

For dotted prose abbreviations the stem may be a capital letter or a lowercase or capitalized Latin word. A literal period must precede the explicitly raised suffix of one to three lowercase letters. For example, `Hon.<sup>ble</sup>` accepts `Hon.ble` and adjacent `Hon.` and `ble`. Moving the period or changing any letter still fails. This rule is shared by all providers.

A scored caption with a unique box match can use these prose rules even when a larger illustration covers at least half of the caption. This exception requires a pre-existing substitution anchored in the caption. An overlapping uncertain region still blocks recovery. The figure itself stays excluded.

Version 10 introduced the superscript checks. The scorer accepts an explicit raised suffix on an English ordinal, a recognized dotted abbreviation, or a parenthesized footnote number with a corresponding footnote on the same page. For example, `27.<sup>th</sup>` matches `27.th` or the adjacent records `27.` and `th`. The period is still required. A note call `(<sup>1</sup>),` accepts `(1),` or `(1)` and `,`. The full cleaned spelling must agree before numeric punctuation removal. Literal carets, mathematical powers, subscripts and table cells receive no new equivalence.

The existing alignment must supply a substitution. Two pieces must be consecutive in the original provider output, on the same line with overlapping heights and adjacent edges, and have no conflicting parents. On geometry-approved pages each must fall at least halfway inside one common, unique reference region. Otherwise the two records must share a single unambiguous provider parent. This uses provider-relative proximity without authorizing page geometry. A shifted substitution immediately before a raised suffix may move back to a free word only when that word differs from its reference solely by the final punctuation mark. It remains incorrect.

Affected native labels receive `exact_superscript` and retain independent confidence values. Each reference records `superscript_text` and any `continuation_unit_ids`. A complete group counts once for reference agreement when choosing alternative readings. No block or document score uses this equivalence.

Version 9 introduced wrapped text. After aligning punctuation, the scorer can link two consecutive native records across a line break to one reference token. A third record may supply an adjacent closing mark. One record must already be a substitution for that token and the others must be free. The joined spelling must match the entire cleaned reference before numeric punctuation removal. Case, lexical hyphens and punctuation still count. This covers URLs, email addresses and ordinary words. Tables, numeric-only splits, mathematical expressions, conflicting provider parents and ambiguous locations are excluded.

A discretionary hyphen at a verified line break can be ignored when a single word exactly reproduces the reference after joining. For example, `enve-` and `lope` can match `envelope`. Each side of the break must have at least two adjacent letters. Only a literal hyphen-minus or Unicode hyphen qualifies. The exception excludes URLs, numbers and inner hyphens. A hyphen in the reference is still required.

The records must be on one page with verified geometry. At least half of each box must lie inside the same unique eligible region. The first piece must end in the rightmost fifth, the continuation must start in the leftmost fifth, and the second box must start farther left. Box heights must agree within a factor of two and centers must advance by 0.5 to 1.9 times the taller height. The optional mark uses the same proximity rule as detached punctuation.

If the provider returned the continuation out of order, only a discretionary hyphen can qualify. The first piece must be the substitution. Its preceding and following native records must already match the preceding and following tokens in the same passage. The preceding word must be next to the first piece. Exactly one box across the break must be immediately to the left of the following word. Both horizontal gaps must be between zero and one word height, with at least half the taller box overlapping vertically. A displaced pair cannot include a detached mark.

Each piece retains its own ID, text and confidence and receives `exact_line_wrap`. Reference evidence records the first ID, `continuation_unit_ids` and `wrapped_text`. The complete group represents one reference token for alternative readings and omission counts. Native records remain separate observations for confidence evaluation. This rule applies only to word labels.

Version 8 introduced detached punctuation. A detached mark must be at the word’s right edge, with at least half the shorter box’s height in common. In normalized page coordinates allow overlap of at most half the mark’s width or a gap of at most 0.35 times the word’s height. At least half of each box must fall inside the same unique eligible reference region. Table regions, unresolved exclusions and conflicting provider parents are ineligible.

An exact pair has reason `exact_split_punctuation`. Each native prediction keeps its own text, ID and confidence and receives a correct label. Both point to the same full reference token. The reference retains the word’s `unit_id` and the mark’s `suffix_unit_id`. Count the reference once for omission and alternative-reading checks. The separate block and document scores are unaffected.

The `florin_prefix_v1` currency rule treats `ƒ` and lowercase `f` as equivalent before a monetary amount. Examples include `ƒ 12,000`, `ƒ5000` and `ƒ 1.—`. For a detached native sign, the amount must follow on the same page, with compatible parent and line information where available. The text comparison preserves case, digits and token ownership. The rule does not repair missing markers, number substitutions, or table reading order. Amount syntax is a heuristic. Keep explicit math and code markup for expressions where the distinction matters. The run manifest records this rule separately from the alignment protocol.

Version 7 introduced the following conventions. Word and block comparisons read `℔` as `lb` and both `½` and `1⁄2` as `1/2`. A mixed number such as `2½` becomes `2 1/2`, distinct from `21/2`. Ordinary case, punctuation and unit spacing rules still apply. The original text and number of native confidences are unchanged. A native mixed number can produce multiple scoring tokens with one confidence label. At a table boundary, if one native token is split into two substitutions across adjacent cells, the scorer restores the exact whole-token match only when it is unique and the competing edge is part of a mixed half. The unclaimed part of the number remains a deletion.

Version 7 retains case-aware link recovery from v4. Like v3, it processes paired superscript and subscript tags before reading embedded styles. Literal superscript asterisks survive as markers. A footnote marker directly before a word gets its own token. Case remains significant. This version retains the v2 rules for escaped Markdown style marks, currency and percent tokens, and precomposed Hangul syllables. Missing symbols remain reference deletions, and repeated output cannot claim the same reference token twice. A joined record remains one observation and is incorrect if any of its tokens is incorrect. Recompute labels when changing protocols rather than pooling old and new labels.

### Footnotes and approved readings

An identified footnote call or note label accepts either `*` or `•` per symbol, including escaped, attached and superscript forms. A prefix on a footnote or an explicit raised note marker in eligible text supplies the reference evidence. The word adapter checks ownership on verified pages and uses neighboring text or a single region when coordinates are unavailable. The matcher still needs to establish a link. Marker count, surrounding punctuation, case and omitted symbols remain meaningful. This rule does not translate ordinary list bullets, Markdown styling, formulas or table significance marks into footnotes. Unicode NFKC already maps long s (`ſ`) to `s`.

Version 6 also accepts `⁂` and a literal pair of stars (`**`) as equivalent lead-in markers. A prose asterism has two alignment components. A joined prediction keeps one native word and confidence. Two adjacent star records can each claim one component when their page and parent agree, they are contiguous on the line or share a declared parent without boxes, and the marker has local support. A lone star, a third star and an omitted symbol cannot substitute for the pair. Paired bold delimiters do not supply a marker. Block scoring uses one literal pair in the normalized text. This leaves the original annotation and prediction strings intact.

A reference may include an optional `alternatives` array of distinct, nonempty, complete region texts. Keep the original `text` and any markup. Freeze a single set of approved readings for all providers before publishing. For instance, a region whose primary is `&c., &c., &c.` may have `"alternatives": ["&C., &C., &C."]`. The scorer never merges parts of different readings.

For each region, hold all other regions at their primary reading and run the word alignment with each candidate. The comparison pool is the union of linked native token identities across candidates for that region. Use token F1, twice the number of reciprocal exact matches divided by the sum of the pool size and the candidate’s reference token count. Deletions stay in the denominator. Ties and lack of evidence favor the primary, then annotation order. Run the final choices together through the ordinary matcher to enforce single-use assignments. The alignment records each nonprimary choice in `selected_readings` as page, ID and one-based alternative number. Neither confidence nor a provider-specific exception enters this decision.

Block matching keeps the geometric pair and exclusions fixed. It chooses the full reading with greatest normalized character similarity and records a winning alternate in `reading`. Word and block comparisons may prefer different readings. This policy does not change the separate document parse grade.

### Token boundaries

These conventions ignore spaces between character tokens, including Korean syllables. They do not verify Korean word boundaries or compose Jamo across separate native records. Currency handling supports Unicode currency symbols, optional one-to-three-letter uppercase prefixes, and amounts with signs and decimal/group separators `.` or `,`. It does not make arbitrary punctuation or numeric fragments interchangeable.

Some OCR arrays interleave columns row by row. With `source_regions`, a declared parent takes precedence. Otherwise only blocks on the same page covering at least half the word box compete. The geometric choice uses the largest fraction of the word covered, then the smallest block area and then provider order. Omit block text to replay this earlier behavior.

The `provider_text_v1` policy can resolve competing boxes using the provider’s own transcription. It requires text for all candidates, a unique case-sensitive word occurrence and support from an adjacent native word in the target block. The move must complete the entire target transcription with one contiguous run of native words. The scorer skips partial or interdependent repairs. Moves from one source must preserve the relative order of all words originally assigned to it. Unresolved cases keep their geometric choice. The evidence records `provider_text` for a reassignment. Neither the reference nor the confidence enters this decision. No word text, confidence or coordinates are replaced.

Before the form and control ordering passes, words keep their original order within the assigned block. Unassigned words follow in their original page order. Without source regions, the scorer starts from the original page order.

Excluded reference regions can overlap valid text, so they do not suppress established matches to eligible content. Unmatched words inside excluded regions remain unknown. On a page with excluded regions whose geometry cannot resolve scope, unmatched words remain unknown rather than being declared extra text. On fully transcribed evaluated pages, unmatched output is an insertion error.

Repeated words follow the matcher's deterministic assignment. Multiple equally plausible placements can produce different per-occurrence labels; the chosen correspondence is not proof of a word's physical origin. Inspect the retained token evidence and report reference quality and label coverage alongside confidence metrics.

A region without enough text or position evidence may remain unpaired even when some emitted words are transcribed correctly. Those words can become insertion errors on fully transcribed pages. This is disagreement under the selected alignment, not proof of a transcription error.

Projected reference table cells inherit their table's box, so those boxes do not verify cell locations. Grouping by a provider's whole table can also leave interleaved multiline cell text. Report such residual ordering failures separately from verified transcription errors.

## Relationship to other scorers

This adapter reuses Pulse alignment while adding native-word identity, per-record labels, and reference-side accounting. Its mean word agreement is not Pulse's aggregate words-category score: the unit, token scope, denominator, and treatment of omissions differ.

[The pinned ParseBench implementation](../THIRD_PARTY_NOTICES.md#parsebench) of `text_next` matches page token sequences using long exact runs, contextual sequence alignment, short-line matches, and displaced identical tokens. It separates content credit from order and severity. Our adapter calls Pulse's block-to-span matcher; it is not a modification of ParseBench.

Earlier region-support labels counted token occurrences inside geometrically selected regions. They could credit reordered content and leave repeated-token overclaims unknown. Keep those labels under their original target; do not pool them with `pulse_aligned_native_word_agreement`. Neither method removes errors in the supplied references.
