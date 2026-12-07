# PR65 revised PDF export: review version 2

2026-12-06, Qiu. Continues [the complete original PDF review](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#pullrequestreview-6211134245). Baseline manuscript: `e3defb4c3faa824a04e8e2b579208fa88935350a`. The only manuscript prose addition pins the archived-evidence replay commands to the complete `4dd1f19` audit checkout, as How requested. No experiment number, model result, author confirmation or checklist status was changed.

The revised HTML/PDF is a **Review Preview**, not an official-format submission. It retains pending member confirmations, course/tool-disclosure checks and the explicit absence of a Moodle submission receipt. The original preview is preserved as a separate historical file.

## Repairs and acceptance

- Replaced the lossy text-only exporter with Markdown-it HTML and local headless Chromium printing. No network assets are fetched during rendering. Relative report links resolve to the baseline report directory on GitHub; full evidence URLs remain intact.
- The cover title wraps naturally and is not duplicated as an overflowing body heading.
- All eight captioned research tables stay together, with row splitting disabled. Auxiliary tables have repeated headers when spanning pages. The old split five-policy table is complete on revised physical page7; the long identity/hash table continues from page12 to13 with its header repeated.
- Heading keep-with-next prevents the original isolated chapter/section headings. Markdown headings, code blocks, emphasis, formulas and links are parsed instead of leaking markup into the PDF.
- Embedded Unicode TrueType subsets preserve Chinese names, down arrows, mathematical symbols and punctuation. The user-confirmed name **仇雅萱** was checked both in the rendered contribution table (page11) and in extracted text. No replacement glyph occurs.
- Checklist text preserves the source's three `[x]` and five `[ ]` entries; the old exporter had incorrectly unchecked everything.
- All14 new physical pages were rendered with Poppler at a 1,500-pixel long edge and visually inspected, including every table, contribution row, reference, hash and replay command.

## Machine checks

The generated PDF has14 A4 pages, SHA-256 `0457ebef257c7552446de885a7a1e156490df2c5df1210f22103bb79f35ef726`, and source Markdown SHA-256 `7f84224fa2df428f677045283f4356419830724898a74dfa43a9a7840169ae39`.

[Validation record](WebShop_Team32_Final_Report_Review_Preview_V2_20261206.validation.json): all337 visible source blocks found (using both geometric and paint-order extraction for wrapped table cells); zero missing blocks; zero characters beyond page bounds; zero replacement glyphs;70 clickable link annotations covering all32 unique source destinations; Chinese name preserved;3 checked/5 unchecked states match. All fonts reported by `pdffonts` are embedded, subsetted Unicode TrueType faces. The 64 source link occurrences may wrap into multiple clickable annotations; destination completeness is checked separately from annotation count.

These are export fidelity checks. They do not independently reopen every cited web page, certify bibliography authenticity or determine the official course page/word limit. No scientific inference or GPU experiment was repeated to repair layout. The existing statistical evidence remains applicable.

## Reproduction

Optional export dependencies: Python `markdown-it-py`, `pypdf`, `pdfplumber`; Node.js, Playwright and local Chromium/Edge. Rendering used the bundled desktop runtime and installed Segoe UI / Microsoft YaHei / Consolas fonts. Other platforms/fonts can paginate differently and must repeat visual verification.

```powershell
python scripts/render_report_preview.py --markdown reports/final-report-english-draft.md --html output/pdf/review.html --source-revision e3defb4c3faa824a04e8e2b579208fa88935350a
node scripts/print_report_preview.cjs output/pdf/review.html output/pdf/review-v2.pdf PATH_TO_PLAYWRIGHT_MODULE PATH_TO_CHROMIUM_EXECUTABLE
python scripts/check_report_preview.py --pdf output/pdf/review-v2.pdf --markdown reports/final-report-english-draft.md --source-revision e3defb4c3faa824a04e8e2b579208fa88935350a --output output/pdf/validation.json
```

The HTML is editable and self-contained except for system fonts. The scripts validate expected table/caption/checklist structure before printing and independently check resulting PDF text/links/bounds. Byte-for-byte PDF reproduction is not promised because Chromium records timestamps and local font versions.

The PDF, HTML and provenance are to be published together on PR65, retaining the original preview. Remaining human contribution sign-offs, official export requirements, AI/tool declaration and actual course submission remain with the report owners; this repaired review copy is not a submission authorization.
