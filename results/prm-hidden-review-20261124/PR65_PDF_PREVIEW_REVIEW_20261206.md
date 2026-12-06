# PR65 PDF preview: complete visual review

2026-12-06, Qiu. Reviewed the PDF introduced in `e3defb4c3faa824a04e8e2b579208fa88935350a`, following [Leo's page-review request](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#issuecomment-7458448150).

File: `reports/WebShop_Team32_Final_Report_Review_Preview_20261206.pdf`, SHA-256 `3401f793c26f478a1202246b38fb6ec4df343a619f3d97a454eeefcc756f5c99`, 107,102 bytes, A4, 16 physical pages. Source English Markdown SHA-256: `c7477a995f2e806afcaf1441a19a354db256d410585f2da702adbf3493342fc0`.

Rendered all 16 pages with Poppler at a 1,400-pixel long edge and inspected every page image. Also extracted text, character boxes, font information and link annotations using Poppler, pdfplumber and pypdf. All page numbers below are **physical PDF pages including the cover**; body footers are one lower (`Page1/15` is physical page2).

Conclusion: the preview is readable for most body content and retains the main audited statistics, but **does not pass layout/export acceptance for submission**. The preview label should remain. This review does not change the existing saved-result statistical approvals or certify course formatting.

## Findings for the report owner

| Priority | PDF pages | Observed issue | Required revision before final export |
| --- | --- | --- | --- |
| P2 | 2 (body1) | The repeated report title is drawn on one line past the right page edge. Character boxes place9 title characters (`hop Agent`) outside the A4 width; the image visibly truncates the title. | Wrap the title within the text width, reduce its style, or omit the duplicated body title after the cover. Check both image and glyph bounds. |
| P2 | 15 (body14), AppendixC | The first three source checklist items are `[x]` (horizon audit, six-step statistics and Jun's model acceptance), but the PDF paints all three as `[ ]`. Source has3 checked entries, PDF has0. This reverses the documented completion state. | Preserve checked and unchecked states explicitly, using Unicode-capable fonts or textual `[x]`/`[ ]`. Compare the exported state against Markdown. |
| P2 | 8-9 (body7-8), Table3 | Header and B1 row remain at the bottom of page8; the other four policy rows start page9 without a repeated header, table label or continuation marker. | Keep the short table together or repeat its header and a continuation label. Keep caption/header with sufficient rows. |
| P3 | 5,6,9 | Headings `5. Experimental Design`, `5.5 Matched six-step reward comparison`, and `6.6 Supplementary...` sit at page bottoms while all associated body text starts on the next page. | Apply keep-with-next to headings and the following paragraph/table. |
| P2 for final export | 3,8,13,15; throughout source citations | The preview shows literal Markdown (`[Proposal](proposal-submission.md)`, `#### Archived-evidence replay commands`), question-mark substitutions (MSE down arrows on page8), and duplicated romanized names replacing Chinese names on page13. It contains zero clickable link annotations; most inline evidence links lose their destinations. This matches the author's disclosed fallback limitations but still prevents final-format acceptance. | Export from a real Markdown/HTML/DOCX renderer with embedded Unicode fonts. Preserve code blocks, heading levels, Chinese identity text if retained, math symbols and reference/evidence links. For relative repository links, resolve to usable destinations. |

These are export/layout issues, not claims that the Markdown's experiment numbers are wrong. The first three findings are directly observed beyond the preview limitations already disclosed by the author. Page16 is largely empty because only the remaining checklist entries continue there; this is optional pagination cleanup, not a missing-content finding. The cover/body page-count convention is consistent once its offset is stated and is not a defect.

## Page coverage

- 1: cover inspected; correctly labeled Review Preview, Qiu Yaxuan spelling intact.
- 2: title clipped; abstract statistics and development-set/test boundary retained.
- 3-4: introduction, related work, definitions and SFT identity readable; literal relative Markdown link on3; no newly identified scientific-numeric discrepancy.
- 5-6: methods and design readable; formulae are ASCII approximations; page-end orphan headings noted.
- 7: Table1 complete and readable; early policy counts/returns match the audited table.
- 8-9: Tables2-5 checked. Table3 has the pagination defect; main three-/six-step estimates, denominators and sign/zero-crossing interpretation match the existing audits.
- 10: supplementary Tables6-7 complete, counts54/39/56 and intervals retained, including historical baseline reuse, single seed and null historical token totals.
- 11: Table8 cases104/5604/4360 readable; rewards and attribute-selection caveats retained.
- 12: limitations and conclusion readable; the test200 boundary and conditional task-bootstrap interpretation remain.
- 13: contribution table readable apart from lossy CJK/separator substitution; citations[1]-[2] present. Remaining member confirmations are still described as pending, rather than signed for them.
- 14: references[3]-[7] and model/archive SHA table readable. The distinct Arm4 and terminal adapter/archive identities match the signed evidence; no clipped hash was found.
- 15-16: replay commands and final checklist present, with literal heading markup and the checked-state regression noted above. Placeholder evidence paths are clearly reproduction placeholders, not claims of newly executed GPU jobs.

The primary statistics remain three-step neural-minus-terminal +0.01870 with positive return interval, full-success interval touching0; six-step +0.01552 with interval crossing0 and56/160 for each arm. Supplementary horizon estimates retain their separate scope. No new training, test access or bibliography authenticity claim was made in this PDF review.

[Machine page checks](pr65-pdf-preview-inspection.json) include all16 pages, character-box bounds, checklist counts and annotation counts. The rendered page images are local intermediates, not committed source assets. Reported visual issues should be fixed by the report/export owner and the revised PDF re-rendered before a final visual sign-off.
