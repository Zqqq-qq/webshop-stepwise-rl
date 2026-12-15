"""Render the report Markdown to printable HTML without lossy text substitutions.

Requires markdown-it-py. Print with print_report_preview.cjs and a local Chromium.
"""
import argparse
import hashlib
import html
from pathlib import Path
import re


CSS = """
@font-face {
  font-family: 'Report Han';
  src: local('Arial Unicode MS'), local('Microsoft YaHei'), local('Noto Sans CJK SC');
  unicode-range: U+4E00-9FFF;
}
@page { size: A4; margin: 18mm 16mm 19mm; }
* { box-sizing: border-box; }
body { margin: 0; color: #18283b; font: 9.6pt/1.43 'Report Han', 'Segoe UI', 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif; }
h1,h2,h3,h4 { color: #173d69; line-height: 1.22; break-after: avoid; page-break-after: avoid; }
h1 { font-size: 24pt; overflow-wrap: anywhere; }
h2 { font-size: 14pt; margin: 16pt 0 7pt; }
h3 { font-size: 11pt; margin: 12pt 0 6pt; }
h4 { font-size: 10pt; margin: 10pt 0 5pt; }
p { margin: 0 0 7pt; orphans: 3; widows: 3; }
.equation { text-align: center; font-size: 11pt; break-inside: avoid; }
.prose { text-align: justify; text-align-last: start; hyphens: manual; }
a { color: #185b9a; text-decoration: underline; overflow-wrap: anywhere; }
code { font-family: Consolas, 'Noto Sans Mono', monospace; font-size: 8.3pt; overflow-wrap: anywhere; }
pre { background: #f0f4f8; padding: 8pt; border-left: 2pt solid #416d9d; white-space: pre-wrap; overflow-wrap: anywhere; break-inside: avoid; }
pre code { white-space: pre-wrap; word-break: break-all; }
blockquote { margin: 7pt 0; padding: 7pt 10pt; background: #eef4fb; border-left: 2pt solid #4979aa; }
blockquote p:last-child { margin-bottom: 0; }
ul,ol { padding-left: 16pt; margin: 4pt 0 9pt; }
li { margin-bottom: 4pt; orphans: 2; widows: 2; }
table { width: 100%; border-collapse: collapse; table-layout: fixed; margin: 5pt 0 10pt; font-size: 8pt; line-height: 1.36; }
thead { display: table-header-group; }
tr { break-inside: avoid; page-break-inside: avoid; }
th,td { text-align: left; padding: 5pt; border-bottom: 0.5pt solid #cdd7e1; vertical-align: top; overflow-wrap: anywhere; word-break: normal; }
th { background: #e0ebf6; color: #173d69; font-weight: 700; }
tbody tr:nth-child(even) { background: #f5f8fc; }
.table-block { break-inside: avoid; page-break-inside: avoid; margin-top: 7pt; }
.table-block>p { font-weight: 600; font-size: 9pt; margin-bottom: 3pt; break-after: avoid; }
.cover { min-height: 250mm; break-after: page; page-break-after: always; padding-top: 25mm; }
.cover .eyebrow { color: #265b94; font-size: 10pt; font-weight: 700; letter-spacing: 0.6pt; margin-bottom: 18mm; }
.cover h1 { font-size: 28pt; max-width: 165mm; margin: 0 0 15mm; }
.cover .badge { margin-top: 15mm; padding: 10pt 12pt; background: #edf3fa; border-left: 3pt solid #245d95; }
.cover .meta { margin-top: 18mm; font-size: 8.2pt; overflow-wrap: anywhere; color: #44576b; }
.source-note { font-size: 8pt; color: #44576b; }
hr { border: 0; border-top: 0.5pt solid #ccd7e1; margin: 12pt 0; }
"""


def build(markdown, revision, source_path):
    from markdown_it import MarkdownIt

    title = next(line[2:] for line in markdown.splitlines() if line.startswith('# '))
    body = MarkdownIt('commonmark', {'html': False}).enable('table').render(markdown)
    # The cover already contains the full title. Keep all subsequent manuscript content.
    body, removed = re.subn(r'^<h1>.*?</h1>\s*', '', body, count=1, flags=re.S)
    if removed != 1:
        raise ValueError('Expected one leading report title')
    body = re.sub(r'(<p>(?:<em>)?Table \d+\..*?</p>)\s*(<table>.*?</table>)',
                  r'<div class="table-block">\1\2</div>', body, flags=re.S)
    # Keep the front matter, captions, tables and bibliography independently aligned.
    body = re.sub(r'(<h2>Abstract</h2>.*?)(?=<h2>Contribution Statement</h2>|<h2>References</h2>|\Z)',
                  lambda m: re.sub(r'(?m)^<p>(?!<strong>r_)', '<p class="prose">', m[1]),
                  body, flags=re.S)
    body = body.replace('<p class="prose"><strong>r(', '<p class="equation"><strong>r(')
    checked = len(re.findall(r'^- \[x\]', markdown, re.M))
    unchecked = len(re.findall(r'^- \[ \]', markdown, re.M))
    digest = hashlib.sha256(markdown.encode()).hexdigest()
    base = 'https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/' + revision + '/reports/'
    cover = f"""<section class="cover">
      <p class="eyebrow">THE UNIVERSITY OF HONG KONG · COMP7608A · TEAM 32</p>
      <h1>{html.escape(title)}</h1>
      <p>Evidence-audited interactive agent study</p>
      <p>Zhang Qing / Liu Yuxiao / Lin Haoxiang<br>Qiu Yaxuan / Gu Junwei</p>
      <div class="badge"><strong>REVIEW PREVIEW</strong>
      <p>Prepared for visual review. Not an official-format submission or a Moodle submission receipt.
      See the separate delivery checklist for submission status.</p></div>
      <div class="meta">Source: {html.escape(source_path)}<br>Baseline revision: {html.escape(revision)}<br>
      Manuscript SHA-256: {digest}</div>
    </section>"""
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<base href="' + html.escape(base, quote=True) + '"><title>' + html.escape(title) +
            '</title><style>' + CSS + '</style></head><body>' + cover + f'<main data-checked="{checked}" data-unchecked="{unchecked}">' + body + '</main></body></html>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markdown', type=Path, required=True)
    parser.add_argument('--html', type=Path, required=True)
    parser.add_argument('--source-revision', required=True)
    args = parser.parse_args()
    text = args.markdown.read_text(encoding='utf-8')
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(build(text, args.source_revision, 'reports/final-report-english-draft.md'),
                         encoding='utf-8', newline='\n')
    print(args.html.resolve())


if __name__ == '__main__':
    main()
