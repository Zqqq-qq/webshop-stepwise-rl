"""Check exported report text, Unicode, links, glyph bounds and checklist states."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urljoin


def normalize(text):
    # PDF extraction may return compatibility forms such as the fi ligature.
    text = unicodedata.normalize('NFKC', text)
    return re.sub(r'\s+', '', text).replace('\u00ad', '').replace('\u200b', '')


def main():
    import pdfplumber
    from pypdf import PdfReader
    from markdown_it import MarkdownIt

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pdf', 'markdown', 'output', 'source-revision'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    pdf_path, source_path = Path(args.pdf), Path(args.markdown)
    markdown = source_path.read_text(encoding='utf-8')
    tokens = MarkdownIt('commonmark', {'html': False}).enable('table').parse(markdown)
    expected_blocks, links = [], []
    for token in tokens:
        if token.type == 'fence':
            expected_blocks.append(token.content)
        elif token.type == 'inline':
            text = ''
            for child in token.children or []:
                if child.type in ('text', 'code_inline'):
                    text += child.content
                elif child.type in ('softbreak', 'hardbreak'):
                    text += ' '
                elif child.type == 'link_open':
                    links.append(child.attrGet('href'))
            if text.strip():
                expected_blocks.append(text)
    pages, outside, body = [], [], []
    with pdfplumber.open(pdf_path) as document:
        for index, page in enumerate(document.pages, 1):
            out = [c for c in page.chars if c['x0'] < -0.2 or c['x1'] > page.width + 0.2 or
                   c['top'] < -0.2 or c['bottom'] > page.height + 0.2]
            outside.extend((index, c['text']) for c in out)
            body.append(page.crop((0, 40, page.width, page.height - 40)).extract_text(layout=False) or '')
            pages.append(dict(page=index, characters=len(page.chars), outside_characters=len(out)))
    text = '\n'.join(body)
    normalized = normalize(text)
    # The report title appears on the cover, rather than duplicated in the body.
    reader = PdfReader(pdf_path)
    # Chromium paints each table cell as a block. Coordinate-based extraction can
    # interleave lines from neighboring cells, so also check PDF painting order.
    painting_order = normalize('\n'.join(page.extract_text() or '' for page in reader.pages))
    missing = [s for s in expected_blocks if normalize(s) not in normalized and
               normalize(s) not in painting_order]
    destinations = set()
    annotations = 0
    for page in reader.pages:
        for reference in page.get('/Annots', []):
            annotation = reference.get_object()
            if annotation.get('/Subtype') == '/Link':
                annotations += 1
                action = annotation.get('/A', {})
                if '/URI' in action:
                    destinations.add(str(action['/URI']))
    base = 'https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/' + args.source_revision + '/reports/'
    expected_links = {urljoin(base, href) for href in links}
    missing_links = sorted(expected_links - destinations)
    checked, unchecked = len(re.findall(r'^- \[x\]', markdown, re.M)), len(re.findall(r'^- \[ \]', markdown, re.M))
    result = dict(pdf_sha256=hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
                  markdown_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                  source_baseline=args.source_revision, pages=len(pages), page_checks=pages,
                  source_visible_blocks=len(expected_blocks), missing_source_blocks=missing,
                  link_annotations=annotations, unique_link_destinations=len(destinations),
                  expected_unique_destinations=len(expected_links), missing_link_destinations=missing_links,
                  source_checked=checked, pdf_checked=text.count('[x]'),
                  source_unchecked=unchecked, pdf_unchecked=text.count('[ ]'),
                  cjk_name_preserved='仇雅萱' in text,
                  replacement_glyphs=text.count('\ufffd'), outside_characters=outside,
                  status='Revised review preview; visual inspection and course acceptance are separate')
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'page_checks'}, ensure_ascii=False, indent=2))
    if missing or missing_links or outside or result['pdf_checked'] != checked or result['pdf_unchecked'] != unchecked or not result['cjk_name_preserved'] or result['replacement_glyphs']:
        raise SystemExit('PDF export validation failed; inspect the machine report')


if __name__ == '__main__':
    main()
