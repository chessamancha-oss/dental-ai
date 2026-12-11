"""Build a local side-by-side viewer and contact sheet for one completed run."""
from pathlib import Path
from html import escape
import json, os, sys
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1]).resolve()
data = json.loads((run / 'predictions.json').read_text())
manifest = json.loads((ROOT / 'docs/demo_manifest.json').read_text())
references = {c['case_id']: c for c in manifest['cases']}
def relative(p):
    return escape(os.path.relpath(p, run), quote=True)
rows = []
tile_w, tile_h = 600, 500
sheet = Image.new('RGB', (tile_w * 3, 110 + len(data['records']) * (tile_h + 48)), '#101820')
draw = ImageDraw.Draw(sheet)
font_path = '/System/Library/Fonts/Supplemental/Arial.ttf'
font = ImageFont.truetype(font_path, 22) if Path(font_path).exists() else ImageFont.load_default()
small = ImageFont.truetype(font_path, 17) if Path(font_path).exists() else ImageFont.load_default()
draw.text((18, 12), 'DENTAL AI v4.1 | Research demonstration', font=font, fill='white')
for col, label in enumerate(['INPUT | original', 'ACTUAL | E0 expert reference', 'OUTPUT | AI suspicions']):
    draw.text((col * tile_w + 18, 68), label, font=font, fill='#8ed1fc')
for i, record in enumerate(data['records']):
    name = Path(record['input']).name
    ref = references[name]
    images = [ROOT/'inputs'/name, ROOT/'actual'/name, Path(record['output'])]
    # Resolve from filename too so the viewer can be regenerated after moving the package.
    images[2] = run / images[2].name
    count = record['highlight_count']
    caption = f'{name} | E0 boxes: {ref["reference_box_count"]} | AI highlights: {count} | threshold: {record["threshold"]:.2f}'
    y = 110 + i * (tile_h + 48)
    draw.text((18, y + 7), caption, font=small, fill='white')
    cells = []
    for j, path in enumerate(images):
        with Image.open(path) as source:
            thumb = ImageOps.contain(source.convert('RGB'), (tile_w-16, tile_h-16))
        sheet.paste(thumb, (j*tile_w+(tile_w-thumb.width)//2, y+44+(tile_h-thumb.height)//2))
        cells.append(f'<td><a href="{relative(path)}"><img src="{relative(path)}" alt="{escape(name)}"></a></td>')
    rows.append(f'<tr><th colspan="3">{escape(caption)}</th></tr><tr>{"".join(cells)}</tr>')
sheet.save(run/'comparison.png')
html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dental AI v4.1 comparison</title><style>body{font-family:system-ui;background:#101820;color:#fff;margin:24px}table{width:100%;table-layout:fixed;border-collapse:collapse}td{vertical-align:top;padding:6px;border:1px solid #334455}img{width:100%;height:auto}th{text-align:left;padding:14px 6px;color:#8ed1fc}p{max-width:1000px;line-height:1.5}a{color:#8ed1fc}</style>
<h1>Dental AI v4.1</h1><p>Original images, saved E0 expert reference annotations (blue), and freshly generated AI suspicions (red). Research only; not a diagnosis. E0 is a reference reader, not adjudicated truth. The display shows at most three AI regions per image, while the reference image shows every E0 box. These five previously viewed cases are discussion examples, not a new test cohort.</p>
<p>Source: Jan Kybic, Antonín Tichý and Lukáš Kunt, <i>Dental caries in bitewing radiographs</i>, Version 1, Mendeley Data, DOI 10.17632/4fbdxs7s7w.1, CC BY-NC 3.0. Reference overlays and AI overlays are modifications for this research demonstration.</p>
<table><thead><tr><th>inputs — original</th><th>actual — E0 reference</th><th>output — v4.1 predictions</th></tr></thead><tbody>'''+''.join(rows)+'</tbody></table></html>'
(run/'comparison.html').write_text(html)
# A relative pointer keeps the newest successful run discoverable after moving the folder.
(ROOT/'output/LATEST.txt').write_text(run.name+'\n')
print('Comparison viewer:', run/'comparison.html')
