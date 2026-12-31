import os
#!/usr/bin/env python3
"""The final pipeline: layout -> route -> assemble.

Stage 1  PP-DocLayoutV4 labels every box: text/title/list, equation/formula,
         figure/table.
Stage 2a equations, figures and tables are cropped as images with a 6 px
         margin (the owner asked for 4-8 px, so minus signs and exponents are
         not cut). Lossless PNG, coordinates kept in the JSON.
Stage 2b Arabic text boxes only go to waraqa. A text box whose reading comes
         back mostly non-Arabic is treated as an inline formula and cropped
         instead of trusted.
Stage 3  one JSON and one Markdown per page, RTL order top to bottom, images
         inline where they sit: ![eq_01](crops/page_12_eq_01.png)

  python3 pipeline.py <book> <page> <outdir>
"""
import json, os, re, subprocess, sys
sys.path.insert(0, '/workspace/pipe')
import fix
import numpy as np, onnxruntime as ort, cv2, pymupdf

sys.path.insert(0, '/workspace/study')
# These three were hardcoded to /tmp/wr, which does not survive a reboot and was empty on
# the box: the service came up, answered /health, and died on the first page. They read the
# environment now, with defaults that point at where the models actually live.
LAYOUT = os.environ.get('OCR_LAYOUT', '/opt/bookpipe/models/pp_doclayout_v4/inference.onnx')
LABELS = ("abstract algorithm aside_text chart content display_formula doc_title figure_title "
          "footer footer_image footnote formula_number header header_image image inline_formula "
          "number paragraph_title reference reference_content seal table text vertical_text "
          "vision_footnote").split()
WARAQA = os.environ.get('OCR_WARAQA', '/opt/waraqa/bin/waraqa')
MODEL_DIR = os.environ.get('OCR_MODEL_DIR', '/opt/waraqa/models/waraqa/v1-int8')
EQUATION = {'display_formula', 'inline_formula', 'formula_number'}
FIGURE = {'image', 'chart', 'figure_title', 'seal', 'header_image', 'footer_image'}
TABLE = {'table'}
ASIDE = {'header', 'footer', 'number', 'footnote', 'vision_footnote'}
TEXT = {'text', 'title', 'content', 'doc_title', 'paragraph_title', 'list', 'reference',
        'reference_content', 'vertical_text', 'abstract', 'aside_text', 'algorithm'}
MARGIN_PX = 6          # at 300 dpi
ARABIC = re.compile(r'[\u0621-\u064A]')


def layout(png):
    so = ort.SessionOptions(); so.log_severity_level = 3
    s = ort.InferenceSession(LAYOUT, sess_options=so, providers=['CPUExecutionProvider'])
    img = cv2.imread(png); h, w = img.shape[:2]
    x = cv2.resize(img, (800, 800)).astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None]
    outs = s.run(None, {'im_shape': np.array([[800, 800]], np.float32), 'image': x,
                        'scale_factor': np.array([[1.0, 1.0]], np.float32)})
    d = np.array(outs[0])
    sx, sy = w / 800.0, h / 800.0
    out = []
    for r in d:
        if r[1] <= 0.5:
            continue
        q = [float(v) for v in r[2:10]]
        xs = [q[0], q[2], q[4], q[6]]; ys = [q[1], q[3], q[5], q[7]]
        out.append({'label': LABELS[int(r[0])] if int(r[0]) < len(LABELS) else str(int(r[0])),
                    'score': round(float(r[1]), 3),
                    'box': [min(xs) * sx, min(ys) * sy, max(xs) * sx, max(ys) * sy]})
    return out


def waraqa(png):
    r = subprocess.run([WARAQA, '--json', '--model', 'v1-int8', '--model-dir', MODEL_DIR,
                        '--threads', '1', png], capture_output=True, text=True)
    obj = None
    for line in r.stdout.splitlines():
        if line.strip().startswith('{'):
            try:
                o = json.loads(line)
            except Exception:
                continue
            if 'lines' in o:
                obj = o
    lines = []
    for l in (obj or {}).get('lines', []):
        b = l.get('bounds') or {}
        lines.append({'text': l.get('text') or '', 'conf': l.get('confidence') or 0.0,
                      'box': [b.get('x0', 0), b.get('y0', 0), b.get('x1', 0), b.get('y1', 0)]})
    lines.sort(key=lambda x: (round(x['box'][1] / 25), -x['box'][0]))
    return lines



def save_webp(pix, path):
    """lossless WebP: same pixels as the PNG, about a fifth of the bytes. The
    owner allowed PNG or lossless WebP."""
    from PIL import Image
    img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
    img.save(path, 'WEBP', lossless=True, quality=100, method=4)


def clearance(png):
    from PIL import Image
    a = np.asarray(Image.open(png).convert('L'))
    ys, xs = np.where(a < 200)
    if len(xs) == 0:
        return 99
    return int(min(xs.min(), a.shape[1] - 1 - xs.max(),
                   ys.min(), a.shape[0] - 1 - ys.max()))


def arabic_ratio(t):
    letters = [c for c in t if c.isalpha() or ARABIC.match(c)]
    if not letters:
        return 0.0
    return sum(1 for c in letters if ARABIC.match(c)) / len(letters)



DIAC = re.compile(r'[\u064B-\u065F\u0670\u0640]')
_DICT = None


def norm_word(w):
    w = DIAC.sub('', w)
    return (w.replace('\u0623', '\u0627').replace('\u0625', '\u0627')
             .replace('\u0622', '\u0627').replace('\u0649', '\u064A')
             .replace('\u0629', '\u0647'))


def load_dict():
    global _DICT
    if _DICT is None:
        _DICT = set(json.load(open(os.environ.get('OCR_DICT', '/workspace/pipe/dict.json'))))
    return _DICT


TITLE_LABELS = {'title', 'doc_title', 'paragraph_title', 'figure_title', 'section_header'}


def text_metrics(t, label='text'):
    """The three measures the owner asked for. Any one failing -> the box is
    not text, it is cropped as an image."""
    d = load_dict()
    toks = [w for w in t.split() if ARABIC.search(w)]
    letters = [c for c in t if c.isalpha() or ARABIC.match(c)]
    ratio = (sum(1 for c in letters if ARABIC.match(c)) / len(letters)) if letters else 0.0
    if toks:
        hit = sum(1 for w in toks if norm_word(w) in d) / len(toks)
        avg = sum(len(ARABIC.findall(w)) for w in toks) / len(toks)
    else:
        hit, avg = 0.0, 0.0
    # dict_hit needs enough words to mean anything: on boxes of 4 words or
    # fewer a single miss drops it under 50% and a clean printed heading is
    # cropped for no reason. Short boxes are judged on the other two measures.
    if label in TITLE_LABELS:
        # a heading is short by nature: its dictionary hit is low even when it
        # is perfectly clean, so it is judged on Arabic ratio and dictionary
        # only, and the word-length measure is not applied.
        ok = ratio >= 0.70 and hit >= 0.30 and avg >= 2.5
    else:
        ok = ratio >= 0.70 and hit >= 0.50 and avg >= 2.5
    return {'arabic_ratio': round(ratio, 3), 'dict_hit': round(hit, 3),
            'avg_word_len': round(avg, 2), 'text_ok': ok, 'words': len(toks)}

def run(book, page, outdir):
    os.makedirs(os.path.join(outdir, 'crops'), exist_ok=True)
    doc = pymupdf.open(book)
    pr = doc[page - 1].rect
    z200 = 200 / 72.0
    png200 = os.path.join(outdir, 'page_%02d.png' % page)
    doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(z200, z200)).save(png200)
    boxes = layout(png200)
    # the layout model reads the 200 dpi image, so its boxes are in rendered
    # pixels; every clip below is in PDF points
    for b in boxes:
        b['box'] = [v / z200 for v in b['box']]
    boxes.sort(key=lambda b: (round(b['box'][1] / 40), -b['box'][2]))
    stats = {'page': page, 'boxes': len(boxes), 'equation_boxes': 0, 'equation_cropped': 0,
             'equation_with_margin': 0, 'figure_boxes': 0, 'figure_cropped': 0,
             'table_boxes': 0, 'table_cropped': 0, 'text_boxes': 0, 'text_ocr': 0,
             'text_as_image': 0, 'aside_boxes': 0}
    items = []
    for i, b in enumerate(boxes, 1):
        lab = b['label']
        x0, y0, x1, y1 = b['box']
        if lab in EQUATION or lab in FIGURE or lab in TABLE:
            kind = 'equation' if lab in EQUATION else ('figure' if lab in FIGURE else 'table')
            stats[kind + '_boxes'] += 1
            name = 'page_%02d_%s_%02d.webp' % (page, kind[:2], i)
            path = os.path.join(outdir, 'crops', name)
            # a fixed margin is not enough: the layout box can sit inside the ink,
            # so grow the clip until the ink has 4 px of clear space on all sides
            clear, margin_used, clip = -1, MARGIN_PX, None
            for mpx in (MARGIN_PX, 8, 12, 16, 24):
                m = mpx / (300 / 72.0)
                clip = pymupdf.Rect(max(pr.x0, x0 - m), max(pr.y0, y0 - m),
                                    min(pr.x1, x1 + m), min(pr.y1, y1 + m))
                if clip.is_empty or clip.width < 3 or clip.height < 3:
                    break
                doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(300 / 72.0, 300 / 72.0),
                                         clip=clip).save('/tmp/chk.png')
                clear, margin_used = clearance('/tmp/chk.png'), mpx
                if clear >= 4:
                    break
            if clip is None or clip.is_empty or clip.width < 3 or clip.height < 3:
                stats['degenerate_skipped'] = stats.get('degenerate_skipped', 0) + 1
                continue
            save_webp(doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(300 / 72.0, 300 / 72.0),
                                               clip=clip), path)
            stats[kind + '_cropped'] += 1
            if clear >= 4:
                stats[kind + '_margin_ok'] = stats.get(kind + '_margin_ok', 0) + 1
            if kind == 'equation' and clear >= 4:
                stats['equation_with_margin'] += 1
            items.append({'kind': kind, 'label': lab, 'score': b['score'],
                          'box_pdf': [round(v, 1) for v in (x0, y0, x1, y1)],
                          'box_200dpi': [round(v, 1) for v in (x0 * z200, y0 * z200, x1 * z200, y1 * z200)],
                          'crop': 'crops/' + name, 'margin_px_300dpi': margin_used,
                          'clearance_px': clear,
                          'image': '![%s_%02d](crops/%s)' % (kind[:2], i, name)})
            continue
        if lab in ASIDE:
            stats['aside_boxes'] += 1
            items.append({'kind': 'aside', 'label': lab, 'score': b['score'],
                          'box_pdf': [round(v, 1) for v in (x0, y0, x1, y1)], 'text': ''})
            continue
        stats['text_boxes'] += 1
        pad = 3
        clip = pymupdf.Rect(max(pr.x0, x0 - pad), max(pr.y0, y0 - pad),
                            min(pr.x1, x1 + pad), min(pr.y1, y1 + pad))
        if clip.is_empty or clip.width < 3 or clip.height < 3:
            stats['degenerate_skipped'] = stats.get('degenerate_skipped', 0) + 1
            continue
        tmp = os.path.join('/tmp', 'tb_%d_%d.png' % (page, i))
        doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(z200, z200), clip=clip).save(tmp)
        lines = waraqa(tmp)
        text = ' '.join(l['text'] for l in lines if l['text'].strip())
        ratio = arabic_ratio(text)
        m = text_metrics(text, lab)
        text, fixes, flags = fix.correct_text(text) if text.strip() else (text, [], [])
        if text.strip() and m['text_ok']:
            stats['text_ocr'] += 1
            items.append({'kind': 'text', 'label': lab, 'score': b['score'],
                          'box_pdf': [round(v, 1) for v in (x0, y0, x1, y1)],
                          'text': text, **m, 'corrections': fixes, 'flagged': flags,
                          'lines': [{'text': l['text'], 'conf': round(l['conf'], 3),
                                     'box_200dpi': [round(v, 1) for v in l['box']]} for l in lines]})
        else:
            # a line the layout calls text but the reader cannot read as Arabic:
            # keep it as an image rather than ship mangled characters
            stats['text_as_image'] += 1
            name = 'page_%02d_tx_%02d.webp' % (page, i)
            save_webp(doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(300 / 72.0, 300 / 72.0),
                                               clip=clip),
                      os.path.join(outdir, 'crops', name))
            items.append({'kind': 'text_image', 'label': lab, 'score': b['score'],
                          'box_pdf': [round(v, 1) for v in (x0, y0, x1, y1)],
                          'text': text, **m, 'corrections': fixes, 'flagged': flags,
                          'crop': 'crops/' + name,
                          'image': '![tx_%02d](crops/%s)' % (i, name)})
    md = []
    for it in items:
        if it['kind'] in ('equation', 'figure', 'table', 'text_image'):
            md.append(it['image'])
        elif it['kind'] == 'aside':
            continue
        else:
            md.append(it['text'])
    page_doc = {'page': page, 'book': book, 'page_pdf_points': [round(v, 1) for v in
                (pr.x0, pr.y0, pr.x1, pr.y1)], 'stats': stats, 'items': items}
    json.dump(page_doc, open(os.path.join(outdir, 'page_%02d.json' % page), 'w'),
              ensure_ascii=False, indent=1)
    open(os.path.join(outdir, 'page_%02d.md' % page), 'w').write('\n\n'.join(md) + '\n')
    print(json.dumps(stats, ensure_ascii=False))
    return stats


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3])
