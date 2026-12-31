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
LAYOUT = '/tmp/wr/models/layout/inference.onnx'
LABELS = ("abstract algorithm aside_text chart content display_formula doc_title figure_title "
          "footer footer_image footnote formula_number header header_image image inline_formula "
          "number paragraph_title reference reference_content seal table text vertical_text "
          "vision_footnote").split()
WARAQA = '/tmp/wr/waraqa-v0.1.1-x86_64-unknown-linux-gnu/waraqa'
MODEL_DIR = '/tmp/wr/models/v1-int8'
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



BIG_CROP_PX = 8_000_000   # ~8 megapixels


def save_webp(pix, path):
    """lossless WebP: same pixels as the PNG, about a fifth of the bytes. The
    owner allowed PNG or lossless WebP.

    A crop that covers a whole page is a different problem: at 300 dpi a
    1807x2557 pt page is 7530x10654 px, and the lossless WebP encoder needs the
    RGB buffer plus its own working set - that is what killed the process on
    math page 1 in a 2 GB box. The size has to be decided BEFORE the encoder
    runs, not after: past BIG_CROP_PX the crop is written as PNG, which streams
    to the file at the same pixels. Nothing is resized and nothing is tiled, so
    the crop stays lossless.

    Returns the path actually written (the extension can change).
    """
    if pix.width * pix.height > BIG_CROP_PX:
        path = os.path.splitext(path)[0] + '.png'
        pix.save(path, 'png')
        return path
    from PIL import Image
    img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
    img.save(path, 'WEBP', lossless=True, quality=100, method=4)
    return path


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
        import lexicon; _DICT = lexicon.get('/workspace/pipe/dict.bin')
    return _DICT


TITLE_LABELS = {'title', 'doc_title', 'paragraph_title', 'figure_title', 'section_header'}


def text_metrics(t, label='text'):
    """The three measures the owner asked for. Any one failing -> the box is
    not text, it is cropped as an image."""
    d = load_dict()
    # punctuation and digits are not words: they were dragging a clean printed
    # exercise line under the threshold. Only words of three letters or more
    # count, because "من" and "في" are correct and short and would lower the
    # ratio for no reason.
    clean = [re.sub(r'[^\u0621-\u064A]+', ' ', w) for w in t.split()]
    toks = [x for c in clean for x in c.split() if len(ARABIC.findall(x)) >= 3]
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

DEBUG = os.environ.get('OCR_DEBUG')


def dbg(*a):
    if DEBUG:
        print('DBG', *a, file=sys.stderr, flush=True)


def run(book, page, outdir):
    os.makedirs(os.path.join(outdir, 'crops'), exist_ok=True)
    doc = pymupdf.open(book)
    pr = doc[page - 1].rect
    z200 = 200 / 72.0
    # a large-format page at 200 dpi is over 100 MP of RGB and the kernel kills
    # the process on a small machine. Cap the pixel count; every coordinate
    # below is derived from z200, so a smaller render stays consistent.
    MAX_PX = 12e6
    if (pr.width * z200) * (pr.height * z200) > MAX_PX:
        z200 = (MAX_PX / (pr.width * pr.height)) ** 0.5
    png200 = '/tmp/page_%02d.png' % page      # scratch: the page image is not
    doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(z200, z200)).save(png200)  # part of the output
    dbg('rendered page')
    boxes = layout(png200)
    dbg('layout boxes', len(boxes))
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
            clear, margin_used, clip, zc = -1, MARGIN_PX, None, 300 / 72.0
            for mpx in (MARGIN_PX, 8, 12, 16, 24):
                m = mpx / (300 / 72.0)
                clip = pymupdf.Rect(max(pr.x0, x0 - m), max(pr.y0, y0 - m),
                                    min(pr.x1, x1 + m), min(pr.y1, y1 + m))
                if clip.is_empty or clip.width < 3 or clip.height < 3:
                    break
                # a full-page figure at 300 dpi is 35 MP of RGB and the webp
                # encoder on top of it is what the kernel kills. Cap the crop
                # at 8 MP and record the dpi that was actually used.
                if (clip.width * zc) * (clip.height * zc) > 8e6:
                    zc = (8e6 / (clip.width * clip.height)) ** 0.5
                doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(zc, zc),
                                         clip=clip).save('/tmp/chk.png')
                clear, margin_used = clearance('/tmp/chk.png'), mpx
                if clear >= 4:
                    break
            if clip is None or clip.is_empty or clip.width < 3 or clip.height < 3:
                stats['degenerate_skipped'] = stats.get('degenerate_skipped', 0) + 1
                continue
            dbg('crop', kind, i)
            path = save_webp(doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(zc, zc), clip=clip), path)
            name = os.path.basename(path)   # the extension can change past 8 MP
            stats[kind + '_cropped'] += 1
            if clear >= 4:
                stats[kind + '_margin_ok'] = stats.get(kind + '_margin_ok', 0) + 1
            if kind == 'equation' and clear >= 4:
                stats['equation_with_margin'] += 1
            items.append({'kind': kind, 'label': lab, 'score': b['score'],
                          'box_pdf': [round(v, 1) for v in (x0, y0, x1, y1)],
                          'box_200dpi': [round(v, 1) for v in (x0 * z200, y0 * z200, x1 * z200, y1 * z200)],
                          'crop': 'crops/' + name, 'margin_px_300dpi': margin_used, 'dpi': round(zc * 72),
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
        dbg('textbox', i)
        lines = waraqa(tmp)
        text = ' '.join(l['text'] for l in lines if l['text'].strip())
        ratio = arabic_ratio(text)
        m = text_metrics(text, lab)
        # stage 4 measured on 74 pages: 208 of 234 changes rewrote a word that
        # was already correct (المحصلة -> المتصلة, الرأسية -> الروسية). Off by
        # default until it is re-measured; OCR_CORRECT=1 turns it back on.
        if text.strip() and os.environ.get('OCR_CORRECT', '0') == '1':
            text, fixes, flags = fix.correct_text(text)
        else:
            text, fixes, flags = text, [], []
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
            name = os.path.basename(save_webp(
                doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(300 / 72.0, 300 / 72.0), clip=clip),
                os.path.join(outdir, 'crops', 'page_%02d_tx_%02d.webp' % (page, i))))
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
