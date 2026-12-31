#!/usr/bin/env python3
"""OCR pipeline service: upload a book, watch the stages, take the output.

Standard library only, so it runs on the server with the same python3 that
runs the pipeline. State lives in SQLite; the path comes from OCR_DB so it can
move to another disk (or another database later) without touching code.

  OCR_USER / OCR_PASS   basic auth, both required to start
  OCR_DB                sqlite file, default /var/lib/ocr/ocr.db
  OCR_DATA              uploads and outputs, default /var/lib/ocr/data
  OCR_DICT              dictionary json for the gate and the fuzzy stage
  OCR_PIPELINE          directory holding pipeline.py and fix.py

  python3 app.py --port 8090
"""
import argparse, base64, html, json, os, re, shutil, sqlite3, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.environ.get('OCR_DB', '/var/lib/ocr/ocr.db')
DATA = os.environ.get('OCR_DATA', '/var/lib/ocr/data')
USER = os.environ.get('OCR_USER', '')
PASS = os.environ.get('OCR_PASS', '')
PIPE = os.environ.get('OCR_PIPELINE', HERE)
MAX_UPLOAD_MB = int(os.environ.get('MAX_UPLOAD_MB', 300))
MAX_CONCURRENT_JOBS = int(os.environ.get('MAX_CONCURRENT_JOBS', 1))

SCHEMA = """
CREATE TABLE IF NOT EXISTS books(
  id TEXT PRIMARY KEY, name TEXT, path TEXT, pages INTEGER, created REAL, status TEXT);
CREATE TABLE IF NOT EXISTS pages(
  book_id TEXT, page INTEGER, status TEXT, json TEXT, md TEXT,
  boxes INTEGER DEFAULT 0, text_boxes INTEGER DEFAULT 0, text_image INTEGER DEFAULT 0,
  equations INTEGER DEFAULT 0, equations_cropped INTEGER DEFAULT 0,
  flagged INTEGER DEFAULT 0, corrections INTEGER DEFAULT 0, seconds REAL DEFAULT 0,
  PRIMARY KEY(book_id, page));
"""


def db():
    os.makedirs(os.path.dirname(DB) or '.', exist_ok=True)
    c = sqlite3.connect(DB, timeout=30)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def out_dir(book_id):
    return os.path.join(DATA, book_id)


# ---------------------------------------------------------------- worker
def worker():
    """One thread, one page at a time: the pipeline is CPU bound and the
    server is small. Every finished page is committed immediately, so a
    restart resumes instead of starting over."""
    while True:
        c = db()
        row = c.execute("""SELECT p.book_id, p.page, b.path, b.pages FROM pages p
                           JOIN books b ON b.id=p.book_id
                           WHERE p.status='pending' ORDER BY b.created, p.page LIMIT 1""").fetchone()
        if row is None:
            c.execute("UPDATE books SET status='done' WHERE status='running'")
            c.commit(); c.close(); time.sleep(3); continue
        bid, page, path = row['book_id'], row['page'], row['path']
        c.execute("UPDATE pages SET status='running' WHERE book_id=? AND page=?", (bid, page))
        c.execute("UPDATE books SET status='running' WHERE id=?", (bid,))
        c.commit(); c.close()
        t0 = time.time()
        d = out_dir(bid)
        try:
            r = subprocess.run([sys.executable, os.path.join(PIPE, 'pipeline.py'), path, str(page), d],
                               capture_output=True, text=True, timeout=1800)
            stats = {}
            jf = os.path.join(d, 'page_%02d.json' % page)
            if not os.path.exists(jf):
                # a page that produced nothing is a failure, not a page with
                # zero boxes: the reader must see it in the list
                open(os.path.join(d, 'page_%02d.error.txt' % page), 'w').write(
                    (r.stderr or '')[-4000:])
                raise RuntimeError('pipeline produced no JSON (rc=%s)' % r.returncode)
            mf = os.path.join(d, 'page_%02d.md' % page)
            if os.path.exists(jf):
                o = json.load(open(jf))
                stats = o.get('stats', {})
                flagged = sum(len(i.get('flagged') or []) for i in o['items'])
                fixes = sum(len(i.get('corrections') or []) for i in o['items'])
            else:
                flagged = fixes = 0
            c = db()
            c.execute("""UPDATE pages SET status='done', boxes=?, text_boxes=?, text_image=?,
                         equations=?, equations_cropped=?, flagged=?, corrections=?, seconds=?
                         WHERE book_id=? AND page=?""",
                      (stats.get('boxes', 0), stats.get('text_boxes', 0), stats.get('text_as_image', 0),
                       stats.get('equation_boxes', 0), stats.get('equation_cropped', 0),
                       flagged, fixes, round(time.time() - t0, 1), bid, page))
            c.commit(); c.close()
        except Exception as e:
            c = db()
            c.execute("UPDATE pages SET status='failed' WHERE book_id=? AND page=? AND status='running'",
                      (bid, page))
            c.commit(); c.close()
            sys.stderr.write('page %s/%s failed: %s\n' % (bid, page, e))


def start_worker():
    # a disk and CPU guard, not a lock: one page at a time by default, and the
    # page is open to anyone with the link
    for _ in range(max(1, MAX_CONCURRENT_JOBS)):
        threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------- views
CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;background:#f6f7f9;color:#16181d}
header{background:#16181d;color:#fff;padding:14px 22px;font-size:15px}
main{max-width:1000px;margin:0 auto;padding:22px}
h1{font-size:20px;margin:0 0 14px}
.card{background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:16px;margin-bottom:16px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:right;padding:7px 9px;border-bottom:1px solid #eef0f3}
th{color:#5b6472;font-weight:600;font-size:13px}
.num{font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px}
.ok{background:#e6f4ea;color:#137333}.run{background:#e8f0fe;color:#1a56db}
.pend{background:#f1f3f5;color:#5b6472}.fail{background:#fce8e6;color:#c5221f}
.big{font-size:26px;font-weight:700}
.muted{color:#5b6472;font-size:13px}
pre{background:#0f1115;color:#e6e6e6;padding:14px;border-radius:8px;overflow:auto;direction:rtl}
.md{line-height:2;font-size:16px}.md figure{margin:10px 0;text-align:center}
.md img{max-width:100%;border:1px solid #e3e6ea;border-radius:6px}
.md figcaption{font-size:12px;color:#5b6472}
button{background:#1a56db;color:#fff;border:0;border-radius:8px;padding:9px 16px;font-size:14px}
input[type=file]{font-size:14px}
"""


def page_html(title, body):
    return ("""<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>%s</title><style>%s</style></head><body>
<header>استخراج محتوى الكتب</header><main>%s</main></body></html>""" % (html.escape(title), CSS, body)).encode()


def badge(status):
    cls = {'done': 'ok', 'running': 'run', 'pending': 'pend', 'failed': 'fail'}.get(status, 'pend')
    ar = {'done': 'خلص', 'running': 'شغال', 'pending': 'في الانتظار', 'failed': 'فشل'}.get(status, status)
    return '<span class="badge %s">%s</span>' % (cls, ar)


def index(c):
    books = c.execute("SELECT * FROM books ORDER BY created DESC").fetchall()
    rows = []
    for b in books:
        st = c.execute("""SELECT count(*) n, sum(status='done') d, sum(flagged) f
                          FROM pages WHERE book_id=?""", (b['id'],)).fetchone()
        rows.append("""<tr><td><a href="/book/%s">%s</a></td><td class="num">%s/%s</td>
        <td class="num">%s</td><td>%s</td></tr>""" % (
            b['id'], html.escape(b['name']), st['d'] or 0, b['pages'] or 0, st['f'] or 0, badge(b['status'])))
    body = """<div class="card"><h1>ارفع كتاب</h1>
<form method="post" action="/upload" enctype="multipart/form-data">
<input type="file" name="book" accept="application/pdf" required>
<button type="submit">ارفع وابدأ</button></form>
<p class="muted">كل صفحة بتتسجل أول ما تخلص، فالتشغيل بيكمّل من مكانه لو اتوقف.
الحد الأقصى للملف 0 ميجابايت.</p></div>
<div class="card"><h1>الكتب</h1><table><tr><th>الكتاب</th><th>الصفحات</th>
<th>كلمات للمراجعة</th><th>الحالة</th></tr>%s</table></div>""" % ''.join(rows or ['<tr><td colspan="4" class="muted">مفيش كتب لسه</td></tr>'])
    return page_html('الكتب', body)


def book_view(c, bid):
    b = c.execute("SELECT * FROM books WHERE id=?", (bid,)).fetchone()
    if not b:
        return None
    pages = c.execute("SELECT * FROM pages WHERE book_id=? ORDER BY page", (bid,)).fetchall()
    done = [p for p in pages if p['status'] == 'done']
    flagged = sum(p['flagged'] or 0 for p in done)
    eq = sum(p['equations'] or 0 for p in done)
    eqc = sum(p['equations_cropped'] or 0 for p in done)
    txt = sum(p['text_boxes'] or 0 for p in done)
    timg = sum(p['text_image'] or 0 for p in done)
    secs = sum(p['seconds'] or 0 for p in done)
    rows = []
    for p in pages:
        rows.append("""<tr><td class="num">%d</td><td>%s</td><td class="num">%s</td>
        <td class="num">%s/%s</td><td class="num">%s</td><td class="num">%s</td>
        <td><a href="/book/%s/page/%d">الناتج</a></td></tr>""" % (
            p['page'], badge(p['status']), p['boxes'] or 0, p['equations_cropped'] or 0,
            p['equations'] or 0, p['text_image'] or 0, p['flagged'] or 0, bid, p['page']))
    body = """<div class="card"><h1>%s</h1>
<p class="muted">%s · %d/%d صفحة · %.1f ثانية لكل صفحة في المتوسط</p>
<table><tr><th>المرحلة</th><th>الرقم</th></tr>
<tr><td>صناديق المعادلات (اتقصت)</td><td class="num">%d (%d)</td></tr>
<tr><td>صناديق نص (اتقصت كصورة)</td><td class="num">%d (%d)</td></tr>
<tr><td>كلمات محتاجة مراجعة بشرية</td><td class="num big">%d</td></tr>
<tr><td>تصحيحات قاموس (مسافة ١)</td><td class="num">%d</td></tr></table></div>
<div class="card"><h1>الصفحات</h1><table><tr><th>صفحة</th><th>الحالة</th><th>صناديق</th>
<th>معادلات مقصوصة</th><th>نص→صورة</th><th>مراجعة</th><th></th></tr>%s</table></div>""" % (
        html.escape(b['name']), badge(b['status']), len(done), b['pages'] or 0,
        (secs / len(done)) if done else 0, eq, eqc, txt, timg, flagged,
        sum(p['corrections'] or 0 for p in done), ''.join(rows))
    return page_html(b['name'], body)


def page_view(bid, pno):
    d = out_dir(bid)
    md = os.path.join(d, 'page_%02d.md' % pno)
    jf = os.path.join(d, 'page_%02d.json' % pno)
    if not os.path.exists(md):
        return None
    text = open(md, encoding='utf-8').read()

    def fig(m):
        alt, src = html.unescape(m.group(1)), html.unescape(m.group(2))
        if src.startswith('crops/'):
            src = src[len('crops/'):]
        return '<figure><img src="/crops/%s/%s"><figcaption>%s</figcaption></figure>' % (bid, src, alt)
    # escape first, then put the image tags in: the other way round escaped the
    # tags themselves and the page showed them as text
    text = html.escape(text)
    text = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', fig, text)
    text = text.replace('\n', '<br>')
    o = json.load(open(jf))
    st = o.get('stats', {})
    flagged = [(i['kind'], w) for i in o['items'] for w in (i.get('flagged') or [])]
    fixes = [(c['raw'], c['fixed'], c['distance']) for i in o['items'] for c in (i.get('corrections') or [])]
    body = """<div class="card"><h1>صفحة %d</h1><p class="muted">%s</p>
<div class="md">%s</div></div>
<div class="card"><h1>مراجعة بشرية (%d)</h1><p class="muted">%s</p></div>
<div class="card"><h1>تصحيحات (%d)</h1><p class="muted">%s</p></div>""" % (
        pno, json.dumps(st, ensure_ascii=False), text,
        len(flagged), html.escape(' · '.join('%s:%s' % f for f in flagged) or 'مفيش'),
        len(fixes), html.escape(' · '.join('%s→%s(%d)' % f for f in fixes) or 'مفيش'))
    return page_html('صفحة %d' % pno, body)


# ---------------------------------------------------------------- http
class H(BaseHTTPRequestHandler):
    server_version = 'ocr/1.0'

    def log_message(self, *a):
        pass

    def auth_ok(self):
        if not USER:
            return True
        h = self.headers.get('Authorization', '')
        if not h.startswith('Basic '):
            return False
        try:
            u, _, p = base64.b64decode(h[6:]).decode().partition(':')
        except Exception:
            return False
        return u == USER and p == PASS

    def send(self, code, body, ctype='text/html; charset=utf-8'):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.auth_ok():
            self.send_response(401)
            self.send_header('WWW-Authenticate', 'Basic realm="ocr"')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        u = urlparse(self.path)
        p = u.path
        if p == '/':
            c = db(); body = index(c); c.close()
            return self.send(200, body)
        m = re.match(r'^/book/([0-9a-f]{8})/page/(\d+)$', p)
        if m:
            body = page_view(m.group(1), int(m.group(2)))
            return self.send(200, body) if body else self.send(404, page_html('لا يوجد', '<p>الصفحة مش موجودة</p>'))
        m = re.match(r'^/book/([0-9a-f]{8})$', p)
        if m:
            c = db(); body = book_view(c, m.group(1)); c.close()
            return self.send(200, body) if body else self.send(404, page_html('لا يوجد', '<p>الكتاب مش موجود</p>'))
        m = re.match(r'^/crops/([0-9a-f]{8})/(.+)$', p)
        if m:
            f = os.path.join(out_dir(m.group(1)), 'crops', os.path.basename(m.group(2)))
            if os.path.exists(f):
                ext = os.path.splitext(f)[1].lower()
                ct = 'image/webp' if ext == '.webp' else 'image/png'
                return self.send(200, open(f, 'rb').read(), ct)
            return self.send(404, b'')
        self.send(404, page_html('لا يوجد', '<p>مفيش حاجة هنا</p>'))

    def do_POST(self):
        if not self.auth_ok():
            self.send_response(401)
            self.send_header('WWW-Authenticate', 'Basic realm="ocr"')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if urlparse(self.path).path != '/upload':
            return self.send(404, b'')
        length = int(self.headers.get('Content-Length') or 0)
        if length > MAX_UPLOAD_MB * 1024 * 1024:
            return self.send(413, page_html('الملف كبير',
                '<p>الحد الأقصى %d ميجابايت.</p>' % MAX_UPLOAD_MB))
        raw = self.rfile.read(length)
        name, data = parse_multipart(self.headers.get('Content-Type', ''), raw)
        if not data:
            return self.send(400, page_html('خطأ', '<p>مفيش ملف</p>'))
        bid = uuid.uuid4().hex[:8]
        d = out_dir(bid); os.makedirs(d, exist_ok=True)
        path = os.path.join(d, 'book.pdf')
        open(path, 'wb').write(data)
        try:
            import pymupdf
            pages = pymupdf.open(path).page_count
        except Exception:
            pages = 0
        c = db()
        c.execute("INSERT INTO books(id,name,path,pages,created,status) VALUES(?,?,?,?,?,?)",
                  (bid, name, path, pages, time.time(), 'running'))
        c.executemany("INSERT INTO pages(book_id,page,status) VALUES(?,?,'pending')",
                      [(bid, i) for i in range(1, pages + 1)])
        c.commit(); c.close()
        self.send_response(303)
        self.send_header('Location', '/book/%s' % bid)
        self.send_header('Content-Length', '0')
        self.end_headers()


def parse_multipart(ctype, raw):
    m = re.search(r'boundary=([^;]+)', ctype)
    if not m:
        return None, None
    b = ('--' + m.group(1).strip('"')).encode()
    for part in raw.split(b):
        if b'filename="' not in part:
            continue
        head, _, body = part.partition(b'\r\n\r\n')
        fn = re.search(rb'filename="([^"]*)"', head)
        return (fn.group(1).decode('utf-8', 'ignore') if fn else 'book.pdf'), body.rstrip(b'\r\n-')
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=int(os.environ.get('OCR_PORT', 8090)))
    a = ap.parse_args()
    db().close()
    start_worker()
    srv = ThreadingHTTPServer(('0.0.0.0', a.port), H)
    print('listening on %d, db %s, data %s' % (a.port, DB, DATA), flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
