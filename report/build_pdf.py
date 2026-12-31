"""Dựng report/bao_cao.pdf từ report/bao_cao.md bằng Chrome/Edge chạy ngầm.

    python report/build_pdf.py

Cần mạng (tải KaTeX để vẽ công thức). mistune có sẵn khi cài jupyter.
Cú pháp riêng trong bao_cao.md: số hình, số bảng và số trích dẫn được đánh tự động.
  <figure id="fig:x"> / <table-caption id="tab:x">   khai báo;  @fig:x / @tab:x   nhắc tới
  [@turk] hoặc [@a; @b]                                trích dẫn, đánh số theo thứ tự xuất hiện
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mistune

HERE = Path(__file__).resolve().parent
for _stream in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"

CSS = """
@page { size: A4; margin: 20mm 20mm 19mm 22mm;
        @bottom-center { content: counter(page); font: 9pt 'Times New Roman'; } }
@page :first { @bottom-center { content: ''; } }
body { font: 11pt/1.34 'Times New Roman', serif; color: #111; margin: 0; text-align: justify; }
h1 { font-size: 15pt; margin: 15pt 0 5pt; text-align: left; break-after: avoid; }
h2 { font-size: 12.5pt; margin: 11pt 0 4pt; text-align: left; break-after: avoid; }
p { margin: 0 0 5.5pt; orphans: 2; widows: 2; }
ul, ol { margin: 0 0 6pt; padding-left: 18pt; } li { margin-bottom: 2.5pt; }
li p { margin: 0; }
a { color: inherit; text-decoration: none; }
code { font: 9pt Consolas, monospace; }
pre { background: #f5f5f3; border-left: 2pt solid #999; padding: 5pt 8pt; margin: 5pt 0 8pt;
      line-height: 1.25; text-align: left; white-space: pre-wrap; break-inside: avoid; }
pre code { font-size: 8.3pt; }
table { border-collapse: collapse; margin: 2pt auto 9pt; font-size: 9.6pt; line-height: 1.2;
        break-inside: avoid; text-align: left; }
th { border-top: 1pt solid #222; border-bottom: .6pt solid #222; }
th, td { padding: 2.4pt 7pt; vertical-align: top; } tbody tr:last-child td { border-bottom: 1pt solid #222; }
.tcap { font-size: 9.6pt; text-align: center; margin: 7pt 0 3pt; break-after: avoid; }
figure { margin: 7pt 0 9pt; text-align: center; break-inside: avoid; }
figure img { vertical-align: middle; } .row { display: flex; justify-content: center; align-items: center; gap: 8pt; }
figcaption { font-size: 9.6pt; line-height: 1.22; margin-top: 3pt; padding: 0 12pt; }
.katex { font-size: 1.04em; } .katex-html { white-space: nowrap; } .katex-display { margin: 5pt 0 7pt; break-inside: avoid; }
mark { background: #ffe58a; }
.flow { display: flex; align-items: center; justify-content: center; gap: 5pt; font-size: 9.3pt; line-height: 1.25; }
.flow .box { border: .8pt solid #555; border-radius: 3pt; padding: 5pt 8pt; background: #f7f8fa; }
.flow .col { display: flex; flex-direction: column; gap: 5pt; } .flow .arr { font-size: 14pt; color: #555; }
@counter-style cite { system: extends decimal; prefix: "["; suffix: "] "; }
.refs { font-size: 9.8pt; line-height: 1.25; padding-left: 26pt; text-align: left; list-style: cite; }
.cover { text-align: center; height: 252mm; break-after: page; display: flex; flex-direction: column; }
.cover .uni { font-size: 13pt; font-weight: bold; line-height: 1.5; } .cover .course { font-size: 13pt; margin-top: 45mm; }
.cover .title { font-size: 24pt; line-height: 1.25; text-align: center; margin: 8mm 4mm 5mm; }
.cover .sub { font-size: 13pt; margin: 0 12mm 18mm; } .cover .team { font-size: 12pt; }
.cover .team td, .cover .team th { padding: 5pt 16pt; } .cover .date { margin-top: auto; font-size: 12pt; }
.abstract { margin: 0 6mm 4mm; font-size: 10.5pt; }
"""


def build_html(text):
    # 1. Danh mục tài liệu
    block = re.search(r"<references>(.*?)</references>", text, re.S)
    refs = dict(re.findall(r"^- (\w+): (.+)$", block.group(1), re.M))
    text = text.replace(block.group(0), "@@REFS@@")

    # 2. Trích dẫn đánh số theo thứ tự xuất hiện
    order = []

    def cite(m):
        nums = []
        for key in re.findall(r"@(\w+)", m.group(1)):
            if key not in refs:
                sys.exit(f"Trích dẫn không có trong danh mục: {key}")
            if key not in order:
                order.append(key)
            nums.append(str(order.index(key) + 1))
        return "[" + ", ".join(nums) + "]"

    text = re.sub(r"\[(@\w+(?:; @\w+)*)\]", cite, text)
    unused = set(refs) - set(order)
    if unused:
        sys.exit(f"Tài liệu chưa được trích dẫn: {sorted(unused)}")

    # 3. Số hình và số bảng
    labels = {}
    for kind, name in (("fig", "Hình"), ("tab", "Bảng")):
        for i, key in enumerate(re.findall(rf'id="({kind}:\w+)"', text), 1):
            labels[key] = f"{name} {i}"
    text = re.sub(r'(<figure id="(fig:\w+)".*?<figcaption>)',
                  lambda m: f"{m.group(1)}<b>{labels[m.group(2)]}.</b> ", text, flags=re.S)
    text = re.sub(r'<table-caption id="(tab:\w+)">(.*?)</table-caption>',
                  lambda m: f'<p class="tcap" id="{m.group(1)}"><b>{labels[m.group(1)]}.</b> {m.group(2)}</p>', text)
    text = re.sub(r"@((?:fig|tab):\w+)", lambda m: labels[m.group(1)], text)

    for src in re.findall(r'<img src="([^"]+)"', text):
        if not (HERE / src).exists():
            sys.exit(f"Thiếu hình: {src}")

    md = mistune.create_markdown(escape=False, plugins=["table", "math", "url"])
    body = md(text)
    items = "".join(f"<li>{md(refs[k]).strip()[3:-4]}</li>" for k in order)
    body = body.replace("<p>@@REFS@@</p>", f'<ol class="refs">{items}</ol>')
    return f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo Đồ án 2 – Nhận dạng khuôn mặt</title>
<base href="{HERE.as_uri()}/"><link rel="stylesheet" href="{KATEX}/katex.min.css"><style>{CSS}</style>
<script src="{KATEX}/katex.min.js"></script><script src="{KATEX}/contrib/auto-render.min.js"></script></head><body>{body}
<script>renderMathInElement(document.body, {{throwOnError: true, delimiters: [
 {{left: "$$", right: "$$", display: true}}, {{left: "\\\\(", right: "\\\\)", display: false}}]}});</script></body></html>"""


def find_browser():
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
        if Path(p).exists():
            return p
    return shutil.which("google-chrome") or shutil.which("chromium") or sys.exit("Không tìm thấy Chrome hoặc Edge.")


def main():
    html = build_html((HERE / "bao_cao.md").read_text(encoding="utf-8"))
    out = HERE / "bao_cao.pdf"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "bao_cao.html"
        page.write_text(html, encoding="utf-8")
        new = Path(tmp) / "bao_cao.pdf"
        subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--user-data-dir={tmp}/profile",
                        "--virtual-time-budget=20000", f"--print-to-pdf={new}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
        if not new.exists():
            sys.exit("Trình duyệt không tạo được PDF.")
        shutil.copyfile(new, out)
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()
