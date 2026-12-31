"""Dựng một file trình chiếu .pptx từ các file slide Markdown của cả nhóm.

Chạy (trong thư mục gốc của repo, đã bật .venv):
    pip install -r requirements.txt
    python report/build_slides.py
    python report/build_slides.py --out report/slides_chung.pptx --order lbp_slides.md pca_lda_slides.md phan_cum_slides.md

Định dạng mỗi file slide:
    # Slide TV2 — tên phần                      (dòng tiêu đề của cả file, dùng làm nhãn chân trang)
    ## Slide 1 — tiêu đề slide
    - gạch đầu dòng (hỗ trợ **đậm** và `mã`)
    **Hình:** `figures/xxx/yyy.png`, `figures/...`   (đường dẫn hình trong dấu `...`, tính từ thư mục report/)
    **Hình gợi ý:** ...                              (không có đường dẫn ảnh: chỉ đưa vào ghi chú người nói)
    | bảng | Markdown |                              (vẽ thành bảng thật trên slide)
    ## Khai báo hỗ trợ AI                            (được gom vào một slide cuối; nhận cả dòng "**Khai báo AI ...:** ...")
    ## Câu hỏi có thể bị hỏi                         (để tự ôn, không đưa vào file trình chiếu)
Ghi chú thời lượng trong tiêu đề như "(khoảng 40 giây)", "(điểm nhấn)" được chuyển xuống ghi chú người nói.
Slide có chữ "dự phòng" trong tiêu đề được đặt sau slide kết thúc.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

REPORT_DIR = Path(__file__).resolve().parent
for _stream in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")
DEFAULT_ORDER = ["lbp_slides.md", "pca_lda_slides.md", "phan_cum_slides.md"]   # Thông → Tuấn → Thiên

# ---- Nội dung trang bìa: sửa tại đây nếu cần ----
COVER_TITLE = "Nhận dạng khuôn mặt kết hợp trích đặc trưng, giảm chiều và phân cụm"
COVER_SUB = "LBP · PCA · LDA · K-Means · GMM"
COVER_COURSE = "Môn Nhận dạng · Đồ án 2 (cuối kỳ) · ĐH Khoa học Tự nhiên, ĐHQG-HCM"
COVER_MEMBERS = ["Trần Ngọc Thông", "Đồng Thanh Tuấn", "Lương Trọng Thiên"]
AUTHORS = {"lbp_slides": COVER_MEMBERS[0], "pca_lda_slides": COVER_MEMBERS[1], "phan_cum_slides": COVER_MEMBERS[2]}

NAVY = RGBColor(0x1F, 0x2A, 0x44)
ACCENT = RGBColor(0x2E, 0x75, 0xB6)
GREY = RGBColor(0x6B, 0x72, 0x80)
TEXT = RGBColor(0x22, 0x22, 0x22)
FONT = "Calibri"
CODE_FONT = "Consolas"

SLIDE_W, SLIDE_H = 13.333, 7.5          # inch (16:9)
MARGIN = 0.6


# --------------------------------------------------------------------------- phân tích Markdown

class Slide:
    def __init__(self, title: str, tag: str):
        self.title, self.tag = title, tag
        self.bullets: list[str] = []
        self.images: list[Path] = []
        self.notes: list[str] = []
        self.table: list[list[str]] = []


def _split_timing(title: str) -> tuple[str, str]:
    """Tách ghi chú trong ngoặc ở cuối (thời lượng, "điểm nhấn") khỏi tiêu đề."""
    m = re.search(r"\s*\(([^()]*(?:giây|phút|điểm nhấn)[^()]*)\)\s*$", title)
    return (title[:m.start()], m.group(1)) if m else (title, "")


def parse_file(path: Path):
    """Trả về (nhãn phần, danh sách Slide, khai báo AI hoặc None)."""
    text = path.read_text(encoding="utf-8")
    tag = path.stem
    slides: list[Slide] = []
    ai_lines: list[str] = []
    cur: Slide | None = None
    in_ai = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("# ") and not line.startswith("## "):
            tag = re.sub(r"^Slide\s+(TV\d\s*[—–-]\s*)?", "", _split_timing(line[2:].strip())[0])
            tag = re.sub(r"\s*[—–-]\s*phần \S+$", "", tag)
            continue
        if line.startswith("## "):
            title = line[3:].strip()
            if re.match(r"khai báo", title, re.I):
                in_ai, cur = True, None
                continue
            in_ai = False
            if re.match(r"câu hỏi có thể", title, re.I):
                cur = None
                continue
            title, timing = _split_timing(re.sub(r"^Slide\s*\d+\s*[—–:\-]\s*", "", title))
            cur = Slide(title, tag)
            if timing:
                cur.notes.append(f"[{timing}]")
            slides.append(cur)
            continue
        if not line.strip():
            continue
        if in_ai:
            ai_lines.append(line.strip())
            continue
        m = re.match(r"\*\*Khai báo AI[^*]*\*\*:?\s*(.+)", line.strip(), re.I)
        if m:
            ai_lines.append(m.group(1))
            continue
        if cur is None:
            continue
        if line.lstrip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):          # bỏ dòng kẻ | --- |
                cur.table.append(cells)
            continue
        if line.lstrip().startswith("**Hình"):
            paths = re.findall(r"`([^`]+\.(?:png|jpg|jpeg))`", line, flags=re.I)
            for p in paths:
                cur.images.append((path.parent / p).resolve())
            rest = re.sub(r"`[^`]+\.(?:png|jpg|jpeg)`", "", line)
            rest = re.sub(r"\*\*Hình[^*]*\*\*:?", "", rest).strip(" ,.;")
            if rest:
                cur.notes.append(("Gợi ý hình: " if not paths else "Hình: ") + rest)
        elif line.lstrip().startswith("- "):
            cur.bullets.append(line.lstrip()[2:].strip())
        elif raw.startswith((" ", "\t")) and cur.bullets:
            cur.bullets[-1] += " " + line.strip()           # dòng nối tiếp của gạch đầu dòng
        else:
            cur.notes.append(line.strip())
    return tag, slides, " ".join(ai_lines) if ai_lines else None


# --------------------------------------------------------------------------- vẽ

def _runs(paragraph, text: str, size: int, color=TEXT, bold_all=False):
    for tok in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not tok:
            continue
        run = paragraph.add_run()
        if tok.startswith("**"):
            run.text, run.font.bold = tok[2:-2], True
        elif tok.startswith("`"):
            run.text = tok[1:-1]
            run.font.name = CODE_FONT
            run.font.size = Pt(max(size - 2, 10))
            run.font.color.rgb = RGBColor(0x1B, 0x4F, 0x8A)
            continue
        else:
            run.text = tok
            run.font.bold = bold_all or None
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.color.rgb = color


def _bullet(paragraph, indent_in=0.28):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent_in))))
    pPr.set("indent", str(-int(Inches(indent_in))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", "2E75B6")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def _plain_len(text: str) -> int:
    return len(re.sub(r"\*\*|`", "", text))


def _pick_size(bullets: list[str], width_in: float, height_in: float) -> int:
    for size in (24, 22, 20, 18, 16, 15, 14):
        cpl = max(10, (width_in - 0.4) * 132 / size)
        need = sum(math.ceil(_plain_len(b) / cpl) * size * 1.2 + 9 for b in bullets)
        if need <= height_in * 72:
            return size
    return 14


def _add_text(slide, bullets, x, y, w, h):
    size = _pick_size(bullets, w, h)
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(9)
        _runs(p, b, size)
        _bullet(p)
    return size


def _fit(img_w, img_h, box_w, box_h):
    r = min(box_w / img_w, box_h / img_h)
    return img_w * r, img_h * r


def _add_images(slide, images: list[Path], x, y, w, h, cols: int):
    n = len(images)
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    gap = 0.15
    cw, ch = (w - gap * (cols - 1)) / cols, (h - gap * (rows - 1)) / rows
    for i, path in enumerate(images):
        r, c = divmod(i, cols)
        with Image.open(path) as im:
            iw, ih = im.size
        pw, ph = _fit(iw, ih, cw, ch)
        px = x + c * (cw + gap) + (cw - pw) / 2
        py = y + r * (ch + gap) + (ch - ph) / 2
        pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
        pic._element.nvPicPr.cNvPr.set("descr", path.stem.replace("_", " "))


ROW_H = 0.42


def _add_table(slide, rows: list[list[str]], x, y, w) -> float:
    """Vẽ bảng, trả về chiều cao (inch). Cột đầu rộng hơn và căn trái, các cột số căn giữa."""
    ncol = len(rows[0])
    h = ROW_H * len(rows)
    table = slide.shapes.add_table(len(rows), ncol, Inches(x), Inches(y), Inches(w), Inches(h)).table
    first = w * 1.6 / (ncol + 0.6)
    for c in range(ncol):
        table.columns[c].width = Inches(first if c == 0 else (w - first) / (ncol - 1))
    for r, row in enumerate(rows):
        table.rows[r].height = Inches(ROW_H)
        for c in range(ncol):
            cell = table.cell(r, c)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else RGBColor(0xF3, 0xF6, 0xFA) if r % 2 else RGBColor(0xFF, 0xFF, 0xFF)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            _runs(p, row[c] if c < len(row) else "", 16, RGBColor(0xFF, 0xFF, 0xFF) if r == 0 else TEXT, bold_all=r == 0)
    return h


def _frame(prs, slide, title: str, tag: str, number: str | None):
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(MARGIN + 0.2), Inches(0.4), Inches(SLIDE_W - 2 * MARGIN - 0.2), Inches(0.9)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    r.font.name, r.font.bold = FONT, True
    r.font.size = Pt(30 if len(title) <= 52 else 26 if len(title) <= 64 else 22)
    r.font.color.rgb = NAVY
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MARGIN), Inches(0.5), Inches(0.08), Inches(0.7))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    if tag:
        fb = slide.shapes.add_textbox(Inches(MARGIN), Inches(SLIDE_H - 0.5), Inches(9), Inches(0.3))
        fb.text_frame.word_wrap = True
        fb.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
        fb.text_frame.paragraphs[0].add_run().text = tag
        run = fb.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.color.rgb, run.font.name = Pt(11), GREY, FONT
    if number:
        nb = slide.shapes.add_textbox(Inches(SLIDE_W - MARGIN - 1.5), Inches(SLIDE_H - 0.5), Inches(1.5), Inches(0.3))
        nb.text_frame.word_wrap = True
        nb.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
        run = nb.text_frame.paragraphs[0].add_run()
        run.text = number
        run.font.size, run.font.color.rgb, run.font.name = Pt(11), GREY, FONT


def _aspect(path: Path) -> float:
    with Image.open(path) as im:
        return im.size[0] / im.size[1]


def _image_area(aspects: list[float], w: float, h: float, cols: int) -> float:
    """Tổng diện tích hình (inch²) nếu xếp vào vùng w × h theo lưới `cols` cột."""
    n = len(aspects)
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    gap = 0.15
    cw, ch = (w - gap * (cols - 1)) / cols, (h - gap * (rows - 1)) / rows
    total = 0.0
    for a in aspects:
        pw, ph = _fit(a, 1.0, cw, ch)
        total += pw * ph
    return total


def build_content_slide(prs, s: Slide, number: str):
    slide = prs.slides.add_slide(prs.slide_layouts[5])          # "Title Only"
    _frame(prs, slide, s.title, s.tag, number)
    existing = []
    for p in s.images:
        if p.exists():
            existing.append(p)
        else:
            print(f"[!] Không thấy hình {p} (slide '{s.title}')", file=sys.stderr)
    top, bottom = 1.55, SLIDE_H - 0.7
    full_w = SLIDE_W - 2 * MARGIN
    if s.table:                                           # chữ bên trái; bảng rồi tới hình bên phải
        text_w = 5.4
        rx, rw = MARGIN + text_w + 0.3, full_w - text_w - 0.3
        _add_text(slide, s.bullets, MARGIN, top, text_w, bottom - top)
        y = top + _add_table(slide, s.table, rx, top, rw) + 0.2
        if existing:
            _add_images(slide, existing, rx, y, rw, bottom - y, cols=1 if len(existing) == 1 else 2)
    elif not existing:
        _add_text(slide, s.bullets, MARGIN, top, full_w, bottom - top)
    else:
        aspects = [_aspect(p) for p in existing]
        n = len(existing)
        best = None                                       # (điểm, kiểu, tham số)
        for text_w in (6.9, 5.4):                         # chữ bên trái, hình bên phải
            img_w = full_w - text_w - 0.3
            cols = 1 if n <= 2 else 2
            score = _image_area(aspects, img_w, bottom - top, cols)
            score *= 1.0 if _pick_size(s.bullets, text_w, bottom - top) >= 16 else 0.5
            if best is None or score > best[0]:
                best = (score, "right", text_w)
        for text_h in (3.0, 2.6):                         # chữ ở trên, hình ở dưới theo một hàng
            img_h = bottom - top - text_h - 0.1
            score = _image_area(aspects, full_w, img_h, n)
            score *= 1.0 if _pick_size(s.bullets, full_w, text_h) >= 16 else 0.5
            if score > best[0]:
                best = (score, "bottom", text_h)
        _, mode, par = best
        if mode == "right":
            cols = 1 if n <= 2 else 2
            _add_text(slide, s.bullets, MARGIN, top, par, bottom - top)
            _add_images(slide, existing, MARGIN + par + 0.3, top, full_w - par - 0.3, bottom - top, cols=cols)
        else:
            _add_text(slide, s.bullets, MARGIN, top, full_w, par)
            _add_images(slide, existing, MARGIN, top + par + 0.1, full_w, bottom - top - par - 0.1, cols=n)
    if s.notes:
        slide.notes_slide.notes_text_frame.text = "\n".join(s.notes)
    return slide


def build_cover(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.9), Inches(1.5), Inches(SLIDE_W - 1.8), Inches(1.8)
    t.text_frame.word_wrap = True
    t.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    p = t.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = COVER_TITLE
    r.font.name, r.font.bold, r.font.size, r.font.color.rgb = FONT, True, Pt(38), NAVY
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(3.45), Inches(1.6), Inches(0.07))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    tb = slide.shapes.add_textbox(Inches(0.9), Inches(3.7), Inches(SLIDE_W - 1.8), Inches(3))
    tf = tb.text_frame
    tf.word_wrap = True
    lines = [(COVER_SUB, 24, ACCENT, True), (COVER_COURSE, 16, GREY, False), ("", 10, GREY, False)]
    lines += [(m, 20, TEXT, False) for m in COVER_MEMBERS]
    for i, (txt, size, color, bold) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = txt
        run.font.name, run.font.size, run.font.color.rgb, run.font.bold = FONT, Pt(size), color, bold or None


def build_simple(prs, title: str, bullets: list[str], tag: str = "", number: str | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    _frame(prs, slide, title, tag, number)
    _add_text(slide, bullets, MARGIN, 1.55, SLIDE_W - 2 * MARGIN, SLIDE_H - 2.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", nargs="+", default=DEFAULT_ORDER, help="các file slide .md theo thứ tự trình bày")
    ap.add_argument("--out", default=str(REPORT_DIR / "slides_chung.pptx"))
    args = ap.parse_args()

    main_slides: list[Slide] = []
    backup: list[Slide] = []
    ai: list[tuple[str, str]] = []
    for name in args.order:
        path = Path(name) if Path(name).is_absolute() else REPORT_DIR / name
        if not path.exists():
            raise SystemExit(f"Không thấy file {path}")
        tag, slides, ai_text = parse_file(path)
        for s in slides:
            (backup if re.search(r"dự phòng", s.title, re.I) else main_slides).append(s)
        if ai_text:
            ai.append((AUTHORS.get(path.stem, tag), ai_text))

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    build_cover(prs)
    total = len(main_slides) + (1 if ai else 0) + 1
    for i, s in enumerate(main_slides, start=1):
        build_content_slide(prs, s, f"{i} / {total}")
    if ai:
        build_simple(prs, "Khai báo sử dụng AI", [f"**{who}:** {txt}" for who, txt in ai],
                     tag="Nhóm 3 thành viên", number=f"{len(main_slides) + 1} / {total}")
    build_simple(prs, "Cảm ơn thầy cô và các bạn đã lắng nghe", ["Mã nguồn: https://github.com/SharkNguuu/DOAN2_NHANDANGMAU",
                                                                 "Xin mời đặt câu hỏi."],
                 number=f"{total} / {total}")
    for s in backup:
        build_content_slide(prs, s, "Dự phòng")
    prs.save(args.out)
    print(f"Đã tạo {args.out}: {len(main_slides)} slide chính, {len(backup)} slide dự phòng.")


if __name__ == "__main__":
    main()
