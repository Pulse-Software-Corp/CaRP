import math

import pypdfium2 as pdf


def page_glyphs(page):
    if page.get_rotation():
        return []
    x0, y0, x1, y1 = page.get_bbox()
    width, height = x1 - x0, y1 - y0
    if min(width, height) <= 0:
        return []

    def transform(box):
        left, bottom, right, top = box
        return [(left - x0) / width, (y1 - top) / height, (right - x0) / width, (y1 - bottom) / height]

    glyphs = []
    text = page.get_textpage()
    try:
        for i in range(text.count_chars()):
            char = chr(pdf.raw.FPDFText_GetUnicode(text, i))
            if char.isspace() or not char.isprintable() or pdf.raw.FPDFText_IsGenerated(text, i):
                continue
            obj = pdf.raw.FPDFText_GetTextObject(text, i)
            if not obj or pdf.raw.FPDFTextObj_GetTextRenderMode(obj) not in (0, 1, 2, 4, 5, 6):
                continue
            ink = transform(text.get_charbox(i))
            font = transform(text.get_charbox(i, loose=True))
            if not all(math.isfinite(v) for v in ink + font):
                continue
            if not (0 <= ink[0] < ink[2] <= 1 and 0 <= ink[1] < ink[3] <= 1):
                continue
            if not (0 <= font[0] < font[2] <= 1 and 0 <= font[1] < font[3] <= 1):
                font = ink
            glyphs.append([char, ink, font])
    finally:
        text.close()
    return glyphs
