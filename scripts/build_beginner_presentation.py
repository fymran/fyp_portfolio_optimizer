"""
build_beginner_presentation.py
==============================
Generates `FYP_Beginner_Friendly_Presentation.pptx` — a 12-slide, jargon-free,
visually rich 16:9 widescreen presentation designed so audiences with little or
no background in computer science, optimisation, or finance immediately grasp the
FYP problem, the 5 Malaysian Shariah accounts, how NSGA-II works, real Ringgit
outcomes across Aiman / Farah / Encik Razak, and the live Streamlit web app.

Includes presenter speaker notes on every slide.
"""

from __future__ import annotations

import os
from pathlib import Path
from PIL import Image, ImageChops
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
LOGO_CACHE = ROOT / "quant_ai_assets" / "deck_logos"
LOGO_CACHE.mkdir(parents=True, exist_ok=True)
OUT_PPTX = ROOT / "FYP_Beginner_Friendly_Presentation.pptx"

# ── Cohesive Emerald & Slate Fintech Palette (matches Streamlit App) ───────
def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

C_DARK        = rgb("#0B132B")   # Deep slate hero backdrop
C_DARK_CARD   = rgb("#13203D")   # Elevated dark card
C_CANVAS      = rgb("#F8FAFC")   # Clean airy slide canvas
C_WHITE       = rgb("#FFFFFF")
C_BORDER      = rgb("#E2E8F0")
C_TEXT        = rgb("#0F172A")
C_SUBTEXT     = rgb("#475569")
C_MUTED       = rgb("#64748B")

C_EMERALD     = rgb("#047857")   # Primary Shariah fintech green
C_EMERALD_BR  = rgb("#10B981")
C_EMERALD_LT  = rgb("#ECFDF5")
C_EMERALD_BD  = rgb("#A7F3D0")

C_BLUE        = rgb("#0284C7")
C_BLUE_LT     = rgb("#F0F9FF")
C_BLUE_BD     = rgb("#BAE6FD")

C_AMBER       = rgb("#B45309")
C_AMBER_BR    = rgb("#D97706")
C_AMBER_LT    = rgb("#FFFBEB")
C_AMBER_BD    = rgb("#FDE68A")

C_VIOLET      = rgb("#6D28D9")
C_VIOLET_LT   = rgb("#F5F3FF")
C_VIOLET_BD   = rgb("#DDD6FE")

C_RED         = rgb("#DC2626")
C_RED_LT      = rgb("#FEF2F2")
C_RED_BD      = rgb("#FECACA")

FONT_MAIN = "Segoe UI"


# ── Logo Extraction (uniform crisp 520x240 white-backed PNGs) ──────────────
def ensure_logo_pngs() -> dict[str, Path]:
    guide_img = FIG_DIR / "UI_Instruments_Guide.png"
    assert guide_img.is_file(), f"Missing {guide_img}"
    boxes = {
        "ASB":    (180, 365, 970, 1085),
        "TH":     (1040, 365, 1840, 1130),
        "KWSP":   (1910, 365, 2700, 1130),
        "SSPN":   (180, 1580, 970, 1840),
        "GO+":    (1040, 1580, 1840, 2390),
    }
    im = Image.open(guide_img).convert("RGB")
    paths: dict[str, Path] = {}
    for code, box in boxes.items():
        fname = code.lower().replace("+", "plus") + ".png"
        out_p = LOGO_CACHE / fname
        crop = im.crop(box)
        bg = Image.new("RGB", crop.size, (255, 255, 255))
        bbox = ImageChops.difference(crop, bg).getbbox()
        if bbox:
            crop = crop.crop(bbox)
        canvas = Image.new("RGB", (520, 240), (255, 255, 255))
        crop.thumbnail((464, 204), Image.Resampling.LANCZOS)
        canvas.paste(crop, ((520 - crop.width) // 2, (240 - crop.height) // 2))
        canvas.save(out_p)
        paths[code] = out_p
    return paths


# ── Drawing Primitives ─────────────────────────────────────────────────────
def set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_c, line_c=None, line_pt=1.0, rounded=True, radius=0.06):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            sh.adjustments[0] = radius
        except Exception:
            pass
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_c
    if line_c is not None:
        sh.line.color.rgb = line_c
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_text(
    slide, x, y, w, h, text, size=14, color=C_TEXT, bold=False,
    align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    lines = text.split("\n")
    for idx, ln in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = ln
        r.font.name = FONT_MAIN
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_pill(slide, x, y, w, h, text, fill_c, text_c, border_c=None, size=11, bold=True):
    sh = add_rect(slide, x, y, w, h, fill_c, line_c=border_c, line_pt=1.0, rounded=True, radius=0.45)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = text_c
    return sh


def add_header(slide, kicker, title, subtitle=None, page_num=1, total_pages=12):
    set_bg(slide, C_CANVAS)
    # Subtle emerald top accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, C_EMERALD, rounded=False)
    # Kicker pill (auto-sized so longer kickers never overflow)
    pill_w = max(2.30, len(kicker) * 0.115 + 0.55)
    add_pill(slide, 0.60, 0.30, pill_w, 0.30, kicker.upper(), C_EMERALD_LT, C_EMERALD, C_EMERALD_BD, size=9.5, bold=True)
    # Main slide title
    add_text(slide, 0.60, 0.66, 12.10, 0.56, title, size=26, color=C_TEXT, bold=True)
    if subtitle:
        add_text(slide, 0.60, 1.20, 12.10, 0.40, subtitle, size=13.5, color=C_SUBTEXT, bold=False)
    # Footer line & page number
    add_rect(slide, 0.60, 7.05, 12.13, 0.015, C_BORDER, rounded=False)
    add_text(
        slide, 0.60, 7.12, 9.50, 0.28,
        "Smart Shariah Savings Planner  ·  UiTM CS259 Final Year Project  ·  Muhammad Hafiy Imran",
        size=9.5, color=C_MUTED,
    )
    add_text(
        slide, 11.40, 7.12, 1.33, 0.28,
        f"{page_num} / {total_pages}",
        size=9.5, color=C_MUTED, bold=True, align=PP_ALIGN.RIGHT,
    )


def add_notes(slide, text: str):
    notes = slide.notes_slide
    tf = notes.notes_text_frame
    tf.text = text


def add_picture_fit(slide, img_path: Path, x, y, max_w, max_h):
    """Add picture centered inside (x, y, max_w, max_h) preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    return slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


# ── Persona Slide Builder (Slides 6, 7, 8) ─────────────────────────────────
def build_persona_slide(
    prs, logos, page_num, kicker, title, subtitle,
    profile_badge, profile_lines, kpis, allocations, takeaway_title, takeaway_body, notes_text
):
    """Build a crisp, logo-driven Ringgit breakdown slide for a benchmark Malaysian saver."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, kicker, title, subtitle, page_num=page_num)

    # Top Profile + 3 KPI Banner
    add_rect(slide, 0.60, 1.66, 4.10, 1.25, C_WHITE, C_BORDER, 1.2, rounded=True, radius=0.08)
    add_pill(slide, 0.78, 1.80, 2.35, 0.28, profile_badge, C_EMERALD_LT, C_EMERALD, C_EMERALD_BD, size=10)
    add_text(slide, 0.78, 2.16, 3.74, 0.68, profile_lines, size=11.5, color=C_TEXT, bold=False, line_spacing=1.28)

    kx = 4.90
    kw = 2.51
    for label, val, sub, accent_bg, accent_bd, val_c in kpis:
        add_rect(slide, kx, 1.66, kw, 1.25, accent_bg, accent_bd, 1.2, rounded=True, radius=0.08)
        add_text(slide, kx + 0.16, 1.76, kw - 0.32, 0.28, label, size=10.5, color=C_SUBTEXT, bold=True)
        add_text(slide, kx + 0.16, 2.04, kw - 0.32, 0.44, val, size=22, color=val_c, bold=True)
        add_text(slide, kx + 0.16, 2.54, kw - 0.32, 0.30, sub, size=9.8, color=C_SUBTEXT)
        kx += kw + 0.15

    # 5 Instrument Logo Allocation Cards (Middle Row)
    card_w = 2.29
    gap = 0.17
    cx = 0.60
    cy = 3.12
    ch = 2.52
    for code, name, rm_str, pct_str, pct_val, role_note, is_active in allocations:
        bg_c = C_WHITE if is_active else rgb("#F1F5F9")
        bd_c = C_EMERALD if is_active else C_BORDER
        bd_w = 1.8 if is_active else 1.0
        add_rect(slide, cx, cy, card_w, ch, bg_c, bd_c, bd_w, rounded=True, radius=0.07)

        # Logo box
        add_rect(slide, cx + 0.14, cy + 0.14, card_w - 0.28, 0.86, C_WHITE, C_BORDER, 0.8, rounded=True, radius=0.10)
        add_picture_fit(slide, logos[code], cx + 0.20, cy + 0.18, card_w - 0.40, 0.78)

        # Account name
        add_text(slide, cx + 0.14, cy + 1.06, card_w - 0.28, 0.26, name, size=11.5, color=C_SUBTEXT, bold=True, align=PP_ALIGN.CENTER)

        # Big Ringgit number
        add_text(
            slide, cx + 0.10, cy + 1.32, card_w - 0.20, 0.42, rm_str,
            size=19 if is_active else 16,
            color=C_EMERALD if is_active else C_MUTED,
            bold=True, align=PP_ALIGN.CENTER,
        )

        # Share progress bar
        bar_x = cx + 0.18
        bar_w = card_w - 0.36
        bar_y = cy + 1.78
        add_rect(slide, bar_x, bar_y, bar_w, 0.10, rgb("#E2E8F0"), rounded=True, radius=0.45)
        if pct_val > 0.01:
            fill_w = max(0.12, bar_w * min(1.0, pct_val))
            add_rect(slide, bar_x, bar_y, fill_w, 0.10, C_EMERALD_BR, rounded=True, radius=0.45)

        add_text(slide, cx + 0.12, cy + 1.92, card_w - 0.24, 0.22, pct_str, size=10, color=C_SUBTEXT, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, cx + 0.12, cy + 2.15, card_w - 0.24, 0.34, role_note, size=9.5, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.08)
        cx += card_w + gap

    # Bottom Takeaway Callout Banner
    add_rect(slide, 0.60, 5.84, 12.13, 1.04, C_EMERALD_LT, C_EMERALD_BD, 1.4, rounded=True, radius=0.10)
    add_text(slide, 0.84, 5.93, 11.65, 0.28, takeaway_title, size=12.8, color=C_EMERALD, bold=True)
    add_text(slide, 0.84, 6.23, 11.65, 0.58, takeaway_body, size=11.8, color=C_TEXT, line_spacing=1.18)

    add_notes(slide, notes_text)


# ── Main Deck Generator ────────────────────────────────────────────────────
def main():
    logos = ensure_logo_pngs()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =======================================================================
    # SLIDE 1 — HERO TITLE SLIDE
    # =======================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_DARK)
    # Decorative emerald accent stripe on left & bottom
    add_rect(s1, 0, 0, 0.22, 7.5, C_EMERALD_BR, rounded=False)
    add_rect(s1, 0.22, 7.36, 13.113, 0.14, C_EMERALD, rounded=False)

    add_pill(s1, 0.85, 0.72, 4.45, 0.38, "UITM CS259  ·  FINAL YEAR PROJECT OVERVIEW", C_DARK_CARD, C_EMERALD_BR, C_EMERALD, size=10.5, bold=True)
    add_text(
        s1, 0.85, 1.32, 11.6, 1.65,
        "Where Should Malaysians\nPut Their Halal Savings?",
        size=46, color=C_WHITE, bold=True, line_spacing=1.08,
    )
    add_text(
        s1, 0.85, 3.12, 10.8, 0.85,
        "A smart, Shariah-compliant savings planner powered by AI (NSGA-II) —\nbalancing higher yearly profit, fast emergency cash, LHDN tax savings, and Zakat.",
        size=18.5, color=rgb("#CBD5E1"), line_spacing=1.30,
    )

    # 5 Official Instrument Logos in clean white rounded cards
    lx = 0.85
    for code, lbl in [
        ("ASB", "ASB"), ("TH", "Tabung Haji"), ("KWSP", "KWSP Shariah"),
        ("SSPN", "Simpan SSPN"), ("GO+", "TNG GO+"),
    ]:
        add_rect(s1, lx, 4.30, 2.15, 1.36, C_WHITE, C_EMERALD_BD, 1.2, rounded=True, radius=0.10)
        add_picture_fit(s1, logos[code], lx + 0.14, 4.40, 1.87, 0.86)
        add_text(s1, lx + 0.06, 5.28, 2.03, 0.28, lbl, size=11, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER)
        lx += 2.34

    # Author & Supervisor footer bar
    add_rect(s1, 0.85, 6.08, 11.55, 0.92, C_DARK_CARD, rgb("#1E3A5F"), 1.0, rounded=True, radius=0.10)
    add_text(
        s1, 1.12, 6.22, 6.80, 0.66,
        "Presented by:  Muhammad Hafiy Imran Bin Khumaidi (2025189891)\nProgramme:  B.Sc. (Hons.) Intelligent Systems Engineering (CS259)",
        size=12, color=C_WHITE, line_spacing=1.38,
    )
    add_text(
        s1, 7.95, 6.22, 4.20, 0.66,
        "Supervisor:  Professor Dr. Marina binti Yusoff\nFaculty of Computer & Mathematical Sciences, UiTM",
        size=12, color=rgb("#CBD5E1"), align=PP_ALIGN.RIGHT, line_spacing=1.38,
    )
    add_notes(s1, (
        "Assalamualaikum and welcome! Today I want to explain my Final Year Project in plain, everyday terms — "
        "no heavy computer science or finance jargon. Almost every Malaysian Muslim faces the same practical question: "
        "when you save money, how do you split it across ASB, Tabung Haji, KWSP, SSPN, and TNG GO+ so you earn more, "
        "still have emergency cash, save on income tax, and fulfil Zakat properly? My project builds an AI-powered "
        "savings planner to solve exactly that."
    ))

    # =======================================================================
    # SLIDE 2 — THE EVERYDAY PROBLEM
    # =======================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(
        s2, "THE PROBLEM",
        "Imagine You Saved RM 35,000. Where Do You Put It?",
        "Splitting savings across Malaysian Shariah accounts sounds simple — until real-world rules collide.",
        page_num=2,
    )

    cards_s2 = [
        (
            "1", "A Tug-of-War: Profit vs. Cash Access",
            C_BLUE_LT, C_BLUE_BD, C_BLUE,
            "High-earning accounts lock your money away\n(KWSP pays 5.61% but 90% is locked for retirement).\n\nInstant cash accounts pay much less\n(TNG GO+ is 24/7 instant but pays 2.76%).",
            "You can't just chase the highest %!",
        ),
        (
            "2", "Hidden Malaysian Deposit Limits",
            C_AMBER_LT, C_AMBER_BD, C_AMBER,
            "You aren't allowed to put unlimited cash anywhere:\n\n• ASB caps individual holdings at RM 300,000\n• TNG GO+ e-wallet caps balances at RM 20,000\n• SSPN tax relief stops after RM 8,000 / year",
            "Generic calculators ignore these caps!",
        ),
        (
            "3", "Tax Relief & Mandatory 2.5% Zakat",
            C_VIOLET_LT, C_VIOLET_BD, C_VIOLET,
            "Your real take-home return changes with who you are:\n\n• SSPN saves RM 0 if you pay 0% tax, but RM 2,000 if you are in the 25% tax bracket!\n• Savings ≥ RM 25,000 trigger 2.5% Zakat — except Tabung Haji (already paid) & KWSP.",
            "One-size-fits-all advice loses Ringgit!",
        ),
    ]
    cx = 0.60
    for num, h_txt, bg_c, bd_c, acc_c, body_txt, bottom_tag in cards_s2:
        add_rect(s2, cx, 1.82, 3.85, 4.92, C_WHITE, C_BORDER, 1.2, rounded=True, radius=0.06)
        add_rect(s2, cx, 1.82, 3.85, 0.14, acc_c, rounded=False)
        add_pill(s2, cx + 0.24, 2.14, 0.46, 0.46, num, bg_c, acc_c, bd_c, size=16, bold=True)
        add_text(s2, cx + 0.82, 2.12, 2.82, 0.56, h_txt, size=15.5, color=C_TEXT, bold=True)
        add_text(s2, cx + 0.24, 2.84, 3.37, 2.90, body_txt, size=13, color=C_SUBTEXT, line_spacing=1.28)
        add_rect(s2, cx + 0.24, 5.96, 3.37, 0.54, bg_c, bd_c, 1.0, rounded=True, radius=0.18)
        add_text(s2, cx + 0.34, 6.07, 3.17, 0.34, bottom_tag, size=12, color=acc_c, bold=True, align=PP_ALIGN.CENTER)
        cx += 4.14

    add_notes(s2, (
        "Why is this actually a hard problem? Three everyday reasons. First, there is a natural tug-of-war between "
        "growing your money fast and keeping it accessible in an emergency. Second, Malaysian accounts have strict "
        "statutory caps — RM 300,000 for ASB, RM 20,000 for TNG GO+, and RM 8,000 for SSPN tax relief. Third, two "
        "people with different salaries get totally different net returns because of progressive LHDN income tax "
        "and the RM 25,000 Zakat Nisab threshold."
    ))

    # =======================================================================
    # SLIDE 3 — MEET MALAYSIA'S 5 HALAL ACCOUNTS (LOGO SHOWCASE)
    # =======================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3, "THE 5 ACCOUNTS",
        "Meet Malaysia's 5 Popular Shariah Savings Accounts",
        "Based on official 2017–2025 dividends (ASNB, TH, EPF, PTPTN) and 2021–2025 daily yields (TNG GO+).",
        page_num=3,
    )

    inst_cards = [
        ("ASB", "ASB", "5.84% / yr", "Easy (1–3 days)", "Max RM 300,000", "2.5% Zakat applies", "Strong steady dividend\nfor core wealth growth", C_BLUE),
        ("TH", "Tabung Haji", "3.11% / yr", "Easy access", "No account limit", "Zakat ALREADY paid", "Safe pilgrimage savings;\nlowers Zakat drag", C_EMERALD),
        ("KWSP", "KWSP Shariah", "5.61% / yr", "Mostly locked (1/10)", "No account limit", "No Zakat until retired", "High long-term growth\nfor money you can lock", C_AMBER_BR),
        ("SSPN", "Simpan SSPN", "3.76% / yr", "Education lock (2/10)", "Tax relief ≤ RM 8k", "2.5% Zakat applies", "Huge LHDN tax boost for\ntaxpayers up to RM 8k!", C_VIOLET),
        ("GO+", "TNG GO+", "2.76% / yr", "Instant 24/7 (10/10)", "Max RM 20,000", "2.5% Zakat applies", "Emergency daily e-wallet\nwith instant cash-out", C_BLUE),
    ]
    cx = 0.60
    cw = 2.29
    for code, title_i, rate_i, access_i, cap_i, zakat_i, blurb_i, top_c in inst_cards:
        add_rect(s3, cx, 1.78, cw, 5.00, C_WHITE, C_BORDER, 1.2, rounded=True, radius=0.06)
        add_rect(s3, cx, 1.78, cw, 0.12, top_c, rounded=False)
        # Crisp logo container
        add_rect(s3, cx + 0.14, 2.02, cw - 0.28, 1.06, C_WHITE, C_BORDER, 0.8, rounded=True, radius=0.10)
        add_picture_fit(s3, logos[code], cx + 0.20, 2.08, cw - 0.40, 0.94)

        add_text(s3, cx + 0.10, 3.18, cw - 0.20, 0.34, title_i, size=15, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER)
        # Rate big highlight
        add_pill(s3, cx + 0.26, 3.56, cw - 0.52, 0.38, rate_i, C_EMERALD_LT, C_EMERALD, C_EMERALD_BD, size=13, bold=True)

        # 3 clean attribute rows
        add_text(s3, cx + 0.14, 4.08, cw - 0.28, 0.22, "WITHDRAWAL SPEED", size=8.5, color=C_MUTED, bold=True, align=PP_ALIGN.CENTER)
        add_text(s3, cx + 0.14, 4.28, cw - 0.28, 0.28, access_i, size=11.5, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER)

        add_text(s3, cx + 0.14, 4.64, cw - 0.28, 0.22, "ACCOUNT LIMIT", size=8.5, color=C_MUTED, bold=True, align=PP_ALIGN.CENTER)
        add_text(s3, cx + 0.14, 4.84, cw - 0.28, 0.28, cap_i, size=11.5, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER)

        add_text(s3, cx + 0.14, 5.20, cw - 0.28, 0.22, "ZAKAT RULE", size=8.5, color=C_MUTED, bold=True, align=PP_ALIGN.CENTER)
        z_col = C_EMERALD if "ALREADY" in zakat_i or "No Zakat" in zakat_i else C_VIOLET
        add_text(s3, cx + 0.14, 5.40, cw - 0.28, 0.28, zakat_i, size=11, color=z_col, bold=True, align=PP_ALIGN.CENTER)

        # Bottom summary line
        add_rect(s3, cx + 0.14, 5.84, cw - 0.28, 0.80, C_CANVAS, C_BORDER, 0.8, rounded=True, radius=0.10)
        add_text(s3, cx + 0.20, 5.92, cw - 0.40, 0.66, blurb_i, size=10.5, color=C_SUBTEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        cx += cw + 0.17

    add_notes(s3, (
        "Here are the five real Malaysian Shariah accounts modeled in our system. Each plays a different role: "
        "ASB is a high-return everyday workhorse up to RM 300k; Tabung Haji already pays Zakat before giving profit; "
        "KWSP Shariah gives high long-term dividends with Zakat deferred until retirement; Simpan SSPN unlocks LHDN "
        "income tax relief on the first RM 8,000; and TNG GO+ gives instant 24/7 e-wallet cash access up to RM 20k."
    ))

    # =======================================================================
    # SLIDE 4 — WHY SIMPLE GUESSING / EQUAL SPLITTING FAILS
    # =======================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(
        s4, "WHY WE NEED SMART OPTIMISATION",
        "What Happens If You Just Split Equally (20% Each)?",
        "A common rule of thumb is 'put 20% in each account' — here is why that backfires in Malaysia.",
        page_num=4,
    )

    mistakes = [
        (
            "Fresh Grad (RM 5,000 · 0% Tax)",
            "Locks RM 1,000 for ZERO Tax Benefit",
            "Equal splitting puts RM 1,000 into SSPN even though Aiman pays 0% income tax — locking emergency cash while earning lower return (3.76% vs 5.84% ASB).",
            "Lost return: −1.14% every year",
            C_AMBER, C_AMBER_LT, C_AMBER_BD,
        ),
        (
            "Working Adult (RM 35,000 · 6% Tax)",
            "Misses LHDN Tax Savings & Pays More Zakat",
            "Putting 20% (RM 7,000) into SSPN leaves RM 1,000 of tax relief unused (losing RM 60 cash) and parks RM 7,000 in low-yield GO+ paying 2.5% Zakat.",
            "Lower return AND lower cash access",
            C_AMBER, C_AMBER_LT, C_AMBER_BD,
        ),
        (
            "High Saver (RM 450,000 · 25% Tax)",
            "ILLEGAL Wallet Overflow (+RM 70,000 Over Cap!)",
            "Putting 20% into TNG GO+ tries to deposit RM 90,000 — breaking BNM's RM 20,000 e-wallet cap by 350%! It also traps RM 82,000 in SSPN earning zero extra tax relief.",
            "Breaks BNM cap · Loses RM 5,330 / yr",
            C_RED, C_RED_LT, C_RED_BD,
        ),
    ]
    my = 1.82
    for who, headline, desc, impact, acc_c, bg_c, bd_c in mistakes:
        add_rect(s4, 0.60, my, 12.13, 1.52, C_WHITE, C_BORDER, 1.2, rounded=True, radius=0.08)
        add_rect(s4, 0.60, my, 0.16, 1.52, acc_c, rounded=False)
        add_pill(s4, 0.96, my + 0.18, 3.15, 0.32, who, bg_c, acc_c, bd_c, size=10.5, bold=True)
        add_text(s4, 0.96, my + 0.56, 7.80, 0.34, headline, size=15.5, color=C_TEXT, bold=True)
        add_text(s4, 0.96, my + 0.92, 7.90, 0.52, desc, size=12, color=C_SUBTEXT, line_spacing=1.18)
        add_rect(s4, 9.15, my + 0.34, 3.32, 0.84, bg_c, bd_c, 1.2, rounded=True, radius=0.14)
        add_text(s4, 9.25, my + 0.44, 3.12, 0.64, impact, size=13, color=acc_c, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        my += 1.72

    add_notes(s4, (
        "Many beginners think: 'To stay safe, I'll just divide my savings equally across all 5 accounts.' "
        "When we tested that equal 20% strategy across three Malaysian profiles, it failed every single time: "
        "the fresh grad locks money for zero tax benefit, the working adult under-uses LHDN tax relief, and the "
        "RM 450,000 saver violates Bank Negara's RM 20,000 e-wallet cap by RM 70,000 while losing over RM 5,300 a year!"
    ))

    # =======================================================================
    # SLIDE 5 — HOW OUR AI (NSGA-II) WORKS IN PLAIN ENGLISH
    # =======================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(
        s5, "HOW THE AI WORKS (NO MATH NEEDED!)",
        "NSGA-II: Think of It as 'Survival of the Smartest Savings Plans'",
        "Instead of guessing one rigid formula, our AI tests 20,000 combinations in ~2.2 seconds to find the best trade-offs.",
        page_num=5,
    )

    steps_s5 = [
        ("STEP 1", "Create 100 Candidate Plans", C_BLUE, C_BLUE_LT, C_BLUE_BD,
         "Start with 100 different ways to split your Ringgit across ASB, TH, KWSP, SSPN, and GO+ — always adding up to 100%."),
        ("STEP 2", "Score Every Plan Fairly", C_VIOLET, C_VIOLET_LT, C_VIOLET_BD,
         "For each plan, calculate:\n• Real take-home profit (after LHDN tax relief & 2.5% Zakat)\n• How fast you can withdraw cash\n• Automatic penalty if ANY cap is broken"),
        ("STEP 3", "Evolve Winners (200 Rounds)", C_AMBER, C_AMBER_LT, C_AMBER_BD,
         "Like natural evolution, keep the strongest plans, blend their best ideas together, and tweak amounts slightly — repeating 200 times."),
        ("STEP 4", "Pick Your Comfort Level", C_EMERALD, C_EMERALD_LT, C_EMERALD_BD,
         "You get a menu of 100 winning plans (the 'Pareto Frontier') — simply tap Grow Faster, Balanced, or Easy Cash!"),
    ]
    sx = 0.60
    sw = 2.84
    for idx, (st_lbl, st_title, acc_c, bg_c, bd_c, st_body) in enumerate(steps_s5):
        add_rect(s5, sx, 1.90, sw, 3.65, C_WHITE, C_BORDER, 1.2, rounded=True, radius=0.07)
        add_rect(s5, sx, 1.90, sw, 0.12, acc_c, rounded=False)
        add_pill(s5, sx + 0.22, 2.20, 1.05, 0.32, st_lbl, bg_c, acc_c, bd_c, size=10.5, bold=True)
        add_text(s5, sx + 0.22, 2.66, sw - 0.44, 0.56, st_title, size=15.5, color=C_TEXT, bold=True)
        add_text(s5, sx + 0.22, 3.30, sw - 0.44, 2.05, st_body, size=12.5, color=C_SUBTEXT, line_spacing=1.26)
        # Arrow between steps
        if idx < 3:
            arr = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + sw + 0.05), Inches(3.55), Inches(0.17), Inches(0.28))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_EMERALD_BR
            arr.line.fill.background()
        sx += sw + 0.26

    # Bottom plain-English summary bar
    add_rect(s5, 0.60, 5.82, 12.13, 1.02, C_DARK, C_EMERALD, 1.5, rounded=True, radius=0.10)
    add_text(
        s5, 0.90, 5.96, 11.53, 0.74,
        "Why NSGA-II instead of a normal calculator?\nNormal calculators only give ONE answer and break when rules have sudden jumps (like RM 8k tax caps or RM 25k Zakat). NSGA-II handles every jump cleanly and lets YOU choose your own balance of profit vs. cash access.",
        size=12.5, color=C_WHITE, line_spacing=1.25,
    )
    add_notes(s5, (
        "So how does our Intelligent System — called NSGA-II — actually work? You don't need to know any equations. "
        "Think of it like natural evolution running at super-speed. In just 2.2 seconds, it tests 20,000 candidate "
        "savings splits, eliminates any plan that breaks Malaysian limits, and hands you a menu of 100 best choices "
        "ranging from maximum yearly profit to maximum instant cash access."
    ))

    # =======================================================================
    # SLIDE 6 — REAL-LIFE EXAMPLE 1: AIMAN (B40, RM 5,000)
    # =======================================================================
    build_persona_slide(
        prs, logos, page_num=6,
        kicker="REAL-LIFE EXAMPLE 1",
        title="Aiman — Fresh Graduate Saving RM 5,000",
        subtitle="Young urban earner (B40) · Monthly income RM 1,200 · 0% income tax · Balanced preference",
        profile_badge="AIMAN · B40 PROFILE",
        profile_lines="Total Savings:  RM 5,000\nTax: 0%  ·  Zakat: Exempt (< RM 25k)",
        kpis=[
            ("NET YEARLY RETURN", "5.35%", "+RM 268 / yr profit", C_EMERALD_LT, C_EMERALD_BD, C_EMERALD),
            ("CASH ACCESS SCORE", "7.5 / 10", "Easy emergency access", C_BLUE_LT, C_BLUE_BD, C_BLUE),
            ("TAX & ZAKAT", "RM 0 / RM 0", "100% rule compliant", C_WHITE, C_BORDER, C_TEXT),
        ],
        allocations=[
            ("ASB", "ASB", "RM 4,208", "84.2% of savings", 0.842, "Main profit engine\n(5.84% / yr, easy access)", True),
            ("GO+", "TNG GO+", "RM 792", "15.8% of savings", 0.158, "Instant 24/7 emergency\ne-wallet cash buffer", True),
            ("TH", "Tabung Haji", "RM 0", "0.0%", 0.0, "Skipped — ASB pays\nmore with same access", False),
            ("KWSP", "KWSP Shariah", "RM 0", "0.0%", 0.0, "Skipped — avoids locking\nyoung saver's funds", False),
            ("SSPN", "Simpan SSPN", "RM 0", "0.0%", 0.0, "Skipped — 0% tax means\nRM 0 LHDN tax bonus", False),
        ],
        takeaway_title="What Did the AI Automatically Discover for Aiman?",
        takeaway_body=(
            "Because Aiman pays 0% tax and holds less than RM 25,000 (no Zakat), putting money into locked SSPN or KWSP "
            "gives zero extra advantage. The AI automatically focuses 100% of his RM 5,000 into ASB + TNG GO+ — earning "
            "+1.14% more every year than splitting equally!"
        ),
        notes_text=(
            "Let's look at three realistic Malaysians. First is Aiman, a fresh graduate with RM 5,000 saved and 0% tax. "
            "Look how intuitive the AI's plan is: RM 4,208 in ASB for strong 5.84% dividends and RM 792 in TNG GO+ for "
            "instant cash emergencies. It automatically puts RM 0 into SSPN because Aiman gets zero tax relief at 0% tax."
        ),
    )

    # =======================================================================
    # SLIDE 7 — REAL-LIFE EXAMPLE 2: FARAH (M40, RM 35,000)
    # =======================================================================
    build_persona_slide(
        prs, logos, page_num=7,
        kicker="REAL-LIFE EXAMPLE 2",
        title="Farah — Working Adult Saving RM 35,000",
        subtitle="Mid-career professional (M40) · Monthly income RM 4,500 · 6% income tax · Balanced preference",
        profile_badge="FARAH · M40 PROFILE",
        profile_lines="Total Savings:  RM 35,000\nTax: 6%  ·  Zakat: Active (≥ RM 25k)",
        kpis=[
            ("NET YEARLY RETURN", "4.22%", "+RM 1,476 / yr (+0.44% vs AKPK)", C_EMERALD_LT, C_EMERALD_BD, C_EMERALD),
            ("LHDN TAX SAVED", "RM 470", "98% of max RM 480 cap", C_VIOLET_LT, C_VIOLET_BD, C_VIOLET),
            ("ANNUAL ZAKAT", "RM 870", "Fully accounted for", C_WHITE, C_BORDER, C_TEXT),
        ],
        allocations=[
            ("ASB", "ASB", "RM 26,950", "77.0% of savings", 0.770, "High-yield core growth\nwith easy 1–3 day access", True),
            ("SSPN", "Simpan SSPN", "RM 7,833", "22.4% of savings", 0.224, "Hits the RM 8,000 tax\nsweet spot (RM 470 saved!)", True),
            ("TH", "Tabung Haji", "RM 147", "0.4%", 0.004, "Small Zakat-paid\nsavings reserve", False),
            ("KWSP", "KWSP Shariah", "RM 35", "0.1%", 0.001, "Kept tiny to preserve\nmid-career liquidity", False),
            ("GO+", "TNG GO+", "RM 35", "0.1%", 0.001, "ASB already covers\nbalanced cash needs", False),
        ],
        takeaway_title="What Did the AI Automatically Discover for Farah?",
        takeaway_body=(
            "At 6% income tax, the first RM 8,000 in SSPN jumps from 3.76% to 7.26% net yield! The AI puts RM 7,833 right "
            "up to the RM 8,000 tax-relief cliff (never wasting Ringgit above RM 8k) and parks the rest in ASB — beating "
            "standard AKPK rules by +0.44% p.a. (+RM 155/yr)!"
        ),
        notes_text=(
            "Next is Farah, a working M40 executive saving RM 35,000 in the 6% tax bracket. Now two new rules turn on: "
            "2.5% Zakat applies because she is above RM 25,000, AND SSPN gives her 6% LHDN tax relief up to RM 8,000. "
            "The AI immediately spots that sweet spot: RM 7,833 into SSPN to save RM 470 in tax, and RM 26,950 into ASB."
        ),
    )

    # =======================================================================
    # SLIDE 8 — REAL-LIFE EXAMPLE 3: ENCIK RAZAK (T20, RM 450,000)
    # =======================================================================
    build_persona_slide(
        prs, logos, page_num=8,
        kicker="REAL-LIFE EXAMPLE 3",
        title="Encik Razak — High Saver With RM 450,000",
        subtitle="Senior manager (T20) · Monthly income RM 18,000 · 25% income tax · Balanced preference",
        profile_badge="ENCIK RAZAK · T20 PROFILE",
        profile_lines="Total Savings:  RM 450,000\nTax: 25%  ·  All Caps & Zakat Active",
        kpis=[
            ("NET YEARLY PROFIT", "+RM 19,552", "4.35% p.a. (+RM 5,330 vs 1/N)", C_EMERALD_LT, C_EMERALD_BD, C_EMERALD),
            ("LHDN TAX SAVED", "RM 2,000", "100% of max tax relief!", C_VIOLET_LT, C_VIOLET_BD, C_VIOLET),
            ("CAP VIOLATIONS", "ZERO (0)", "ASB ≤ 300k · GO+ ≤ 20k", C_BLUE_LT, C_BLUE_BD, C_BLUE),
        ],
        allocations=[
            ("ASB", "ASB", "RM 296,191", "65.8% of savings", 0.658, "Stops safely under the\nRM 300,000 ASB cap!", True),
            ("KWSP", "KWSP Shariah", "RM 121,109", "26.9% of savings", 0.269, "5.61% growth with\nZakat deferred!", True),
            ("TH", "Tabung Haji", "RM 24,522", "5.4% of savings", 0.054, "Easy access & Zakat\nalready paid by TH", True),
            ("SSPN", "Simpan SSPN", "RM 8,079", "1.8% of savings", 0.018, "Captures FULL RM 2,000\ntax saving (26.3% yield!)", True),
            ("GO+", "TNG GO+", "RM 98", "0.02%", 0.0002, "Safely under RM 20k\nBNM e-wallet limit", False),
        ],
        takeaway_title="What Did the AI Automatically Discover for Encik Razak?",
        takeaway_body=(
            "The AI fills ASB safely under RM 300k, locks in the full RM 2,000 SSPN tax saving (26.26% effective net yield on "
            "those RM 8k!), and shifts overflow into Zakat-advantaged KWSP & Tabung Haji — beating AKPK by +RM 3,587/yr with zero cap breaches!"
        ),
        notes_text=(
            "Finally, Encik Razak has RM 450,000 in the 25% tax bracket — triggering EVERY single Malaysian limit at once. "
            "Watch what the AI does automatically: RM 296k in ASB safely under the RM 300k cap; RM 8k in SSPN locking in "
            "RM 2,000 of tax savings; RM 121k in Zakat-deferred KWSP; and RM 24.5k in Zakat-paid Tabung Haji. That earns "
            "RM 19,552 net profit per year — RM 5,330 more than equal splitting and RM 3,587 more than AKPK rules!"
        ),
    )

    # =======================================================================
    # SLIDE 9 — LIVE WEB APP: SIMPLE PLANNER (BUILT FOR EVERYONE)
    # =======================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(
        s9, "THE WEB PROTOTYPE",
        "Designed for Everyone — Zero Finance or CS Jargon Needed",
        "Our Simple Planner turns complex NSGA-II mathematics into familiar logos and plain Ringgit cards.",
        page_num=9,
    )

    # Left: 3 simple feature cards
    feats_s9 = [
        ("1. Enter 2 Simple Numbers", "Type your total savings (RM) and monthly income — or tap one of the 3 Malaysian preset examples.", C_EMERALD),
        ("2. Pick Your Comfort Goal", "Choose Grow faster, Balanced, or Easy cash. No need to understand Pareto frontiers or TOPSIS weights!", C_BLUE),
        ("3. See Exact Ringgit & Logos", "Instantly view how many Ringgit to put in ASB, KWSP, Tabung Haji, SSPN, and TNG GO+ — with 100% cap checks.", C_VIOLET),
    ]
    fy = 1.80
    for ft_title, ft_desc, acc_c in feats_s9:
        add_rect(s9, 0.60, fy, 4.35, 1.54, C_WHITE, C_BORDER, 1.2, rounded=True, radius=0.08)
        add_rect(s9, 0.60, fy, 0.14, 1.54, acc_c, rounded=False)
        add_text(s9, 0.90, fy + 0.16, 3.88, 0.34, ft_title, size=14.5, color=C_TEXT, bold=True)
        add_text(s9, 0.90, fy + 0.54, 3.88, 0.88, ft_desc, size=12, color=C_SUBTEXT, line_spacing=1.24)
        fy += 1.72

    # Right: Real live Retina screenshot of Simple Planner inside sleek browser frame
    add_rect(s9, 5.20, 1.78, 7.53, 5.06, C_WHITE, C_EMERALD_BD, 1.6, rounded=True, radius=0.04)
    add_picture_fit(s9, FIG_DIR / "UI_Simple_Planner.png", 5.28, 1.84, 7.37, 4.94)

    add_notes(s9, (
        "Most AI research stays trapped inside code scripts that everyday people can't use. So we built a friendly "
        "3-page Streamlit web app. On the default Simple Planner page shown here, anyone can type their savings, tap "
        "Balanced, and immediately see exact Ringgit amounts under each familiar Malaysian logo — plus a plain-English "
        "explanation of why each account was chosen."
    ))

    # =======================================================================
    # SLIDE 10 — INSIDE THE APP: INSTRUMENTS GUIDE + TECHNICAL LAB
    # =======================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(
        s10, "TWO MORE VIEWS IN ONE APP",
        "Learn the 5 Accounts in 30 Seconds — Or Explore the Full AI Lab",
        "Top navigation switches seamlessly between beginner guidance and researcher-grade NSGA-II analytics.",
        page_num=10,
    )

    # Left Card: Instruments Guide
    add_rect(s10, 0.60, 1.78, 5.90, 5.06, C_WHITE, C_BORDER, 1.2, rounded=True, radius=0.05)
    add_pill(s10, 0.82, 1.92, 2.25, 0.30, "FOR BEGINNERS", C_BLUE_LT, C_BLUE, C_BLUE_BD, size=10)
    add_text(s10, 3.18, 1.92, 3.10, 0.30, "Instruments Guide", size=14, color=C_TEXT, bold=True, align=PP_ALIGN.RIGHT)
    add_picture_fit(s10, FIG_DIR / "UI_Instruments_Guide.png", 0.74, 2.30, 5.62, 4.02)
    add_text(s10, 0.82, 6.40, 5.46, 0.36, "Visual cheat sheet of yields, withdrawal speed, Zakat & Malaysian limits.", size=11, color=C_SUBTEXT, align=PP_ALIGN.CENTER)

    # Right Card: Technical Lab
    add_rect(s10, 6.83, 1.78, 5.90, 5.06, C_WHITE, C_BORDER, 1.2, rounded=True, radius=0.05)
    add_pill(s10, 7.05, 1.92, 2.55, 0.30, "FOR RESEARCHERS & VIVA", C_EMERALD_LT, C_EMERALD, C_EMERALD_BD, size=10)
    add_text(s10, 9.65, 1.92, 2.86, 0.30, "Technical Lab (NSGA-II)", size=14, color=C_TEXT, bold=True, align=PP_ALIGN.RIGHT)
    add_picture_fit(s10, FIG_DIR / "Figure_4_9.png", 6.97, 2.30, 5.62, 4.02)
    add_text(s10, 7.05, 6.40, 5.46, 0.36, "Interactive 2D Pareto curve, AKPK & 1/N markers, quality metrics & CSV export.", size=11, color=C_SUBTEXT, align=PP_ALIGN.CENTER)

    add_notes(s10, (
        "Alongside the Simple Planner, the top bar offers two more pages. Beginners can click Instruments Guide to learn "
        "how all 5 Malaysian accounts work in 30 seconds. Meanwhile, lecturers, examiners, or finance-savvy users can click "
        "Technical Lab to inspect the full 100-point Pareto curve, compare against AKPK and Naive 1/N, and export CSV tables."
    ))

    # =======================================================================
    # SLIDE 11 — PROOF IT WORKS (TRUSTWORTHY VERIFICATION)
    # =======================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(
        s11, "VERIFIED & TRUSTWORTHY",
        "How Do We Know the AI's Recommendations Are Accurate?",
        "Every number, persona, and algorithm output was rigorously cross-checked against official sources and math benchmarks.",
        page_num=11,
    )

    proof_grid = [
        ("100%", "Rule & Limit Compliance", "300 / 300 AI portfolios obey every Malaysian cap, tax rule, and Zakat threshold — 6/6 automated boundary tests & 111/111 code tests PASS.", C_EMERALD, C_EMERALD_LT, C_EMERALD_BD),
        ("99.2%–99.9%", "Close to Math Perfection", "Verified against an exact mathematical LP solver (HiGHS): our NSGA-II frontier captures 99.21% to 99.88% of the theoretical maximum area!", C_BLUE, C_BLUE_LT, C_BLUE_BD),
        ("+0.80–2.43%", "Beats AKPK & Equal Split", "Delivers higher net post-Zakat returns than Naive 1/N and AKPK rules across M40 & T20 profiles — without breaking BNM's RM 20k e-wallet cap.", C_VIOLET, C_VIOLET_LT, C_VIOLET_BD),
        ("~2.2 Seconds", "Fast & Grounded in Real Data", "Uses official 2017–2025 ASNB, TH, EPF/DOSM, PTPTN, and Principal yields plus DOSM B40/M40/T20 income benchmarks & YA 2023–2025 LHDN brackets.", C_AMBER, C_AMBER_LT, C_AMBER_BD),
    ]
    positions = [(0.60, 1.82), (6.83, 1.82), (0.60, 4.44), (6.83, 4.44)]
    for (big_stat, p_title, p_desc, acc_c, bg_c, bd_c), (px, py) in zip(proof_grid, positions):
        add_rect(s11, px, py, 5.90, 2.36, C_WHITE, C_BORDER, 1.2, rounded=True, radius=0.07)
        add_rect(s11, px, py, 5.90, 0.12, acc_c, rounded=False)
        add_rect(s11, px + 0.24, py + 0.34, 2.25, 0.68, bg_c, bd_c, 1.2, rounded=True, radius=0.14)
        add_text(s11, px + 0.28, py + 0.42, 2.17, 0.52, big_stat, size=20, color=acc_c, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s11, px + 2.66, py + 0.38, 3.04, 0.58, p_title, size=15.5, color=C_TEXT, bold=True, valign=MSO_ANCHOR.MIDDLE)
        add_text(s11, px + 0.24, py + 1.18, 5.42, 1.04, p_desc, size=12.2, color=C_SUBTEXT, line_spacing=1.24)

    add_notes(s11, (
        "A fair question anyone should ask about an AI financial tool is: 'How do we trust its outputs?' "
        "We verified it four ways: 100% of 300 generated portfolios passed all statutory cap checks and 111 automated tests; "
        "an independent exact mathematical solver confirmed NSGA-II reaches 99.2% to 99.9% of theoretical optimality; "
        "it consistently outperforms Naive 1/N and AKPK rules; and every yield, income tier, and tax rate comes directly "
        "from official Malaysian institutional reports."
    ))

    # =======================================================================
    # SLIDE 12 — CONCLUSION & LIVE DEMO / Q&A
    # =======================================================================
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, C_DARK)
    add_rect(s12, 0, 0, 0.22, 7.5, C_EMERALD_BR, rounded=False)
    add_rect(s12, 0.22, 7.36, 13.113, 0.14, C_EMERALD, rounded=False)

    add_pill(s12, 0.85, 0.68, 3.30, 0.36, "KEY TAKEAWAYS & LIVE DEMO", C_DARK_CARD, C_EMERALD_BR, C_EMERALD, size=10.5, bold=True)
    add_text(s12, 0.85, 1.24, 11.6, 0.80, "Smart Shariah Wealth Planning — Made Simple.", size=36, color=C_WHITE, bold=True)

    takeaways = [
        ("01", "Tailored to Malaysia", "Models real ASB, Tabung Haji, KWSP Shariah, Simpan SSPN, and TNG GO+ rules — including caps, LHDN tax relief, and 2.5% Nisab Zakat."),
        ("02", "100 Choices, Not 1 Guess", "AI (NSGA-II) generates 100 compliant trade-off plans in ~2.2 seconds so every saver picks their own profit vs. cash-access comfort level."),
        ("03", "Built for Real People", "A clean, web-deployable Streamlit app that turns intelligent systems research into an everyday tool anyone can understand in 30 seconds."),
    ]
    tx = 0.85
    for num, t_h, t_b in takeaways:
        add_rect(s12, tx, 2.30, 3.65, 2.55, C_DARK_CARD, rgb("#1E3A5F"), 1.2, rounded=True, radius=0.08)
        add_text(s12, tx + 0.26, 2.48, 0.90, 0.44, num, size=22, color=C_EMERALD_BR, bold=True)
        add_text(s12, tx + 0.26, 2.96, 3.13, 0.44, t_h, size=16, color=C_WHITE, bold=True)
        add_text(s12, tx + 0.26, 3.44, 3.13, 1.26, t_b, size=12.5, color=rgb("#CBD5E1"), line_spacing=1.28)
        tx += 3.95

    # Bottom Q&A + Live App Banner
    add_rect(s12, 0.85, 5.24, 11.55, 1.66, rgb("#064E3B"), C_EMERALD_BR, 1.5, rounded=True, radius=0.10)
    add_text(
        s12, 1.18, 5.40, 6.90, 0.52,
        "Terima Kasih  ·  Thank You!",
        size=28, color=C_WHITE, bold=True,
    )
    add_text(
        s12, 1.18, 5.96, 6.90, 0.78,
        "Questions & Live Web App Demo\nMuhammad Hafiy Imran Bin Khumaidi (2025189891)  ·  UiTM CS259",
        size=13.5, color=rgb("#D1FAE5"), bold=False, line_spacing=1.32,
    )
    add_rect(s12, 8.20, 5.42, 3.92, 1.28, C_WHITE, C_EMERALD_BD, 1.0, rounded=True, radius=0.12)
    tb_live = add_text(
        s12, 8.32, 5.50, 3.68, 1.12,
        "Try the Live Web App Now:\nhafymranfypportfoliooptimizer.streamlit.app\ngithub.com/fymran/fyp_portfolio_optimizer",
        size=10.8, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.32,
    )
    # Add clickable hyperlinks on the URL lines in PowerPoint
    tb_live.text_frame.paragraphs[1].runs[0].font.color.rgb = C_EMERALD
    tb_live.text_frame.paragraphs[1].runs[0].hyperlink.address = "https://hafymranfypportfoliooptimizer.streamlit.app/"
    tb_live.text_frame.paragraphs[2].runs[0].font.color.rgb = C_BLUE
    tb_live.text_frame.paragraphs[2].runs[0].hyperlink.address = "https://github.com/fymran/fyp_portfolio_optimizer"

    add_notes(s12, (
        "To wrap up: this project combines official Malaysian Shariah finance rules with NSGA-II artificial intelligence "
        "to help everyday Malaysians earn more, stay 100% cap- and Zakat-compliant, and pick a plan matching their cash "
        "needs — all through a beginner-friendly web app. Thank you for listening, and I'd love to show you a live demo "
        "or answer any questions!"
    ))

    prs.save(str(OUT_PPTX))
    print(f"SUCCESS: Generated {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
