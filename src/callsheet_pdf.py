"""
callsheet_pdf.py — print-ready PDF call sheet (A4, one or two pages).

Cinematic-but-legible design: dark masthead with the amber accent used across
the dashboard, warm-paper meta grid, mono scene blocks, red/green safety gates.
Deterministic — everything is pulled from the same dataset as the text sheet
(src/compute.py: call_sheet_text) plus any unit notes the user saved.

Usage:
    from callsheet_pdf import build_callsheet_pdf, callsheet_filename
    pdf_bytes = build_callsheet_pdf(data, day_num, notes=["Rain rig rehearsal 16:30"])
"""
from __future__ import annotations

import os
import re
from datetime import date, datetime, timedelta

from fpdf import FPDF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTS = os.path.join(ROOT, "assets", "fonts")

DARK = (24, 24, 30)          # masthead
PANEL = (247, 246, 242)      # warm paper
PANEL_2 = (240, 239, 233)    # slightly darker paper
LINE = (224, 222, 215)       # hairline rules
INK = (34, 34, 36)           # body text
MUTED = (112, 110, 102)      # captions
AMBER = (191, 120, 26)       # amber accent on paper (print-safe)
AMBER_ON_DARK = (255, 179, 71)
IVORY = (240, 236, 228)      # text on masthead
IVORY_DIM = (168, 166, 158)
RED = (176, 58, 46)
GREEN = (34, 120, 66)

PAGE_W, PAGE_H = 210, 297
MARGIN = 12
CONTENT_W = PAGE_W - 2 * MARGIN  # 186


def _fmt_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return d.strftime("%a, %-d %b %Y")


def _call_minus_90(call: str) -> str:
    m = re.match(r"^(\d{1,2}):(\d{2})$", (call or "").strip())
    if not m:
        return "TBC"
    t = datetime(2026, 1, 1, int(m.group(1)), int(m.group(2))) - timedelta(minutes=90)
    return t.strftime("%H:%M")


def _first_shot(call: str, kind: str) -> str:
    m = re.match(r"^(\d{1,2}):(\d{2})$", (call or "").strip())
    if not m:
        return "TBC"
    base = datetime(2026, 1, 1, int(m.group(1)), int(m.group(2)))
    est = base + timedelta(minutes=105 if (kind or "").lower() == "night" else 90)
    return "~" + est.strftime("%H:%M")


def callsheet_filename(data: dict, day_num: int) -> str:
    day = next((d for d in data["days"] if d["day"] == day_num), None)
    suffix = day["date"] if day else "day"
    return f"CALLSHEET-Day{day_num}-{suffix}.pdf"


class _Sheet(FPDF):
    def __init__(self, data, day, notes):
        super().__init__("P", "mm", "A4")
        self._data, self._day, self._notes = data, day, notes or []
        self.set_auto_page_break(auto=True, margin=14)
        self.set_margins(MARGIN, MARGIN, MARGIN)
        self.add_font("Sans", "", os.path.join(FONTS, "DejaVuSans.ttf"))
        self.add_font("Sans", "B", os.path.join(FONTS, "DejaVuSans-Bold.ttf"))
        self.add_font("Mono", "", os.path.join(FONTS, "DejaVuSansMono.ttf"))
        self.add_font("Mono", "B", os.path.join(FONTS, "DejaVuSansMono-Bold.ttf"))
        self.alias_nb_pages()

    # ── chrome ──────────────────────────────────────────────────────────
    def footer(self):
        self.set_y(-10)
        self.set_draw_color(*LINE)
        self.set_line_width(0.3)
        self.line(MARGIN, self.get_y(), PAGE_W - MARGIN, self.get_y())
        self.set_y(-8.5)
        self.set_font("Mono", "", 6.4)
        self.set_text_color(*MUTED)
        prod = self._data["production"]
        self.set_x(MARGIN)
        self.cell(0, 4, f"{prod['title']}  ·  CALL SHEET  ·  DAY {self._day['day']}/{prod['totalShootDays']}  ·  {prod['studio'].upper()}", align="L")
        self.set_x(MARGIN)
        self.cell(0, 4, f"PAGE {self.page_no()} / {{nb}}", align="R")

    # ── atoms ───────────────────────────────────────────────────────────
    def section(self, label: str):
        self.ln(4.2)
        y = self.get_y()
        self.set_fill_color(*AMBER)
        self.rect(MARGIN, y + 0.6, 2.6, 4.6, style="F")
        self.set_x(MARGIN + 5)
        self.set_font("Sans", "B", 10.5)
        self.set_text_color(*INK)
        self.cell(0, 6, label.upper())
        self.ln(7.2)
        self.set_draw_color(*LINE)
        self.set_line_width(0.3)
        self.line(MARGIN, self.get_y(), PAGE_W - MARGIN, self.get_y())
        self.ln(2.2)

    def hairline(self):
        self.set_draw_color(*LINE)
        self.set_line_width(0.22)
        self.line(MARGIN, self.get_y(), PAGE_W - MARGIN, self.get_y())
        self.ln(2.2)

    def kv_cell(self, x, y, w, label, value, value_size=12.5):
        self.set_xy(x, y)
        self.set_font("Mono", "", 6.6)
        self.set_text_color(*MUTED)
        self.cell(w, 4, label.upper())
        self.set_xy(x, y + 4.3)
        self.set_font("Sans", "B", value_size)
        self.set_text_color(*INK)
        self.cell(w, 6.5, str(value))

    def mast(self, day_full):
        prod = self._data["production"]
        x0, y0 = MARGIN, MARGIN
        h = 33
        self.set_fill_color(*DARK)
        self.rect(x0, y0, CONTENT_W, h, style="F")
        # amber kicker
        self.set_xy(x0 + 6, y0 + 4.5)
        self.set_font("Mono", "B", 7.2)
        self.set_text_color(*AMBER_ON_DARK)
        self.cell(120, 4, f"{prod['studio'].upper()}  ·  {prod['genre'].upper()}")
        # right block: DAY badge
        self.set_xy(x0 + CONTENT_W - 52, y0 + 3.2)
        self.set_font("Sans", "B", 21)
        self.set_text_color(*IVORY)
        self.cell(46, 10, f"DAY {self._day['day']:02d}", align="R")
        self.set_xy(x0 + CONTENT_W - 52, y0 + 12.6)
        self.set_font("Mono", "B", 8)
        self.set_text_color(*AMBER_ON_DARK)
        self.cell(46, 5, f"OF {prod['totalShootDays']} SHOOT DAYS", align="R")
        # title
        self.set_xy(x0 + 6, y0 + 9.5)
        self.set_font("Sans", "B", 21.5)
        self.set_text_color(*IVORY)
        self.cell(130, 11, prod["title"])
        # sub line
        self.set_xy(x0 + 6, y0 + 21.5)
        self.set_font("Sans", "", 8.2)
        self.set_text_color(*IVORY_DIM)
        sub = f"{_fmt_date(self._day['date'])}  ·  {self._day['weekday'].upper()}  ·  {('NIGHT' if self._day['kind'] == 'night' else self._day['kind'].upper())} SHOOT  ·  {prod['unit'].upper()}"
        self.cell(130, 5, sub)
        # amber underline
        self.set_fill_color(*AMBER)
        self.rect(x0, y0 + h, CONTENT_W, 1.6, style="F")
        self.set_y(y0 + h + 1.6)
        self.ln(3)

    def meta_grid(self, day_full):
        d = self._day
        cell_w = CONTENT_W / 3
        y = self.get_y()
        grid_h = 19.5
        self.set_fill_color(*PANEL)
        self.rect(MARGIN, y, CONTENT_W, grid_h, style="F")
        # vertical separators
        self.set_draw_color(*LINE)
        self.set_line_width(0.3)
        for i in (1, 2):
            self.line(MARGIN + i * cell_w, y + 3.5, MARGIN + i * cell_w, y + grid_h - 3.5)
        self.kv_cell(MARGIN + 4, y + 2.6, cell_w - 8, "Crew call", d["call"], 13)
        self.kv_cell(MARGIN + cell_w + 4, y + 2.6, cell_w - 8, "First shot", _first_shot(d["call"], d["kind"]), 13)
        self.kv_cell(MARGIN + 2 * cell_w + 4, y + 2.6, cell_w - 8, "Wrap (est)", d["wrap"], 13)
        self.set_y(y + grid_h + 3.2)

        # location strip
        loc = day_full.get("location") or {}
        y = self.get_y()
        self.set_fill_color(*PANEL_2)
        self.rect(MARGIN, y, CONTENT_W, 12.5, style="F")
        self.set_xy(MARGIN + 4, y + 1.8)
        self.set_font("Mono", "", 6.6)
        self.set_text_color(*MUTED)
        self.cell(30, 4, "LOCATION")
        self.set_xy(MARGIN + 4, y + 5.6)
        self.set_font("Sans", "B", 9.2)
        self.set_text_color(*INK)
        self.cell(CONTENT_W - 8, 5, loc.get("name", "TBC"))
        if loc.get("notes"):
            self.set_xy(MARGIN + 4, y + 10.4)
            self.set_font("Sans", "", 6.6)
            self.set_text_color(*MUTED)
            self.cell(CONTENT_W - 8, 4, loc["notes"])
            self.set_y(y + 15.2)
        else:
            self.set_y(y + 13.5)
        self.ln(1.2)

        # weather strip
        wx = day_full.get("weather")
        y = self.get_y()
        self.set_fill_color(*PANEL)
        self.rect(MARGIN, y, CONTENT_W, 11, style="F")
        self.set_xy(MARGIN + 4, y + 1.8)
        self.set_font("Mono", "", 6.6)
        self.set_text_color(*MUTED)
        self.cell(30, 4, "WEATHER")
        self.set_xy(MARGIN + 4, y + 5.4)
        self.set_font("Sans", "B", 9.2)
        self.set_text_color(*INK)
        if wx:
            wx_line = f"{wx['condition']}  ·  {wx['tempC']}°C  ·  rain {wx['rainPct']}%"
            self.cell(CONTENT_W - 8, 5, wx_line)
        else:
            self.cell(CONTENT_W - 8, 5, "TBC — check IMD before company move")
        self.set_y(y + 12.2)
        if wx and wx["rainPct"] >= 30:
            self.set_x(MARGIN + 4)
            self.set_font("Sans", "B", 7.4)
            self.set_text_color(*AMBER)
            self.multi_cell(CONTENT_W - 8, 4.2, "Rain rig decision due by 18:00  ·  Cover set: RV Studios Tunnel (if wet)")
        if d["kind"] == "night":
            self.set_x(MARGIN + 4)
            self.set_font("Sans", "B", 7.4)
            self.set_text_color(*RED)
            self.multi_cell(CONTENT_W - 8, 4.2, "TRAFFIC STOP 22:00–04:00  ·  marshals both ends  ·  police intimation mandatory")
        self.ln(1)

    def scenes(self, day_full):
        self.section(f"Scenes  ·  {day_full['pages']} pgs  ·  est {day_full['estHours']}h")
        for s in day_full["scenes"]:
            y = self.get_y()
            self.set_fill_color(*AMBER)
            self.rect(MARGIN, y + 1.1, 2.6, 8.6, style="F")
            self.set_x(MARGIN + 5)
            self.set_font("Mono", "B", 9.5)
            self.set_text_color(*AMBER)
            self.cell(17, 6, f"Sc {s['scene']}")
            self.set_font("Sans", "B", 9.2)
            self.set_text_color(*INK)
            heading = s["heading"]
            self.cell(CONTENT_W - 5 - 17 - 34, 6, heading[:64])
            self.set_font("Mono", "", 7.2)
            self.set_text_color(*MUTED)
            self.set_x(PAGE_W - MARGIN - 34)
            self.cell(34, 6, f"{s['pages']} pgs · {s['estHours']}h", align="R")
            self.ln(6.4)
            self.set_x(MARGIN + 5)
            self.set_font("Mono", "", 6.9)
            self.set_text_color(*MUTED)
            stunt = "  ·  STUNT" if s.get("stunt") else ""
            self.multi_cell(CONTENT_W - 5, 4.2, f"CAST: {', '.join(s['cast']).upper()}{stunt}")
            self.set_x(MARGIN + 5)
            self.set_font("Sans", "", 8)
            self.set_text_color(*INK)
            self.multi_cell(CONTENT_W - 5, 4.3, s["brief"])
            self.ln(1.6)
            self.hairline()

    def cast_block(self, day_full):
        day_cast = self._data["cast"]
        scene_names = " ".join(" ".join(s["cast"]) for s in day_full["scenes"])
        booked = [c for c in day_cast if c["name"] in scene_names]
        if not booked:
            return
        self.section(f"Cast  ·  call = crew call − 90m ({_call_minus_90(self._day['call'])})")
        for c in booked:
            self.set_x(MARGIN + 2)
            self.set_font("Mono", "B", 8.2)
            self.set_text_color(*INK)
            self.cell(48, 5, c["name"][:28])
            self.set_font("Sans", "", 8.2)
            self.set_text_color(*MUTED)
            self.cell(10, 5, "as")
            self.set_font("Sans", "B", 8.2)
            self.set_text_color(*INK)
            self.cell(0, 5, c["character"])
            self.ln(5.4)
        self.ln(1)

    def safety(self):
        gates = self._data["safetyToday"]
        open_gates = [s for s in gates if not s["done"]]
        done = len(gates) - len(open_gates)
        self.section(f"Safety gates  ·  {done}/{len(gates)} closed")
        if not open_gates:
            self.set_x(MARGIN + 2)
            self.set_font("Sans", "B", 8.6)
            self.set_text_color(*GREEN)
            self.multi_cell(CONTENT_W - 4, 5, "All gates green for this shoot day.")
            return
        for s in open_gates:
            tag = "[ CRITICAL ]" if s.get("critical") else "[ OPEN ]"
            self.set_x(MARGIN + 2)
            self.set_font("Mono", "B", 7.6)
            self.set_text_color(*RED if s.get("critical") else AMBER)
            self.cell(26, 5, tag)
            self.set_font("Sans", "B", 8.2)
            self.set_text_color(*INK)
            self.multi_cell(CONTENT_W - 30, 5, f"{s['item']}")
            self.set_x(MARGIN + 30)
            self.set_font("Sans", "", 7)
            self.set_text_color(*MUTED)
            self.multi_cell(CONTENT_W - 30, 4, f"Owner: {s['owner']}")
            self.ln(0.6)

    def notes(self, day_full):
        has_day_notes = bool(day_full.get("notes"))
        if not (has_day_notes or self._notes):
            return
        self.section("Notes")
        if has_day_notes:
            self.set_x(MARGIN + 2)
            self.set_font("Sans", "B", 7)
            self.set_text_color(*MUTED)
            self.cell(0, 4, "DAY NOTES")
            self.ln(4.6)
            self.set_x(MARGIN + 6)
            self.set_font("Sans", "", 8.4)
            self.set_text_color(*INK)
            self.multi_cell(CONTENT_W - 8, 4.4, day_full["notes"])
        if self._notes:
            self.ln(1.2)
            self.set_x(MARGIN + 2)
            self.set_font("Mono", "B", 7)
            self.set_text_color(*AMBER)
            self.cell(0, 4, "UNIT NOTES  ·  ADDED BY YOU")
            self.ln(4.8)
            for n in self._notes:
                self.set_x(MARGIN + 6)
                self.set_font("Sans", "", 8.4)
                self.set_text_color(*INK)
                self.set_font("Sans", "", 8.4)
                self.multi_cell(CONTENT_W - 8, 4.6, f"–  {n}")

    def emergency_strip(self):
        self.ln(3.5)
        y = self.get_y()
        if y > PAGE_H - 34:
            self.add_page()
            y = self.get_y()
        self.set_fill_color(*DARK)
        self.rect(MARGIN, y, CONTENT_W, 11.5, style="F")
        self.set_xy(MARGIN + 5, y + 1.6)
        self.set_font("Mono", "B", 6.6)
        self.set_text_color(*AMBER_ON_DARK)
        self.cell(0, 4, "PRODUCTION OFFICE   +91 80 4900 0013      AD (1ST)   Priya Nair   +91 98451 00013")
        self.set_xy(MARGIN + 5, y + 6.2)
        self.set_font("Mono", "", 6.6)
        self.set_text_color(*IVORY)
        self.cell(0, 4, "HOSPITAL   Apollo 24/7, Bannerghatta Rd      AMBULANCE ON SITE")
        self.set_y(y + 11.5)


def build_callsheet_pdf(data: dict, day_num: int, notes: list[str] | None = None) -> bytes | None:
    day = next((d for d in data["days"] if d["day"] == day_num), None)
    if not day:
        return None
    day_full = {
        **day,
        "location": next((l for l in data["locations"] if l["id"] == day["locationId"]), None),
        "scenes": [s for s in data["scenes"] if s["day"] == day_num],
        "weather": next((w for w in data["weather"] if w["date"] == day["date"]), None),
    }
    pdf = _Sheet(data, day, notes)
    pdf.add_page()
    pdf.mast(day_full)
    pdf.meta_grid(day_full)
    pdf.scenes(day_full)
    pdf.cast_block(day_full)
    pdf.safety()
    pdf.notes(day_full)
    pdf.emergency_strip()
    return bytes(pdf.output())
