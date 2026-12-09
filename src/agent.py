"""
agent.py — the AI Production Manager agent (Python base).

Two tiers of brain, zero paid keys:
  • NVIDIA NIM (optional, free) — if NVIDIA_API_KEY is set (free key from
    build.nvidia.com), the hosted free model plans and calls the same
    deterministic tools via OpenAI-compatible function-calling (src/llm.py).
  • Local ML (default) — a scikit-learn intent classifier (src/nlu.py),
    trained on the unit's utterance corpus (scripts/train_intent_model.py).
    Fully offline, deterministic; low-confidence input hits a minimal
    fallback rather than a guess. Any NVIDIA failure falls back to this.

Interactive memory:
  • Every user input and agent reply is persisted (store.py).
  • Durable profile: "my name is …", "I'm the line producer", "remember …"
    are learned and reused (greeting, responses).
  • Slot filling: "what if we slip" → "How many days?" → "2" completes it.
  • Follow-ups: "what about tomorrow?" continues the previous thread.
  • Two-step confirms for destructive actions (clear memory / history / budget log).

Tools are pure functions over the dataset — one brain, one ground truth.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import compute as C
import store
import nlu
import llm
PENDING_TTL_SECONDS = 600

SEV_ICON = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🔵", "info": "🟢"}
WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "a": 1, "an": 1}


# ─────────────────────────────────────────────────────────────
# Tool registry
# ─────────────────────────────────────────────────────────────

def build_tools(data: dict):
    today = C.get_today_day_number(data) or 1

    def t_production_status():
        entries = store.list_budget_entries()
        k = C.kpis(data, entries)
        p = data["production"]
        b = C.budget_summary(data, entries)
        text = "\n".join([
            f"**{p['title']} — status board (Day {today} of {p['totalShootDays']})**",
            f"• Schedule: {k['scheduleNote']}",
            f"• Pages: {k['pagesShot']}/{k['pagesTotal']} shot ({round(k['pagesShot'] / k['pagesTotal'] * 100)}%) · Scenes: {k['scenesShot']}/{k['scenesTotal']}",
            f"• Budget burn: {k['budgetBurnPct']}% spent · projected final {C.fmt_cr(b['projectedFinal'])} (+{k['projectedOverrunCr']} Cr over)",
            f"• Open risks: {k['openRisks']} ({k['criticalRisks']} critical)",
            f"• Safety gates: {k['safetyScore']}/{k['safetyTotal']} green",
            f"• Union hours: avg {k['avgHoursPerDay']}/day · {k['mealPenalties']} meal penalties",
        ])
        return {"text": text, "data": k}

    def t_schedule(day=None, range=None):
        if day:
            d = C.day_full_details(data, int(day))
            if not d:
                return {"text": f"No such shoot day: {day}.", "data": None}
            scenes = "\n".join(f"• Sc {s['scene']} {s['heading']} — {s['pages']} pgs — {s['brief']}" for s in d["scenes"]) or "• (completed — pages banked)"
            heavy = " ⚠ heavy day" if d["estHours"] >= 10.5 else ""
            loc = (d.get("location") or {}).get("name", "TBC")
            text = "\n".join([
                f"**Day {d['day']} — {C.fmt_date_long(d['date'])} · {d['title']}**",
                f"Location: {loc} · Call {d['call']} → wrap {d['wrap']} ({d['estHours']}h){heavy}",
                f"Scenes ({d['pages']} pgs):\n{scenes}\nNotes: {d['notes']}",
            ])
            return {"text": text, "data": d}
        r = range or "upcoming"
        lst = [d for d in data["days"] if r == "all" or d["status"] == r or (r == "upcoming" and d["status"] == "today")]
        lines = [f"**Schedule — {r}**"]
        for d in lst:
            mark = "  ← TODAY" if d["status"] == "today" else ""
            lines.append(f"• Day {d['day']:>2} {C.fmt_date_long(d['date'])} ({d['kind']:<5}) — {d['title']}{mark}")
        return {"text": "\n".join(lines), "data": lst}

    def t_day_plan(day=None):
        return t_schedule(day=day or today)

    def t_call_sheet(day=None):
        target = int(day) if day else today + 1
        notes = [n["text"] for n in store.list_callsheet_notes(target)]
        sheet = C.call_sheet_text(data, target, notes=notes)
        if not sheet:
            return {"text": f"No shoot day {target} — the shoot ends Day 24 (2026-12-12).", "data": None}
        suffix = f"\n\n＋ {len(notes)} unit note(s) from you included in the printout." if notes else ""
        return {"text": "```\n" + sheet + "\n```" + suffix, "data": {"day": target, "sheet": sheet, "notes": notes}}

    def t_call_sheet_pdf(day=None):
        target = int(day) if day else today + 1
        day_obj = C.get_day(data, target)
        if not day_obj:
            return {"text": f"No shoot day {target} — the shoot ends Day 24 (2026-12-12).", "data": None}
        notes = [n["text"] for n in store.list_callsheet_notes(target)]
        url = f"/api/callsheet/{target}/pdf"
        note_line = f" Includes your {len(notes)} saved unit note(s)." if notes else ""
        text = (f"**Call sheet PDF — Day {target}** ({C.fmt_date_long(day_obj['date'])}) is ready.\n\n"
                f"[⬇ Download CALLSHEET-Day{target}-{day_obj['date']}.pdf]({url})\n\n"
                f"One page, print-ready A4 — masthead, crew call, timings, location, weather, scenes, "
                f"cast, safety gates and notes, built from the live dataset.{note_line}")
        return {"text": text, "data": {"day": target, "url": url, "notes": notes}}

    def t_budget():
        entries = store.list_budget_entries()
        b = C.budget_summary(data, entries)
        hot = "\n".join(
            f"• {d['dept']}: +{C.fmt_lakh(d['over'])} over (spent {C.fmt_lakh(d['spent'])} of {C.fmt_lakh(d['allocated'])}, {(d['spent'] / d['allocated'] * 100):.0f}% deployed)"
            for d in b["hotDepartments"]
        )
        contingency_left = (b["contingency"] or {}).get("allocated", 0) - (b["contingency"] or {}).get("spent", 0)
        user_block = ""
        if b["userEntryCount"]:
            recent_txt = "; ".join(f"{e['dept'].split(' &')[0].split('/')[0].strip()} {'+' if e['amount'] >= 0 else ''}{C.fmt_lakh(e['amount'])}" for e in entries[:3])
            user_block = (f"\n**Your logged entries ({b['userEntryCount']}):** {'+' if b['userActual'] >= 0 else ''}{C.fmt_lakh(b['userActual'])} actuals · "
                          f"{C.fmt_lakh(b['userAdjustment'])} adjustments\n   latest: {recent_txt}")
        text = "\n".join([
            f"**Budget — {data['production']['title']}**",
            f"• Allocated {C.fmt_cr(b['totalAllocated'])} · spent to date {C.fmt_cr(b['totalSpent'])} (**{b['burnPct']:.1f}%**)",
            f"• Projected final {C.fmt_cr(b['projectedFinal'])} → **+{C.fmt_cr(max(0, b['projectedOverrun']))} over** ({b['projectedOverrun'] / b['totalAllocated'] * 100:.1f}%)",
            f"• Contingency left: {C.fmt_cr(contingency_left)} of {C.fmt_cr((b['contingency'] or {}).get('allocated', 0))}",
            f"• Daily burn ≈ {C.fmt_cr(b['dailyBurn'])}/day (12.5 days elapsed)",
            f"**Hot departments:**\n{hot}" if hot else "No department projected over allocation.",
        ]) + user_block
        return {"text": text, "data": b}

    def t_conflicts():
        findings = C.detect_conflicts(data, store.list_budget_entries())
        lines = [f"**Watch-outs — {len(findings)} findings**"]
        for f in findings:
            lines.append(f"{SEV_ICON.get(f['severity'], '•')} **[{f['severity'].upper()}] {f['title']}**\n   → {f['action']}")
        return {"text": "\n".join(lines), "data": findings}

    def t_permits():
        lines = ["**Locations & permits**"]
        for l in data["locations"]:
            lines.append(f"• {l['name']}\n   {C.fmt_date_long(l['permitStart'])} → {C.fmt_date_long(l['permitEnd'])} · {C.fmt_lakh(l['permitCostINR'])} · {l['notes']}")
        return {"text": "\n".join(lines), "data": data["locations"]}

    def t_risks(severity=None):
        risks = list(data["risks"])
        if severity:
            risks = [r for r in risks if r["severity"] == severity]
        risks.sort(key=lambda r: r["likelihood"] * r["impact"], reverse=True)
        lines = [f"**Risk register{' — ' + severity.upper() if severity else ''} ({len(risks)})**"]
        for r in risks:
            lines.append(f"• [{r['severity'].upper()} · L{r['likelihood']}×I{r['impact']}] {r['title']}\n   ↳ {r['mitigation']} — *Owner: {r['owner']} · {r['status']}*")
        return {"text": "\n".join(lines), "data": risks}

    def t_safety():
        done = sum(1 for s in data["safetyToday"] if s["done"])
        open_items = [s for s in data["safetyToday"] if not s["done"]]
        lines = [f"**Safety tonight — {done}/{len(data['safetyToday'])} gates green**"]
        for s in data["safetyToday"]:
            box = "✓" if s["done"] else "OPEN"
            crit = " (critical)" if s["critical"] else ""
            lines.append(f"• [{box}]{crit} {s['item']} — {s['owner']}")
        if open_items:
            crit_ids = ", ".join(s["id"] for s in open_items if s["critical"]) or "none critical"
            lines.append(f"\n**Do not roll until closed:** {crit_ids}")
        else:
            lines.append("\nAll gates green — good to roll.")
        return {"text": "\n".join(lines), "data": data["safetyToday"]}

    def t_weather(days=None):
        w = data["weather"][: int(days)] if days else data["weather"]
        lines = ["**Weather — shoot window (IMD)**"]
        for r in w:
            lines.append(f"• {r['day']:<5} {C.fmt_date_long(r['date'])} — {r['condition']} · {r['tempC']}°C · rain {r['rainPct']}%")
        return {"text": "\n".join(lines), "data": w}

    def t_slip(days=None):
        s = C.simulate_slip(data, int(days) if days else 1, entries=store.list_budget_entries())
        contingency = f"{C.fmt_cr(s['contingencyAfter'])} remaining" if s["contingencyAfter"] >= 0 else f"**exhausted by {C.fmt_cr(-s['contingencyAfter'])}** — needs executive sign-off"
        lines = [
            f"**What-if — slip {s['days']} day(s)**",
            f"• Payroll-only cost/day ≈ {C.fmt_lakh(s['payrollPerDay'])} (key crew + avg cast)",
            f"• All-in burn/day ≈ {C.fmt_cr(s['allInPerDay'])} · planning point estimate ≈ {C.fmt_lakh(s['pointPerDay'])}/day",
            f"• **Projected slip cost ≈ {C.fmt_cr(s['totalSlipCost'])}**",
            f"• Wrap moves 2026-12-12 → **{s['newWrapDate']}** (Sundays excluded)",
            f"• Contingency: {C.fmt_cr(s['contingencyLeft'])} left → {contingency}",
            *[f"• {n}" for n in s["notes"]],
        ]
        return {"text": "\n".join(lines), "data": s}

    def t_cast(name=None):
        q = (name or "").lower().strip()
        rows = [c for c in data["cast"] if not q or q in c["name"].lower() or q in c["character"].lower()]
        if not rows:
            known = ", ".join(c["name"] for c in data["cast"])
            return {"text": f"No cast member matching “{name}”. Known cast: {known}.", "data": []}
        lines = ["**Cast ledger**"] + [
            f"• {c['name']} as {c['character']} — {len(c['daysBooked'])} days booked · rate {C.fmt_lakh(c['dayRateINR'])}/day · days {', '.join(str(d) for d in c['daysBooked'])}"
            for c in rows
        ]
        return {"text": "\n".join(lines), "data": rows}

    def t_overtime():
        o = C.overtime_report(data)
        heavy = ", ".join(f"Day {d['day']} ({d['estHours']}h)" for d in o["heavyDays"])
        lines = [
            "**Overtime report**",
            f"• Unit average: {o['avgScheduledHours']}h scheduled/day (guidance {o['guidanceHours']}h)",
            f"• Heavy days (≥10.5h): {heavy}",
            f"• Meal penalties banked: {o['mealPenalties']}",
            f"• Projected labour excess if pattern holds: {C.fmt_lakh(o['projectedExcessINR'])}",
        ]
        return {"text": "\n".join(lines), "data": o}

    def t_briefing(day=None):
        d = int(day) if day else None
        return {"text": C.compose_briefing(data, d, entries=store.list_budget_entries()), "data": {"day": d or today}}

    def t_remember(key=None, value=None):
        if not key or not value:
            return {"text": "remember_fact needs both key and value.", "data": None}
        k = str(key).lower().strip()
        v = str(value).strip()
        if k == "note":
            k = f"note:{v[:48].lower()}"
        store.set_fact(k[:64], v[:240])
        return {"text": f"Remembered — {k.split(':', 1)[0]}: **{v}**. It persists across sessions.", "data": {"key": k, "value": v}}

    def t_list_facts():
        facts = store.get_facts()
        if not facts:
            return {"text": "Nothing saved yet. Try “my name is …” or “remember …”.", "data": {}}
        lines = ["**Saved profile**"] + [f"• {k}: **{v}**" for k, v in facts.items()]
        return {"text": "\n".join(lines), "data": facts}

    def t_add_budget_entry(dept=None, amount_lakh=None, type=None, note=None):
        valid = {d.lower(): d for d in (b["dept"] for b in data["budget"])}
        key = (dept or "").lower().strip()
        canonical = valid.get(key) or next((v for k, v in valid.items() if key and (key in k or k in key)), None) or match_dept(key)
        if not canonical:
            return {"text": f"“{dept}” isn’t a department I track. One of: {', '.join(sorted(valid.values()))}.", "data": None}
        try:
            amount = int(round(float(amount_lakh) * 1e5))
        except (TypeError, ValueError):
            return {"text": "I need an amount in lakhs (e.g. 2.4 for ₹2.4 L).", "data": None}
        entry_type = type if type in ("actual", "adjustment") else ("adjustment" if amount < 0 else "actual")
        if entry_type == "actual" and amount < 0:
            entry_type = "adjustment"
        eid = store.add_budget_entry(canonical, entry_type, amount, note)
        totals = store.budget_entry_totals()
        sign = "+" if amount >= 0 else "−"
        return {
            "text": (f"**Logged** (#{eid}) — {sign}{C.fmt_lakh(abs(amount))} · **{canonical}** · {entry_type}.\n"
                     f"Lifetime logged: {C.fmt_lakh(totals['actual'])} actuals across {totals['count']} entr{'y' if totals['count'] == 1 else 'ies'}. "
                     f"Dashboards and briefings reflect this immediately."),
            "data": {"id": eid, "dept": canonical, "type": entry_type, "amount": amount, "note": note},
        }

    def t_list_budget_entries(limit=None):
        entries = store.list_budget_entries(int(limit) if limit else 8)
        totals = store.budget_entry_totals()
        if not entries:
            return {"text": "**Your budget log is empty.** Try: “log ₹2.4 lakh transport diesel”.", "data": {"entries": [], "totals": totals}}
        lines = [f"**Your logged budget entries — last {len(entries)}** (lifetime: {C.fmt_lakh(totals['actual'])} actuals · {totals['adjustment'] and C.fmt_lakh(totals['adjustment']) + ' adj' or 'no adjustments'})"]
        for e in entries:
            sign = "+" if e["amount"] >= 0 else "−"
            note = f" — “{e['note']}”" if e["note"] else ""
            lines.append(f"• #{e['id']} {e['dept']} · {e['type']} · {sign}{C.fmt_lakh(abs(e['amount']))}{note}")
        lines.append("\nSay **clear budget entries** to revert to unit baseline.")
        return {"text": "\n".join(lines), "data": {"entries": entries, "totals": totals}}

    def t_clear_budget_entries():
        n = store.clear_budget_entries()
        return {"text": f"Wiped your {n} logged budget entr{'y' if n == 1 else 'ies'}. Figures are back to unit baseline.", "data": {"cleared": n}}

    def t_add_callsheet_note(day=None, text=None):
        if not text or len(str(text).strip()) < 3:
            return {"text": "Give me the note text (at least a few characters).", "data": None}
        target = int(day) if day else today + 1
        if target < 1 or target > 24:
            return {"text": f"Day {target} is outside the shoot (1–24).", "data": None}
        nid = store.add_callsheet_note(target, str(text).strip()[:280])
        day_obj = C.get_day(data, target)
        day_label = f"Day {target}" + (f" ({C.fmt_date_long(day_obj['date'])})" if day_obj else "")
        return {
            "text": f"**On the sheet for {day_label}** (#{nid}): “{str(text).strip()[:280]}”. It prints with the next call sheet — open it from the day view.",
            "data": {"id": nid, "day": target, "text": str(text).strip()[:280]},
        }

    def t_list_callsheet_notes(day=None):
        notes = store.list_callsheet_notes(int(day) if day else None)
        if not notes:
            return {"text": "No unit notes saved yet. Try: “note on tomorrow’s call sheet: rain rig rehearsal 16:30”.", "data": []}
        lines = ["**Unit notes on call sheets**"] + [f"• Day {n['day']} (#{n['id']}): {n['text']}" for n in notes]
        return {"text": "\n".join(lines), "data": notes}

    return [
        {"name": "get_production_status", "description": "High-level production health: KPIs, pages/scenes shot, budget burn, risks, safety score, schedule variance.",
         "parameters": {"type": "object", "properties": {}}, "execute": t_production_status},
        {"name": "get_schedule", "description": "Shooting schedule. Optionally a day number, or range upcoming|done|today|all.",
         "parameters": {"type": "object", "properties": {"day": {"type": "number", "description": "Shoot day 1–24"}, "range": {"type": "string", "enum": ["upcoming", "done", "today", "all"]}}},
         "execute": lambda day=None, range=None: t_schedule(day, range)},
        {"name": "get_day_plan", "description": "Full plan for one shoot day (defaults to today).",
         "parameters": {"type": "object", "properties": {"day": {"type": "number"}}},
         "execute": lambda day=None: t_day_plan(day)},
        {"name": "generate_call_sheet", "description": "Printable call sheet for a day (defaults to tomorrow).",
         "parameters": {"type": "object", "properties": {"day": {"type": "number"}}},
         "execute": lambda day=None: t_call_sheet(day)},
        {"name": "generate_call_sheet_pdf", "description": "Downloadable, print-ready PDF call sheet for a day (defaults to tomorrow). Returns a download link.",
         "parameters": {"type": "object", "properties": {"day": {"type": "number", "description": "Shoot day 1–24"}}},
         "execute": lambda day=None: t_call_sheet_pdf(day)},
        {"name": "get_budget_status", "description": "Budget health: allocated vs spent, projected final, overrun, hot departments, contingency.",
         "parameters": {"type": "object", "properties": {}}, "execute": lambda: t_budget()},
        {"name": "detect_conflicts", "description": "Watch-out engine: permit × schedule × crew × weather × overtime × budget × safety. Ranked findings with actions.",
         "parameters": {"type": "object", "properties": {}}, "execute": lambda: t_conflicts()},
        {"name": "get_location_permits", "description": "All locations with permit windows, costs and constraints.",
         "parameters": {"type": "object", "properties": {}}, "execute": lambda: t_permits()},
        {"name": "list_risks", "description": "Risk register. Optional severity: critical|high|medium|low.",
         "parameters": {"type": "object", "properties": {"severity": {"type": "string", "enum": ["critical", "high", "medium", "low"]}}},
         "execute": lambda severity=None: t_risks(severity)},
        {"name": "get_safety_status", "description": "Tonight's safety checklist and open gates.",
         "parameters": {"type": "object", "properties": {}}, "execute": lambda: t_safety()},
        {"name": "get_weather", "description": "IMD outlook for the shoot window.",
         "parameters": {"type": "object", "properties": {"days": {"type": "number"}}},
         "execute": lambda days=None: t_weather(days)},
        {"name": "simulate_slip", "description": "What-if cost/wrap impact of slipping the shoot N days.",
         "parameters": {"type": "object", "properties": {"days": {"type": "number"}}, "required": ["days"]},
         "execute": lambda days=None: t_slip(days)},
        {"name": "get_cast_availability", "description": "Cast bookings, rates and load. Optional name substring.",
         "parameters": {"type": "object", "properties": {"name": {"type": "string"}}},
         "execute": lambda name=None: t_cast(name)},
        {"name": "get_overtime_report", "description": "Overtime pressure: heavy days, average hours, meal penalties, projected excess.",
         "parameters": {"type": "object", "properties": {}}, "execute": lambda: t_overtime()},
        {"name": "compose_briefing", "description": "Daily production briefing (defaults to today).",
         "parameters": {"type": "object", "properties": {"day": {"type": "number"}}},
         "execute": lambda day=None: t_briefing(day)},
        {"name": "add_budget_entry", "description": "Log a budget entry for a department: amount_lakh (₹, float, can be negative for credits), type actual|adjustment, optional note. Use when the user reports spend, payments, overruns or corrections.",
         "parameters": {"type": "object", "properties": {"dept": {"type": "string", "description": "Department, e.g. Transport & Logistics"}, "amount_lakh": {"type": "number", "description": "Amount in ₹ lakhs (e.g. 2.4 = ₹2,40,000)"}, "type": {"type": "string", "enum": ["actual", "adjustment"]}, "note": {"type": "string"}}, "required": ["dept", "amount_lakh"]},
         "execute": lambda dept=None, amount_lakh=None, type=None, note=None: t_add_budget_entry(dept, amount_lakh, type, note)},
        {"name": "list_budget_entries", "description": "List the user's logged budget entries with lifetime totals.",
         "parameters": {"type": "object", "properties": {"limit": {"type": "number"}}},
         "execute": lambda limit=None: t_list_budget_entries(limit)},
        {"name": "add_callsheet_note", "description": "Add a unit note to a shoot day's call sheet (prints with the sheet). Defaults to tomorrow.",
         "parameters": {"type": "object", "properties": {"day": {"type": "number"}, "text": {"type": "string"}}, "required": ["text"]},
         "execute": lambda day=None, text=None: t_add_callsheet_note(day, text)},
        {"name": "list_callsheet_notes", "description": "List unit notes saved on call sheets.",
         "parameters": {"type": "object", "properties": {"day": {"type": "number"}}},
         "execute": lambda day=None: t_list_callsheet_notes(day)},
        {"name": "clear_budget_entries", "description": "Wipe ALL of the user's logged budget entries, reverting figures to unit baseline.",
         "parameters": {"type": "object", "properties": {}},
         "execute": lambda: t_clear_budget_entries()},
        {"name": "remember_fact", "description": "Save a durable fact about the user (key: name | role | company | note) for all future conversations.",
         "parameters": {"type": "object", "properties": {"key": {"type": "string", "enum": ["name", "role", "company", "note"]}, "value": {"type": "string"}}, "required": ["key", "value"]},
         "execute": lambda key=None, value=None: t_remember(key, value)},
        {"name": "list_facts", "description": "List the durable facts saved about the user.",
         "parameters": {"type": "object", "properties": {}},
         "execute": lambda: t_list_facts()},
    ]


# ─────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────

def parse_number(text: str):
    m = re.search(r"\b(\d{1,2})\b", text)
    if m:
        n = int(m.group(1))
        return n if 1 <= n <= 14 else None
    for word, n in WORD_NUM.items():
        if re.search(rf"\b{word}\b", text):
            return n
    return None


def parse_day_ref(text: str, today: int):
    q = text.lower()
    if re.search(r"\b(tomorrow|kal)\b", q):
        return today + 1
    if re.search(r"\b(today|tonight|aaj)\b", q):
        return today
    m = re.search(r"\bday\s*(\d{1,2})\b", q)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d{1,2})(st|nd|rd|th)\b", q)
    if m:
        n = int(m.group(1))
        # bare ordinal — treat as day number if within shoot range
        if 1 <= n <= 24:
            return n
    return None


DEPT_KEYWORDS = [
    (r"cater", "Catering"),
    (r"transport|diesel|fuel|vehicle|truck|van", "Transport & Logistics"),
    (r"location|permit|barricade|shoot location", "Locations & Permits"),
    (r"cast|actor|lead\b|hero\b|actress", "Cast"),
    (r"crew|labour|labor|wage|\bot\b|overtime|allowance", "Crew & Labour"),
    (r"camera|grip|light|lens|dolly", "Camera, Grip & Lighting"),
    (r"art\b|set\b|props?", "Art & Set"),
    (r"costume|makeup|mua|hair", "Costume & Makeup"),
    (r"sound|boom|microphone|mic\b", "Sound"),
    (r"vfx|post\b|cgi|comp", "VFX & Post (reserve)"),
    (r"contingency", "Contingency"),
    (r"insurance|legal|lawyer|advocate|noc", "Insurance & Legal"),
]
DEPT_NAMES = sorted({d for _, d in DEPT_KEYWORDS})

def match_dept(text: str):
    q = (text or "").lower()
    for rx, dept in DEPT_KEYWORDS:
        if re.search(rx, q):
            return dept
    for dept in DEPT_NAMES:
        if dept.lower() in q:
            return dept
    return None

_AMOUNT_RX = re.compile(r"(?P<sign>-|minus)?\s*(?:₹\s*)?(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>crore[s]?|crores?|cr|lakh[s]?|lac[s]?|l|k)?\b", re.I)
_AMOUNT_HINT_RX = re.compile(r"₹|lakh|lac|crore|cr\b|spend|spent|cost|expense|payment|invoice|diesel|fuel|advance|overrun|budget", re.I)

def parse_amount_inr(text: str):
    """'2.4 lakh' → 240000 · '₹85k' → 85000 · '1.2 crore' → 12000000 · bare '30' → ₹30 L (set convention)."""
    m = _AMOUNT_RX.search(text or "")
    if not m:
        return None
    num = float(m.group("num"))
    unit = (m.group("unit") or "").lower()
    if unit.startswith(("crore", "cr")):
        mult = 1e7
    elif unit.startswith(("lakh", "lac", "l")):
        mult = 1e5
    elif unit == "k":
        mult = 1e3
    else:
        mult = 1e5
    sign = -1 if (m.group("sign") or "").strip() == "-" else 1
    if re.search(r"credit|refund|rebate|reduce|reduction|correct|wrong|too much", text or "", re.I):
        sign = -1
    return int(round(num * mult)) * sign

def _pending_get(sid: str):
    raw = store.meta_get(f"pending:{sid}")
    if not raw:
        return None
    try:
        p = json.loads(raw)
    except json.JSONDecodeError:
        store.meta_set(f"pending:{sid}", "")
        return None
    if not p or (datetime.now(timezone.utc).timestamp() - p.get("created", 0)) > PENDING_TTL_SECONDS:
        store.meta_set(f"pending:{sid}", "")
        return None
    return p


def _pending_set(sid: str, payload: dict | None):
    if payload is None:
        store.meta_set(f"pending:{sid}", "")
        return
    payload = dict(payload)
    payload["created"] = datetime.now(timezone.utc).timestamp()
    store.meta_set(f"pending:{sid}", json.dumps(payload))


def _ctx_get(sid: str) -> dict:
    raw = store.meta_get(f"ctx:{sid}", "{}")
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


def _ctx_set(sid: str, ctx: dict):
    store.meta_set(f"ctx:{sid}", json.dumps(ctx))


# ─────────────────────────────────────────────────────────────
# profile (facts) extraction — "use inputs, remember them"
# ─────────────────────────────────────────────────────────────

ROLE_RX = re.compile(
    r"(?:i am|i'm|im|this is)\s+(?:the\s+)?(line producer|producer|director|dop|director of photography|first ad|1st ad|ad|stunt coordinator|art director|safety officer|production coordinator|location manager|production accountant|gaffer|sound mixer)\b",
    re.I,
)
NAME_RX = re.compile(r"(?:my name is|call me|i am called|i'm called|name's)\s+([A-Za-z][A-Za-z.\' -]{1,40})", re.I)
COMPANY_RX = re.compile(r"\b(?:i work for|i work at|i produce for|i freelance for|my unit is|our banner is|from)\s+([A-Za-z0-9&.\' -]{2,48})", re.I)
REMEMBER_RX = re.compile(r"\b(?:remember(?:\s+that)?|for the record|note(?:\s+that)?|keep in mind(?:\s+that)?|don't forget(?:\s+that)?)\s+(.{3,180})", re.I)


def _tidy_fact_value(v: str) -> str:
    v = v.strip().strip(" .,;!")
    parts = v.split()
    # cut runaway captures at common sentence continuations
    stop = {"and", "but", "because", "so", "i", "we", "the", "to"}
    out = []
    for p in parts:
        if p.lower() in stop and out:
            break
        out.append(p)
    return " ".join(out).strip()


# session-scoped module global (set per request) — Flask is threaded, so pass explicitly where possible
current_session_id = ""


def build_agent(data: dict):
    tools = build_tools(data)
    today = C.get_today_day_number(data) or 1
    ctx_defaults = {"todayNum": today, "title": data["production"]["title"]}

    by_name = {t["name"]: t for t in tools}

    def call(tool_name: str, **kwargs):
        tool = by_name.get(tool_name)
        if not tool:
            return {"text": f"Unknown tool {tool_name}", "data": None}
        args = {k: v for k, v in kwargs.items() if v is not None}
        try:
            return tool["execute"](**args)
        except TypeError:
            return tool["execute"](**{k: v for k, v in args.items() if k in tool["parameters"].get("properties", {})})

    def ml_answer(msg: str, sid: str):
        global current_session_id
        current_session_id = sid
        facts = store.get_facts()
        who = facts.get("name")
        greet_name = f", {who}" if who else ""

        q = msg.lower().strip()
        ctx = _ctx_get(sid)

        # 1) pending slot resolution
        pending = _pending_get(sid)
        if pending:
            if pending.get("action") in ("clear_memory", "clear_history", "clear_budget_entries"):
                if re.search(r"\b(yes|confirm|do it|wipe it|go ahead)\b", msg.lower()):
                    if pending["action"] == "clear_memory":
                        n = store.clear_facts()
                        _pending_set(sid, None)
                        return {"reply": f"Wiped — {n} fact(s) forgotten. Fresh slate.", "toolsUsed": ["memory_clear"], "mode": "ml"}
                    elif pending["action"] == "clear_budget_entries":
                        n = store.clear_budget_entries()
                        _pending_set(sid, None)
                        return {"reply": f"Wiped your {n} logged budget entr{'y' if n == 1 else 'ies'}. Figures are back to unit baseline.", "toolsUsed": ["clear_budget_entries"], "mode": "ml"}
                    else:
                        n = len(store.get_history(sid, limit=10000))
                        store.delete_session(sid)   # this thread only — other sessions stay in History
                        _pending_set(sid, None)
                        store.ensure_session(sid)  # fresh row so the reply can be persisted
                        return {"reply": f"This conversation wiped ({n} messages). Your other sessions still live in the History tab — say the word if you want those gone too.", "toolsUsed": ["history_clear"], "mode": "ml"}
                _pending_set(sid, None)
            elif pending.get("slot") == "dept":
                dept = match_dept(msg)
                if dept:
                    _pending_set(sid, None)
                    out = call("add_budget_entry", dept=dept, amount_lakh=(pending.get("amount_inr") or 0) / 1e5, type=pending.get("type"), note=pending.get("note"))
                    _ctx_set(sid, {"lastTool": "add_budget_entry"})
                    return {"reply": out["text"], "toolsUsed": ["add_budget_entry"], "mode": "ml"}
                if re.search(r"(budget|briefing|risk|safety|weather|schedule|conflict|call ?sheet)", q):
                    _pending_set(sid, None)
                else:
                    asks = pending.get("asks", 0) + 1
                    if asks >= 2:
                        _pending_set(sid, None)
                        return {"reply": "No department matched — cancelled the entry. Try “log ₹2 lakh transport diesel”.", "toolsUsed": [], "mode": "ml"}
                    _pending_set(sid, {**pending, "asks": asks})
                    return {"reply": "Which department — Catering · Transport & Logistics · Locations & Permits · Crew & Labour · Cast · Camera/Grip/Light · Art & Set · Costume & Makeup · Sound · VFX & Post · Contingency · Insurance & Legal?", "toolsUsed": [], "mode": "ml"}
            elif pending.get("slot") == "callsheet_day":
                d = parse_day_ref(q, today)
                if d is None:
                    m2 = re.match(r"^\s*(?:day\s*)?(\d{1,2})\s*$", q)
                    d = int(m2.group(1)) if (m2 and 1 <= int(m2.group(1)) <= 24) else None
                if d:
                    _pending_set(sid, None)
                    out = call("add_callsheet_note", day=d, text=pending.get("text"))
                    _ctx_set(sid, {"lastTool": "add_callsheet_note"})
                    return {"reply": out["text"], "toolsUsed": ["add_callsheet_note"], "mode": "ml"}
                asks = pending.get("asks", 0) + 1
                if asks >= 2:
                    _pending_set(sid, None)
                    return {"reply": "No day caught — parked the note. Say “note on day 14 call sheet: …” when you're ready.", "toolsUsed": [], "mode": "ml"}
                _pending_set(sid, {**pending, "asks": asks})
                return {"reply": "Which day — today, tomorrow, or Day N (1–24)?", "toolsUsed": [], "mode": "ml"}
            elif pending.get("slot") == "callsheet_text":
                txt = msg.strip()
                if len(txt) >= 3:
                    day = pending.get("day")
                    if day:
                        _pending_set(sid, None)
                        out = call("add_callsheet_note", day=day, text=txt)
                        _ctx_set(sid, {"lastTool": "add_callsheet_note"})
                        return {"reply": out["text"], "toolsUsed": ["add_callsheet_note"], "mode": "ml"}
                    _pending_set(sid, {"slot": "callsheet_day", "text": txt[:280], "asks": 0})
                    return {"reply": "Got the note — **which day** does it go on? (today, tomorrow, or Day N)", "toolsUsed": [], "mode": "ml"}
                _pending_set(sid, None)
                return {"reply": "That note was too short — parked. Say “note on tomorrow’s call sheet: …” again.", "toolsUsed": [], "mode": "ml"}
            elif pending.get("slot") == "days":
                n = parse_number(msg.lower())
                if n:
                    _pending_set(sid, None)
                    out = call("simulate_slip", days=n)
                    _ctx_set(sid, {"lastTool": "simulate_slip", "lastDay": None})
                    return {"reply": out["text"], "toolsUsed": ["simulate_slip"], "mode": "ml"}
                # user changed the subject? route normally, drop the pending
                if re.search(r"(budget|call sheet|briefing|risk|safety|weather|schedule|conflict)", msg.lower()):
                    _pending_set(sid, None)
                else:
                    asks = pending.get("asks", 0) + 1
                    if asks >= 2:
                        _pending_set(sid, None)
                        return {"reply": "No clear number caught — parked the slip simulation. Ask again with a number when you're ready (e.g. “slip 2 days”).", "toolsUsed": [], "mode": "ml"}
                    _pending_set(sid, {**pending, "asks": asks})
                    return {"reply": "How many days — give me a number between 1 and 14 (e.g. “2”).", "toolsUsed": [], "mode": "ml"}
        # 2) ML intent classification — the local brain decides WHAT is wanted
        intent, conf = (nlu.predict(msg) if nlu.available() else (None, 0.0))
        conf3 = round(conf or 0.0, 3)
        if not intent or conf < nlu.CONFIDENCE_FLOOR:
            return {
                "reply": ("I didn't catch that one. Try:\n• “Briefing for today”\n• “Call sheet for tomorrow”\n"
                          "• “Any conflicts?”\n• “Are we over budget?”\n• “Top risks”\n• “Safety gates”\n"
                          "• “What if we slip 2 days?”\n• “log ₹2.4 lakh transport diesel”\n• “My name is …” — I'll save it."),
                "toolsUsed": [], "mode": "ml", "note": "fallback", "confidence": conf3,
            }

        def _done(text, used, last_tool=None, last_day=None):
            if last_tool:
                ctx_update = {"lastTool": last_tool}
                if last_day is not None:
                    ctx_update["lastDay"] = last_day
                _ctx_set(sid, ctx_update)
            return {"reply": text, "toolsUsed": used, "mode": "ml", "confidence": conf3}

        if intent == "greeting":
            return _done((f"Namaste{greet_name}. Production Manager on set for **{ctx_defaults['title']}**, "
                          f"Day {today} of 24 — tonight's MG Road hero fight. Ask for the **briefing**, "
                          f"**call sheet tomorrow**, **conflicts**, **budget**, **risks**, **safety**, **weather** — "
                          f"or say **what do you know about me** to see your saved profile."), [])

        if intent == "help":
            return _done("\n".join([
                "**I'm your AI Production Manager** — I sit on every number for the shoot. Ask me:",
                "• “Morning briefing” — full Day 13 rundown",
                "• “Call sheet for tomorrow” — printable Day 14 sheet",
                "• “Any conflicts?” — permit × schedule × crew × weather watch-outs",
                "• “Are we over budget?” — burn, overrun, hot departments",
                "• “Top risks” / “critical risks only”",
                "• “Safety gates” — tonight's checklist",
                "• “Weather this week” · “Cast availability — Vikram” · “Overtime report”",
                "• “What if we slip 2 days?” — I'll ask if you leave the number out",
                "• “log ₹2.4 lakh transport diesel” — I keep your budget ledger",
                "• “note on tomorrow's call sheet: …” — notes print on the sheet",
                "• “My name is …” · “I'm the line producer” · “Remember that …” — I save these",
                "• “Clear history” — wipe the board (asks to confirm first)",
            ]), [])

        if intent == "thanks":
            return _done("Anytime. Roll sound, roll camera — and get that NOC before 18:00.", [])

        if intent == "follow_up":
            day_ref = parse_day_ref(q, today)
            tool = ctx.get("lastTool")
            if day_ref and tool in ("get_schedule", "get_day_plan", "compose_briefing", "generate_call_sheet", "generate_call_sheet_pdf"):
                out = call(tool, day=day_ref)
                _ctx_set(sid, {"lastTool": tool, "lastDay": day_ref})
                return {"reply": out["text"], "toolsUsed": [tool], "mode": "ml", "confidence": conf3}
            if day_ref:  # a day was named — answer it instead of asking again
                out = call("get_schedule", day=day_ref)
                return _done(out["text"], ["get_day_plan"], "get_day_plan", day_ref)
            return _done("Which day — today, tomorrow, or Day N?", [])

        if intent == "more_detail":
            findings = C.detect_conflicts(data, store.list_budget_entries())
            crit = [f for f in findings if f["severity"] == "critical"] or findings[:1]
            f = crit[0]
            text = (f"**Deeper cut — {f['id']} [{f['severity'].upper()}]**\n{f['detail']}\n\n"
                    f"**What I'd do:** {f['action']}\n\n**Owner:** see risk register — ask for “risks” for the rest.")
            return _done(text, ["detect_conflicts"])

        if intent == "status":
            out = call("get_production_status"); return _done(out["text"], ["get_production_status"], "get_production_status")

        if intent == "briefing":
            d = parse_day_ref(q, today) or today
            out = call("compose_briefing", day=d); return _done(out["text"], ["compose_briefing"], "compose_briefing", d)

        if intent == "call_sheet":
            d = parse_day_ref(q, today) or today + 1
            out = call("generate_call_sheet", day=d); return _done(out["text"], ["generate_call_sheet"], "generate_call_sheet", d)

        if intent == "call_sheet_pdf":
            d = parse_day_ref(q, today) or today + 1
            out = call("generate_call_sheet_pdf", day=d); return _done(out["text"], ["generate_call_sheet_pdf"], "generate_call_sheet_pdf", d)

        if intent == "schedule":
            d = parse_day_ref(q, today)
            if d:
                out = call("get_schedule", day=d); return _done(out["text"], ["get_day_plan"], "get_day_plan", d)
            if re.search(r"(done|shot|completed|behind|already)", q):
                out = call("get_schedule", range="done")
            else:
                out = call("get_schedule", range="upcoming")
            return _done(out["text"], ["get_schedule"], "get_schedule")

        if intent == "day_plan":
            d = parse_day_ref(q, today) or today
            out = call("get_schedule", day=d); return _done(out["text"], ["get_day_plan"], "get_day_plan", d)

        if intent == "budget_status":
            out = call("get_budget_status"); return _done(out["text"], ["get_budget_status"], "get_budget_status")

        if intent == "conflicts":
            out = call("detect_conflicts"); return _done(out["text"], ["detect_conflicts"], "detect_conflicts")

        if intent == "permits":
            out = call("get_location_permits"); return _done(out["text"], ["get_location_permits"], "get_location_permits")

        if intent == "risks":
            sev = "critical" if "critical" in q else "high" if "high" in q else "medium" if "medium" in q else "low" if "low" in q else None
            out = call("list_risks", severity=sev); return _done(out["text"], ["list_risks"], "list_risks")

        if intent == "safety":
            out = call("get_safety_status"); return _done(out["text"], ["get_safety_status"], "get_safety_status")

        if intent == "weather":
            out = call("get_weather", days=2 if "tomorrow" in q else None); return _done(out["text"], ["get_weather"], "get_weather")

        if intent == "slip":
            n = parse_number(q)
            if not n:
                _pending_set(sid, {"slot": "days", "asks": 0})
                return {"reply": "Happy to model that — **how many days** are we talking? (1–14)", "toolsUsed": [], "mode": "ml", "confidence": conf3}
            out = call("simulate_slip", days=n); return _done(out["text"], ["simulate_slip"], "simulate_slip")

        if intent == "cast":
            name = next((n for n in ("vikram", "meera", "rohit", "nandita", "devang") if n in q), None)
            out = call("get_cast_availability", name=name); return _done(out["text"], ["get_cast_availability"], "get_cast_availability")

        if intent == "overtime":
            out = call("get_overtime_report"); return _done(out["text"], ["get_overtime_report"], "get_overtime_report")

        if intent == "budget_log":
            amount = parse_amount_inr(q)
            if not amount:
                return _done("Tell me the amount — e.g. “log ₹2.4 lakh transport diesel”.", [])
            dept = match_dept(q)
            etype = "adjustment" if re.search(r"credit|refund|rebate|reduce|correction|adjust|wrong|overrun", q) else "actual"
            if dept:
                out = call("add_budget_entry", dept=dept, amount_lakh=amount / 1e5, type=etype, note=q)
                return _done(out["text"], ["add_budget_entry"], "add_budget_entry")
            _pending_set(sid, {"slot": "dept", "amount_inr": amount, "type": etype, "note": q, "asks": 0})
            cap = f"{'+' if amount >= 0 else '−'}{C.fmt_lakh(abs(amount))}"
            return {"reply": f"Logging {cap} — **which department?** (Catering · Transport & Logistics · Locations & Permits · Crew & Labour · Cast · Camera/Grip/Light · Art & Set · Costume & Makeup · Sound · VFX & Post · Contingency · Insurance & Legal)", "toolsUsed": [], "mode": "ml", "confidence": conf3}

        if intent == "budget_list":
            out = call("list_budget_entries"); return _done(out["text"], ["list_budget_entries"], "list_budget_entries")

        if intent == "budget_clear":
            n = store.budget_entry_totals()["count"]
            if n == 0:
                return _done("Your budget log is already empty — figures are at unit baseline.", [])
            _pending_set(sid, {"action": "clear_budget_entries"})
            return {"reply": f"Say **yes, clear budget entries** and I'll wipe your {n} logged entr{'y' if n == 1 else 'ies'}.", "toolsUsed": [], "mode": "ml", "confidence": conf3}

        if intent == "note_add":
            day = parse_day_ref(q, today)
            txt = None
            m_colon = re.search(r"(?:call\s*sheet|callsheet)(?:\s*(?:note|notes))?\s*[:,–—-]+\s*(.{3,280})$", msg, re.I | re.S)
            if m_colon:
                txt = m_colon.group(1).strip()
            elif re.search(r"saying\s+(.{3,280})$", msg, re.I | re.S):
                txt = re.search(r"saying\s+(.{3,280})$", msg, re.I | re.S).group(1).strip()
            if txt:
                if day:
                    out = call("add_callsheet_note", day=day, text=txt)
                    return _done(out["text"], ["add_callsheet_note"], "add_callsheet_note")
                _pending_set(sid, {"slot": "callsheet_day", "text": txt[:280], "asks": 0})
                return {"reply": f"Note caught: “{txt[:120]}” — **which day**? (today, tomorrow, or Day N)", "toolsUsed": [], "mode": "ml", "confidence": conf3}
            _pending_set(sid, {"slot": "callsheet_text", "day": day, "asks": 0})
            return {"reply": "What should the note say?", "toolsUsed": [], "mode": "ml", "confidence": conf3}

        if intent == "note_list":
            out = call("list_callsheet_notes", day=parse_day_ref(q, today)); return _done(out["text"], ["list_callsheet_notes"], "list_callsheet_notes")

        if intent in ("set_name", "set_role", "set_company", "remember_note"):
            if intent == "set_name":
                m = NAME_RX.search(msg)
                if m:
                    name = _tidy_fact_value(m.group(1)).title()
                    if len(name) >= 2:
                        store.set_fact("name", name)
                        return _done(f"Locked in — I'll call you **{name}** from here on. Anything else I should know for today's set?", ["memory_save"])
                return _done("Give me the name — e.g. “my name is Riya Krishnamurthy”.", [])
            if intent == "set_role":
                m = ROLE_RX.search(msg)
                if m:
                    role = _tidy_fact_value(m.group(1)).title()
                    store.set_fact("role", role)
                    return _done(f"Good — **{role}** on the unit. I'll keep your angle in mind (crew calls, gates, and money all shifted your way).", ["memory_save"])
                m2 = re.match(r"(?:i am|i'm|im|this is)\s+(?:the\s+|an?\s+)?([a-z][a-z \-/]{2,40})$", q)
                if m2:
                    role = _tidy_fact_value(m2.group(1)).title()
                    store.set_fact("role", role)
                    return _done(f"Good — **{role}** on the unit. Filed.", ["memory_save"])
                return _done("Which role — line producer, dop, first ad, stunt coordinator, safety officer, location manager…?", [])
            if intent == "set_company":
                m = COMPANY_RX.search(msg)
                if m:
                    company = _tidy_fact_value(m.group(1))
                    if len(company) >= 2:
                        store.set_fact("company", company)
                        return _done(f"Noted — **{company}** is your banner/unit. Filed.", ["memory_save"])
                return _done("Which banner/unit — e.g. “i work for Dharma Films”?", [])
            m = REMEMBER_RX.search(msg)
            if m:
                note = m.group(1).strip().rstrip(".")
                if len(note) >= 3:
                    store.set_fact(f"note:{note[:48].lower()}", note, source="user")
                    return _done(f"**Remembered:** “{note}”. I'll carry it into every briefing from now on.", ["memory_save"])
            return _done("What should I remember — say “remember that …”.", [])

        if intent == "facts_list":
            if not facts:
                return _done("Nothing yet — tell me your name, your role on the unit, or say **“remember …”** and it sticks.", ["memory_read"])
            lines = ["**What I hold on you:**"]
            for k, v in facts.items():
                label = {"name": "You are", "role": "Your role", "company": "Your unit"}.get(k) or ("Note" if k.startswith("note:") else k)
                lines.append(f"• {label}: **{v}**")
            lines.append("\nSay **forget my name**, **forget everything**, or **for the record …** to change this.")
            return _done("\n".join(lines), ["memory_read"])

        if intent == "facts_forget":
            if re.search(r"\bforget (my name|my role|who i am)\b", q):
                store.delete_fact("name"); store.delete_fact("role"); store.delete_fact("company")
                return _done("Done — I've forgotten who you are. We'll start fresh.", ["memory_forget"])
            if re.search(r"\bforget (my |the )?(company|unit|banner)\b", q):
                store.delete_fact("company")
                return _done("Forgotten — your unit/banner is off my board.", ["memory_forget"])
            m = re.match(r"(?:yes,?\s*)?forget (the )?(note|note about)\s+(.{2,60})", q)
            if m:
                store.delete_fact(f"note:{m.group(3).strip()[:30]}")
                return _done("Noted as forgotten (if I had it).", ["memory_forget"])
            store.delete_fact("role")
            return _done("Done — role forgotten.", ["memory_forget"])

        if intent == "memory_clear_all":
            _pending_set(sid, {"action": "clear_memory"})
            return {"reply": "Say **yes, forget everything** and I'll wipe your profile clean.", "toolsUsed": ["memory_pending"], "mode": "ml", "confidence": conf3}

        if intent == "history_clear":
            _pending_set(sid, {"action": "clear_history"})
            return {"reply": "Say **yes, clear history** and I'll wipe this conversation. Your other sessions stay safe in the History tab.", "toolsUsed": [], "mode": "ml", "confidence": conf3}

        return _done("I didn't catch that one.", [])  # unreachable — all intents enumerated

    def answer(message: str, session_id: str | None = None):
        global current_session_id
        msg = (message or "").strip()
        sid = store.ensure_session(session_id or store.new_session_id())
        current_session_id = sid

        if not msg:
            return {"reply": "Say the word, boss. (Try “briefing”.)", "toolsUsed": [], "mode": "ml", "sessionId": sid}

        store.add_message(sid, "user", msg)

        if llm.nvidia_available():
            result = llm.nim_answer(msg, sid, tools=tools, by_name=by_name, ctx_defaults=ctx_defaults, today=today)
            if result is None:
                result = ml_answer(msg, sid)
                result["note"] = ("NVIDIA NIM unavailable/slow (or the model rejected the tools schema) — "
                                  "answered with the local ML model. Set NVIDIA_MODEL to a function-calling capable free model.")
        else:
            result = ml_answer(msg, sid)
        if not nlu.available() and result.get("mode") == "ml":
            result["note"] = "Local ML model unavailable — run scripts/train_intent_model.py to rebuild models/intent_model.joblib."
        result["sessionId"] = sid
        store.add_message(sid, "assistant", result.get("reply", ""), result.get("toolsUsed") or [])
        return result

    return {
        "tools": tools,
        "ctx": ctx_defaults,
        "modelLoaded": lambda: nlu.available(),
        "model": llm.model_name() if llm.nvidia_available() else (nlu.info().get("model") or "unavailable"),
        "intents": nlu.info().get("intents", 0),
        "nvidia": llm.nvidia_available,
        "nvidiaModel": llm.model_name,
        "answer": answer,
    }
