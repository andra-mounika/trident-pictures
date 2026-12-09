"""
compute.py — deterministic engine for the AI Production Manager.
Pure functions over the production dataset. Shared by the HTTP layer and the agent.
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta

DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "production.json")

SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def load_data(file: str | None = None) -> dict:
    with open(file or DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


# ── formatting (Indian numbering) ─────────────────────────────────────────

def inr(n) -> str:
    n = int(n or 0)
    s = str(abs(n))
    if len(s) > 3:
        last3, rest = s[-3:], s[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        groups.insert(0, rest)
        s = ",".join(groups + [last3])
    return ("-" if n < 0 else "") + "₹" + s


def fmt_cr(n, dp: int = 2) -> str:
    return f"₹{(n or 0) / 1e7:.{dp}f} Cr"


def fmt_lakh(n) -> str:
    return f"₹{(n or 0) / 1e5:.1f} L"


def fmt_date_long(iso: str) -> str:
    d = date.fromisoformat(iso)
    return d.strftime("%a, %-d %b %Y")


def inr_to_cr(n) -> float:
    return (n or 0) / 1e7


# ── derived views ─────────────────────────────────────────────────────────

def get_location(data: dict, lid: str):
    return next((l for l in data["locations"] if l["id"] == lid), None)


def get_day(data: dict, day_or_date):
    if isinstance(day_or_date, int):
        return next((d for d in data["days"] if d["day"] == day_or_date), None)
    s = str(day_or_date).strip()
    if s.isdigit():
        return next((d for d in data["days"] if d["day"] == int(s)), None)
    return next((d for d in data["days"] if d["date"] == s), None)


def get_today_day_number(data: dict):
    t = next((d for d in data["days"] if d["status"] == "today"), None)
    return t["day"] if t else None


def scenes_for_day(data: dict, day_num: int) -> list[dict]:
    return [s for s in data["scenes"] if s["day"] == day_num]


def day_full_details(data: dict, day_num: int):
    day = get_day(data, day_num)
    if not day:
        return None
    return {
        **day,
        "location": get_location(data, day["locationId"]),
        "scenes": scenes_for_day(data, day_num),
        "weather": next((w for w in data["weather"] if w["date"] == day["date"]), None),
    }


# ── budget ────────────────────────────────────────────────────────────────

def budget_summary(data: dict, entries: list | None = None) -> dict:
    entries = entries or []

    def dept_sum(dept: str, type_: str) -> int:
        return sum(int(e.get("amount", 0)) for e in entries if e.get("dept") == dept and e.get("type") == type_)

    total_alloc = sum(b["allocated"] for b in data["budget"])
    user_actual = sum(int(e.get("amount", 0)) for e in entries if e.get("type") == "actual")
    user_adjustment = sum(int(e.get("amount", 0)) for e in entries if e.get("type") == "adjustment")
    total_spent = sum(b["spent"] for b in data["budget"]) + user_actual
    projected_final = sum(b.get("projectedFinal", b["allocated"]) + dept_sum(b["dept"], "adjustment") for b in data["budget"])
    hot = []
    for b in data["budget"]:
        pf = b.get("projectedFinal", b["allocated"]) + dept_sum(b["dept"], "adjustment")
        over = pf - b["allocated"]
        eff_spent = b["spent"] + dept_sum(b["dept"], "actual")
        if over > 0:
            hot.append({**b, "spent": eff_spent, "projectedFinal": pf, "over": over, "pct": (eff_spent / b["allocated"]) * 100})
    hot.sort(key=lambda x: x["over"], reverse=True)
    raw_contingency = next((b for b in data["budget"] if b["dept"] == "Contingency"), None)
    contingency = (
        {**raw_contingency,
         "spent": raw_contingency["spent"] + dept_sum("Contingency", "actual"),
         "projectedFinal": raw_contingency.get("projectedFinal", raw_contingency["allocated"]) + dept_sum("Contingency", "adjustment")}
        if raw_contingency else None
    )
    return {
        "totalAllocated": total_alloc,
        "totalSpent": total_spent,
        "projectedFinal": projected_final,
        "projectedOverrun": projected_final - total_alloc,
        "burnPct": (total_spent / total_alloc) * 100,
        "dailyBurn": total_spent / 12.5,
        "hotDepartments": hot,
        "contingency": contingency,
        "userActual": user_actual,
        "userAdjustment": user_adjustment,
        "userEntryCount": len(entries),
    }


def effective_lines(data: dict, entries: list | None = None) -> list[dict]:
    """Budget lines merged with the user's logged entries (for dashboards/UIs)."""
    entries = entries or []

    def dept_sum(dept, type_):
        return sum(int(e.get("amount", 0)) for e in entries if e.get("dept") == dept and e.get("type") == type_)

    out = []
    for b in data["budget"]:
        act = dept_sum(b["dept"], "actual")
        adj = dept_sum(b["dept"], "adjustment")
        out.append({
            **b,
            "spent": b["spent"] + act,
            "projectedFinal": b.get("projectedFinal", b["allocated"]) + adj,
            "userActual": act,
            "userAdjustment": adj,
        })
    return out


# ── KPIs ──────────────────────────────────────────────────────────────────

def kpis(data: dict, entries: list | None = None) -> dict:
    b = budget_summary(data, entries)
    critical = sum(1 for r in data["risks"] if r["severity"] == "critical" and r["status"] != "closed")
    open_risks = sum(1 for r in data["risks"] if r["status"] != "closed")
    safety_done = sum(1 for s in data["safetyToday"] if s["done"])
    k = dict(data["kpis"])
    k.update(
        budgetBurnPct=round(b["burnPct"], 1),
        projectedOverrunCr=round(inr_to_cr(b["projectedOverrun"]), 2),
        openRisks=open_risks,
        criticalRisks=critical,
        safetyScore=safety_done,
        safetyTotal=len(data["safetyToday"]),
        scenesShot=data["production"]["scenesCompleted"],
        scenesTotal=data["production"]["totalScenes"],
        pagesShot=data["production"]["pagesShot"],
        pagesTotal=data["production"]["scriptPages"],
        daysElapsed=12.5,
        daysTotal=data["production"]["totalShootDays"],
    )
    return k


# ── conflict / watch-out engine ───────────────────────────────────────────

def detect_conflicts(data: dict, entries: list | None = None) -> list[dict]:
    findings: list[dict] = []
    entries = entries or []

    # 1) Permit validity vs scheduled shoot date
    for day in data["days"]:
        if day["status"] == "done":
            continue
        loc = get_location(data, day["locationId"])
        if not loc:
            continue
        if day["date"] < loc["permitStart"] or day["date"] > loc["permitEnd"]:
            scs = ", ".join(s["scene"] for s in scenes_for_day(data, day["day"]))
            findings.append({
                "id": f"C-PERMIT-{day['day']}",
                "severity": "critical",
                "category": "Permit",
                "title": f"Day {day['day']} ({fmt_date_long(day['date'])}) shoots {loc['name'].split('—')[0].strip()} outside its permit window",
                "detail": f"Permit valid {fmt_date_long(loc['permitStart'])} → {fmt_date_long(loc['permitEnd'])}; Day {day['day']} is {fmt_date_long(day['date'])}{(' · scenes ' + scs) if scs else ''}. {loc.get('notes', '')}",
                "action": "Apply today for validity change to Dec 07, or swap the Lalbagh block with the Palace Hotel dates (needs hotel NOC). Do not roll the unit onto the location without this resolved.",
            })

    # 2) Crew unavailable vs stunt scenes
    for member in data["keyCrew"]:
        for d in member.get("unavailable", []):
            day = next((x for x in data["days"] if x["date"] == d and x["status"] != "done"), None)
            if not day:
                continue
            stunt_scenes = [s for s in scenes_for_day(data, day["day"]) if s["stunt"]]
            if stunt_scenes:
                findings.append({
                    "id": f"C-CREW-{day['day']}",
                    "severity": "critical",
                    "category": "Crew / Stunts",
                    "title": f"{member['name']} unavailable {fmt_date_long(d)} — Day {day['day']} has stunt scene(s)",
                    "detail": f"{', '.join('Sc ' + s['scene'] for s in stunt_scenes)} require the stunt coordinator. Reason: {member.get('unavailableReason', 'not available')}.",
                    "action": "Move the kitchen-fight block to Day 18 (Ravishankar available Dec 05) or book a deputy stunt coordinator (indicative ₹1.4L + ₹60k/day) with the DOP sign-off.",
                })

    # 3) Safety blockers for tonight
    for item in data["safetyToday"]:
        if not item["done"] and item["critical"]:
            findings.append({
                "id": f"C-SAFETY-{item['id']}",
                "severity": "critical",
                "category": "Safety",
                "title": f"Safety gate open: {item['item']}",
                "detail": f"Owner: {item['owner']}. This is a hard gate for the night shoot — the unit does not roll without it.",
                "action": "Escalate to the line producer now; if unresolved by 18:00, restrict the night to base-camp-only coverage.",
            })

    # 4) Weather vs exterior schedule
    for day in data["days"]:
        if day["status"] == "done":
            continue
        w = next((x for x in data["weather"] if x["date"] == day["date"]), None)
        if not w:
            continue
        ext_scenes = [s for s in scenes_for_day(data, day["day"]) if s["heading"].startswith("EXT.")]
        if ext_scenes and w["rainPct"] >= 55:
            findings.append({
                "id": f"C-WX-{day['day']}",
                "severity": "high" if w["rainPct"] >= 65 else "medium",
                "category": "Weather",
                "title": f"Day {day['day']} ({fmt_date_long(day['date'])}): {w['rainPct']}% rain risk vs {len(ext_scenes)} exterior scene(s)",
                "detail": f"{', '.join('Sc ' + s['scene'] for s in ext_scenes)} · forecast: {w['condition']} · {w['tempC']}°C.",
                "action": (
                    "Already mitigated — exterior unit moved into the RV Studios Tunnel Set (cover). Verify rain deflectors and generator fuel."
                    if day["day"] in (14, 15)
                    else "Sequence the exterior coverage before 11:00 and hold an interior cover set for the back half of the day."
                ),
            })

    # 5) Overtime pressure
    ot_days = [d for d in data["days"] if d["estHours"] >= 10.5 and d["status"] != "done"]
    if ot_days:
        findings.append({
            "id": "C-OT-PROJ",
            "severity": "high",
            "category": "Labour / Budget",
            "title": f"{len(ot_days)} scheduled day(s) at ≥10.5 hrs — overtime projected ≈ ₹20.0 L",
            "detail": f"Days {', '.join(str(d['day']) for d in ot_days)} · unit average {data['kpis']['avgHoursPerDay']} h/day vs 9 h guidance · {data['kpis']['mealPenalties']} meal penalties banked so far.",
            "action": "Pre-light night interiors the evening prior; tighten Day 23 call to 07:30; split company moves; cap night allowances.",
        })

    # 6) Budget hot departments
    b = budget_summary(data, entries)
    if b["hotDepartments"]:
        total_over = sum(d["over"] for d in b["hotDepartments"])
        detail = " · ".join(f"{d['dept']}: +{fmt_lakh(d['over'])} (spent {fmt_cr(d['spent'])} of {fmt_cr(d['allocated'])})" for d in b["hotDepartments"])
        findings.append({
            "id": "C-BUDGET-HOT",
            "severity": "medium",
            "category": "Budget",
            "title": f"{len(b['hotDepartments'])} departments project over allocation (combined {fmt_lakh(total_over)})",
            "detail": detail,
            "action": "Review hot accounts weekly with the production accountant; transport diesel-card audit; negotiate MG Road barricade overtime flat-fee.",
        })

    # 7) Heavy cast load
    sethi = next((c for c in data["cast"] if c["name"] == "Vikram Sethi"), None)
    if sethi and len(sethi["daysBooked"]) / data["production"]["totalShootDays"] >= 0.75:
        findings.append({
            "id": "C-CAST-LOAD",
            "severity": "medium",
            "category": "Cast",
            "title": f"Vikram Sethi booked {len(sethi['daysBooked'])} of {data['production']['totalShootDays']} shoot days ({round(len(sethi['daysBooked']) / data['production']['totalShootDays'] * 100)}%)",
            "detail": "Back-to-back night blocks (Days 13, 15, 20, 23, 24) with no recovery day. Physical near-miss + 11-hour nights.",
            "action": "Insert a recovery half-day after Day 15 and cap night blocks; discuss with acting coach and safety officer.",
        })

    # 8) Hotel buyout cliff
    findings.append({
        "id": "C-HOTEL-CLIFF",
        "severity": "medium",
        "category": "Locations / Budget",
        "title": "Palace Orchid buyout ends Dec 12 — any slip beyond Day 24 triggers re-negotiation",
        "detail": "Full-floor buyout runs Dec 08 → Dec 12 only. A 1–2 day slip beyond wrap voids the flat rate and moves to rack rate (≈₹15L+/day) plus re-shot facade/rooftop windows.",
        "action": "Hold a contingency conversation with the hotel GM today; pre-negotiate a 2-day extension rate (target ≤₹12L/day) before it is needed.",
    })

    # 9) Positive signal
    findings.append({
        "id": "C-AHEAD",
        "severity": "info",
        "category": "Schedule",
        "title": "Unit is running ~0.5 day ahead of plan",
        "detail": "Day 12 (MG Road plates) wrapped 16:00 vs 20:00 planned — banked time can absorb the Day 13 police-NOC risk window.",
        "action": "Bank the surplus into Day 14 tunnel chase (needs 2nd camera window).",
    })

    findings.sort(key=lambda f: SEV_ORDER.get(f["severity"], 9))
    return findings


# ── briefing ──────────────────────────────────────────────────────────────

def compose_briefing(data: dict, day_num: int | None = None, entries: list | None = None) -> str:
    if day_num is None:
        day_num = get_today_day_number(data)
    day = day_full_details(data, day_num)
    b = budget_summary(data, entries)
    pending_safety = [s for s in data["safetyToday"] if not s["done"]]
    top_risks = sorted(
        (r for r in data["risks"] if r["status"] != "closed"),
        key=lambda r: r["likelihood"] * r["impact"],
        reverse=True,
    )[:3]

    L = []
    L.append(f"**{data['production']['title']} — Day {day['day']} of {data['production']['totalShootDays']} briefing**")
    L.append(f"{fmt_date_long(day['date'])} · {'NIGHT' if day['kind'] == 'night' else day['kind'].upper()} shoot · {day['location']['name']}")
    L.append("")
    traffic = "traffic stop 22:00–04:00 · " if day["kind"] == "night" else ""
    L.append(f"**Call:** crew call {day['call']} · est. wrap {day['wrap']} ({day['estHours']} hrs) · {traffic}{day['title']}")
    wx = day.get("weather")
    L.append(f"**Weather:** {wx['condition'] + ', ' + str(wx['tempC']) + '°C, rain ' + str(wx['rainPct']) + '%' if wx else 'not logged'}")
    L.append("")
    L.append(f"**On set today** (Sc {', Sc '.join(s['scene'] for s in day['scenes'])}):")
    for s in day["scenes"]:
        L.append(f"• Sc {s['scene']} — {s['heading']} · {s['pages']} pgs · {s['brief']}")
    L.append("")
    p, pages_pct = data["production"], round(data["production"]["pagesShot"] / data["production"]["scriptPages"] * 100)
    L.append(f"**Pages shot:** {p['pagesShot']}/{p['scriptPages']} ({pages_pct}%) · **Scenes:** {p['scenesCompleted']}/{p['totalScenes']}")
    L.append(f"**Budget:** burned {fmt_cr(b['totalSpent'])} of {fmt_cr(b['totalAllocated'])} ({b['burnPct']:.1f}%) · projected final {fmt_cr(b['projectedFinal'])} (+{fmt_lakh(max(0, b['projectedOverrun']))})")
    if b["userEntryCount"]:
        L.append(f"**Your budget log:** +{fmt_lakh(b['userActual'])} actual across {b['userEntryCount']} entr{'y' if b['userEntryCount'] == 1 else 'ies'} logged with me")
    L.append("**Banked time:** half a day ahead — Day 12 wrapped early.")
    L.append("")
    if pending_safety:
        L.append(f"**Safety — {len(pending_safety)} OPEN gate(s):**")
        for s in pending_safety:
            L.append(f"• [{'CRITICAL' if s['critical'] else 'low'}] {s['item']} — {s['owner']}")
    else:
        L.append("**Safety:** all gates green for tonight.")
    L.append("")
    L.append("**Top risks to walk onto set with:**")
    for r in top_risks:
        L.append(f"• [{r['severity'].upper()}] {r['title']}")
    L.append("")
    L.append("**Decisions needed before 18:00:** police NOC for the traffic stop · rain-rig go/no-go · Lalbagh permit swap (Day 19) · stunt cover for Day 15.")
    return "\n".join(L)


# ── call sheet ────────────────────────────────────────────────────────────

def call_sheet_text(data: dict, day_num: int, notes: list | None = None):
    day = day_full_details(data, day_num)
    if not day:
        return None
    line = "─" * 58
    L = []
    L.append(line)
    L.append(f"  {data['production']['title']}  ·  CALL SHEET  ·  DAY {day['day']} OF {data['production']['totalShootDays']}")
    L.append(f"  {fmt_date_long(day['date'])}   ·   Unit: {data['production']['unit']}")
    L.append(line)
    L.append("")
    L.append(f"  LOCATION    {day['location']['name']}")
    L.append(f"              {day['location'].get('notes', '')}")
    L.append(f"  CREW CALL   {day['call']}      FIRST SHOT  ~{'17:45' if day['kind'] == 'night' else '09:30'}")
    L.append(f"  WRAP (EST)  {day['wrap']}     TOTAL       {day['estHours']} hrs")
    if day["kind"] == "night":
        L.append("  TRAFFIC     MG Road stop 22:00–04:00 · marshals both ends")
    L.append("")
    wx = day.get("weather")
    L.append(f"  WEATHER     {wx['condition'] + ' · ' + str(wx['tempC']) + '°C · rain ' + str(wx['rainPct']) + '%' if wx else 'TBC'}")
    if wx and wx["rainPct"] >= 30:
        L.append("              Rain rig decision by 18:00 · cover set: RV Studios Tunnel (if wet)")
    L.append("")
    L.append("  SCENES")
    for s in day["scenes"]:
        L.append(f"   • Sc {s['scene']:<4} {s['heading']}")
        L.append(f"          {s['pages']} pgs · est {s['estHours']}h · cast: {', '.join(s['cast'])}")
        L.append(f"          {s['brief']}")
    L.append("")
    L.append("  CAST (call = crew call − 90m unless noted)")
    for c in data["cast"]:
        if any(c["name"] in " ".join(s["cast"]) for s in day["scenes"]):
            L.append(f"   • {c['name']:<18} as {c['character']}")
    L.append("")
    open_safety = [s for s in data["safetyToday"] if not s["done"]]
    L.append("  SAFETY GATES")
    L.append("\n".join(f"   • [OPEN] {s['item']} — {s['owner']}" for s in open_safety) if open_safety else "   • All gates green.")
    L.append("")
    L.append("  NOTES")
    L.append(f"   {day['notes']}")
    if notes:
        L.append("")
        L.append("  UNIT NOTES (added by you)")
        for n in notes:
            L.append(f"   • {n}")
    L.append("")
    L.append("  PRODUCTION OFFICE  +91 80 4900 0013  ·  AD (1st)  Priya Nair  +91 98451 00013")
    L.append("  HOSPITAL (nearest) Apollo 24/7, Bannerghatta Rd  ·  AMBULANCE ON SITE")
    L.append(line)
    return "\n".join(L)


# ── slip simulation ───────────────────────────────────────────────────────

def simulate_slip(data: dict, days: int, entries: list | None = None) -> dict:
    days = max(1, min(14, int(days or 1)))
    entries = entries or []
    key_crew_daily = sum(c["dayRateINR"] for c in data["keyCrew"])
    cast_daily_avg = sum(c["dayRateINR"] * len(c["daysBooked"]) for c in data["cast"]) / data["production"]["totalShootDays"]
    payroll_per_day = key_crew_daily + cast_daily_avg
    all_in_per_day = budget_summary(data, entries)["dailyBurn"]
    point_per_day = round(payroll_per_day * 0.45 + all_in_per_day * 0.55)
    total = point_per_day * days

    d = date.fromisoformat(data["production"]["shootEnd"])
    added = 0
    while added < days:
        d += timedelta(days=1)
        if d.weekday() != 6:  # skip Sundays
            added += 1
    new_end = d.isoformat()

    b = budget_summary(data, entries)
    contingency_left = (b["contingency"] or {}).get("allocated", 0) - (b["contingency"] or {}).get("spent", 0)
    contingency_after = contingency_left - total

    return {
        "days": days,
        "payrollPerDay": round(payroll_per_day),
        "allInPerDay": round(all_in_per_day),
        "pointPerDay": point_per_day,
        "totalSlipCost": total,
        "newWrapDate": new_end,
        "contingencyLeft": contingency_left,
        "contingencyAfter": contingency_after,
        "contingencyExhausted": contingency_after < 0,
        "notes": [
            "Palace Orchid buyout ends Dec 12 — slip beyond wrap voids flat rate (rack-rate exposure ≈₹12–15L/day).",
            "RV Studios Tunnel Set paid through Dec 05 — extra days there are not billable; safehouse re-hire needs owner sign-off.",
            "VFX (Nebula FX) holds delivery against principal photography — slip cascades into the post calendar.",
            "Vikram Sethi’s next commitment (advertising film, Jan 2027) — slip compresses pickup windows.",
        ],
    }


# ── overtime ──────────────────────────────────────────────────────────────

def overtime_report(data: dict) -> dict:
    heavy = [d for d in data["days"] if d["estHours"] >= 10.5]
    total_est = sum(d["estHours"] for d in data["days"])
    return {
        "avgScheduledHours": round(total_est / len(data["days"]), 1),
        "heavyDays": [{"day": d["day"], "date": d["date"], "estHours": d["estHours"], "kind": d["kind"]} for d in heavy],
        "mealPenalties": data["kpis"]["mealPenalties"],
        "projectedExcessINR": 3600000,
        "guidanceHours": 9,
    }
