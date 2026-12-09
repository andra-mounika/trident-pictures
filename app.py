"""
app.py — AI Production Manager, Python base (Flask).

Run:
    python3 app.py                 # → http://localhost:4173
    PORT=8080 python3 app.py
    python3 app.py                                  # local ML brain — no keys, no network
    NVIDIA_API_KEY=nvapi-... python3 app.py      # free NVIDIA NIM brain (build.nvidia.com)

Memory: every input is persisted in data/memory.db (SQLite) — sessions,
messages, learned profile facts, safety-gate state.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import io
from flask import Flask, jsonify, request, send_from_directory, send_file, abort

import compute as C
import store
import callsheet_pdf as CPDF
from agent import build_agent

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(BASE_DIR, "public")
PORT = int(os.environ.get("PORT", "4173"))

store.init()

# ── shared mutable production state (safety gates persist via sqlite) ──────
DATA = C.load_data()
for item in DATA["safetyToday"]:
    eff = store.safety_overrides().get(item["id"])
    if eff is not None:
        item["done"] = eff

agent = build_agent(DATA)


def rebuild_agent() -> None:
    global agent
    agent = build_agent(DATA)


def safety_score():
    done = sum(1 for s in DATA["safetyToday"] if s["done"])
    return done, len(DATA["safetyToday"])


def dashboard_payload():
    entries = store.list_budget_entries()
    b = C.budget_summary(DATA, entries)
    days = [
        {**d, "locationName": (C.get_location(DATA, d["locationId"]) or {}).get("name", ""), "sceneCount": len(d["scenes"])}
        for d in DATA["days"]
    ]
    facts = store.get_facts()
    done, total = safety_score()
    return {
        "production": DATA["production"],
        "kpis": C.kpis(DATA, entries),
        "days": days,
        "scenes": DATA["scenes"],
        "budget": {"lines": C.effective_lines(DATA, entries), "summary": b},
        "budgetEntries": store.budget_entry_totals(),
        "callsheetNotes": store.list_callsheet_notes(),
        "risks": DATA["risks"],
        "safetyToday": DATA["safetyToday"],
        "weather": DATA["weather"],
        "keyCrew": DATA["keyCrew"],
        "cast": DATA["cast"],
        "locations": DATA["locations"],
        "alerts": C.detect_conflicts(DATA, entries),
        "agent": {"modelLoaded": agent["modelLoaded"](), "model": agent["model"], "intents": agent["intents"], "nvidia": agent["nvidia"](), "nvidiaModel": agent["nvidiaModel"](), "todayNum": C.get_today_day_number(DATA)},
        "profile": {
            "name": facts.get("name"),
            "role": facts.get("role"),
            "company": facts.get("company"),
            "totalInputs": store.total_inputs(),
            "sessions": len(store.list_sessions(1000)),
        },
        "generatedAt": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(timespec="seconds"),
    }


# ── app ───────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=None)


@app.get("/")
def index():
    return send_from_directory(PUBLIC_DIR, "index.html")


@app.get("/api/health")
def health():
    done, total = safety_score()
    return jsonify(ok=True, service="ai-production-manager", base="python", safety=f"{done}/{total}")


@app.get("/api/dashboard")
def dashboard():
    return jsonify(dashboard_payload())


@app.get("/api/day/<int:day_num>")
def day_detail(day_num: int):
    d = C.day_full_details(DATA, day_num)
    if not d:
        return jsonify(error="day not found"), 404
    return jsonify(d)


@app.get("/api/callsheet/<int:day_num>")
def callsheet(day_num: int):
    notes = [n["text"] for n in store.list_callsheet_notes(day_num)]
    sheet = C.call_sheet_text(DATA, day_num, notes=notes)
    if not sheet:
        return jsonify(error="day not found"), 404
    return sheet, 200, {"Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store"}


@app.get("/api/callsheet/<int:day_num>/pdf")
def callsheet_pdf(day_num: int):
    notes = [n["text"] for n in store.list_callsheet_notes(day_num)]
    pdf = CPDF.build_callsheet_pdf(DATA, day_num, notes=notes)
    if not pdf:
        return jsonify(error="day not found"), 404
    return send_file(
        io.BytesIO(pdf),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=CPDF.callsheet_filename(DATA, day_num),
        max_age=0,
    )


@app.get("/api/agent/tools")
def agent_tools():
    return jsonify(
        modelLoaded=agent["modelLoaded"](),
        model=agent["model"],
        intents=agent["intents"],
        nvidia=agent["nvidia"](),
        nvidiaModel=agent["nvidiaModel"](),
        tools=[{"name": t["name"], "description": t["description"], "parameters": t["parameters"]} for t in agent["tools"]],
    )


@app.post("/api/agent")
def agent_endpoint():
    body = request.get_json(silent=True) or {}
    message = body.get("message", "")
    session_id = body.get("sessionId") or None
    if not isinstance(message, str):
        return jsonify(error="message must be a string"), 400
    result = agent["answer"](message, session_id)
    return jsonify(result)


@app.get("/api/history")
def history_list():
    return jsonify(sessions=store.list_sessions(limit=60), totalInputs=store.total_inputs())


@app.get("/api/history/<session_id>")
def history_detail(session_id: str):
    return jsonify(sessionId=session_id, messages=store.get_history(session_id, limit=200))


@app.delete("/api/history/<session_id>")
def history_delete_session(session_id: str):
    return jsonify(deleted=store.delete_session(session_id))


@app.delete("/api/history")
def history_clear():
    return jsonify(cleared=store.clear_all_history())


@app.get("/api/memory")
def memory_get():
    facts = store.get_facts()
    return jsonify(facts=facts, totalInputs=store.total_inputs(), sessions=len(store.list_sessions(1000)))


@app.delete("/api/memory")
def memory_clear():
    body = request.get_json(silent=True) or {}
    if body.get("confirm") is not True:
        return jsonify(error="send {\"confirm\": true} to wipe learned facts"), 400
    return jsonify(cleared=store.clear_facts())


@app.delete("/api/memory/<path:key>")
def memory_delete_key(key: str):
    return jsonify(deleted=store.delete_fact(key))


@app.post("/api/safety/toggle")
def safety_toggle():
    body = request.get_json(silent=True) or {}
    item = next((s for s in DATA["safetyToday"] if s["id"] == body.get("id")), None)
    if not item:
        return jsonify(error="unknown safety item"), 404
    item["done"] = not item["done"]
    store.set_safety(item["id"], item["done"])
    rebuild_agent()  # keep the agent's answers in sync with the gates
    done, total = safety_score()
    return jsonify(safetyToday=DATA["safetyToday"], safetyScore=done, safetyTotal=total)


@app.post("/api/safety/reset")
def safety_reset():
    store.clear_safety()
    fresh = C.load_data()
    DATA.clear()
    DATA.update(fresh)
    rebuild_agent()
    done, total = safety_score()
    return jsonify(ok=True, safetyToday=DATA["safetyToday"], safetyScore=done, safetyTotal=total)


@app.get("/api/budget/entries")
def budget_entries_list():
    return jsonify(entries=store.list_budget_entries(60), totals=store.budget_entry_totals())


@app.post("/api/budget/entry")
def budget_entry_add():
    body = request.get_json(silent=True) or {}
    valid = {b["dept"].lower(): b["dept"] for b in DATA["budget"]}
    dept_key = str(body.get("dept", "")).lower().strip()
    dept = valid.get(dept_key)
    if not dept:
        # tolerate partial / keyword-ish matches from free input
        dept = next((v for k, v in valid.items() if dept_key and (dept_key in k or k in dept_key)), None)
    if not dept:
        return jsonify(error="unknown department", departments=sorted(valid.values())), 400
    try:
        amount = int(round(float(body.get("amount", 0))))
    except (TypeError, ValueError):
        return jsonify(error="amount must be a number (INR, signed)"), 400
    if amount == 0:
        return jsonify(error="amount cannot be zero"), 400
    note = str(body.get("note", "")).strip()[:280]
    etype = body.get("type") if body.get("type") in ("actual", "adjustment") else ("actual" if amount > 0 else "adjustment")
    entry_id = store.add_budget_entry(dept, etype, amount, note)
    return jsonify(ok=True, id=entry_id, dept=dept, type=etype, amount=amount,
                   totals=store.budget_entry_totals())


@app.delete("/api/budget/entries")
def budget_entries_clear():
    return jsonify(cleared=store.clear_budget_entries())


@app.delete("/api/budget/entry/<int:entry_id>")
def budget_entry_delete(entry_id: int):
    return jsonify(deleted=store.delete_budget_entry(entry_id))


@app.get("/api/callsheet-note/<int:day_num>")
def callsheet_notes_get(day_num: int):
    return jsonify(notes=store.list_callsheet_notes(day_num))


@app.post("/api/callsheet-note")
def callsheet_notes_add():
    body = request.get_json(silent=True) or {}
    try:
        day = int(body.get("day"))
    except (TypeError, ValueError):
        return jsonify(error="day must be a number (1–24)"), 400
    text = str(body.get("text", "")).strip()
    if not (1 <= day <= 24):
        return jsonify(error="day out of range (1–24)"), 400
    if len(text) < 3 or len(text) > 280:
        return jsonify(error="note must be 3–280 characters"), 400
    note_id = store.add_callsheet_note(day, text)
    return jsonify(ok=True, id=note_id, day=day, text=text)


@app.delete("/api/callsheet-note/<int:note_id>")
def callsheet_notes_delete(note_id: int):
    return jsonify(deleted=store.delete_callsheet_note(note_id))


@app.get("/<path:path>")
def static_files(path: str):
    # send_from_directory blocks path traversal on its own
    full = os.path.join(PUBLIC_DIR, path)
    if os.path.isdir(full):
        abort(404)
    try:
        return send_from_directory(PUBLIC_DIR, path)
    except Exception:
        abort(404)


if __name__ == "__main__":
    mode = (f"NVIDIA NIM · {agent['nvidiaModel']()} (free hosted · build.nvidia.com) — local ML as offline fallback" if agent["nvidia"]() else f"ML · local intent model ({agent['model']} · {agent['intents']} intents) — no API key needed")
    print("  ▲  MONSOON PROTOCOL — AI Production Manager")
    print(f"  ▲  http://localhost:{PORT}   (bound 0.0.0.0)")
    print(f"  ▲  Python base · Flask {__import__('importlib.metadata', fromlist=['version']).version('flask')} · Agent mode: {mode}")
    print(f"  ▲  Memory: data/memory.db (sessions · messages · facts · safety gates)")
    app.run(host="0.0.0.0", port=PORT, threaded=True, debug=False)
