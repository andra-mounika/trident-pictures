# 🎬 MONSOON PROTOCOL — AI Production Manager

An on-set **AI Production Manager agent** for an espionage thriller shooting in Bengaluru (Nov 16 → Dec 12, 2026).
Live dark-cinematic web dashboard + an embedded **interactive agent that remembers you** — built on a **Python (Flask) base** with **persistent SQLite memory**. No build step, no framework on the frontend, fully runnable offline. The agent runs on **NVIDIA's free hosted NIM models** (your free key is **included in this package** via `.env` — see the warning below) with automatic fallback to the **local scikit-learn ML intent model** (**no network needed**). It can also generate **print-ready PDF call sheets** (one click or just ask).

---

## Quick start

```bash
pip install -r requirements.txt   # flask · scikit-learn · joblib · fpdf2
cd ai-production-manager
python3 app.py             # → http://localhost:4173
```

Your **free NVIDIA key is pre-wired** in `.env` — the agent boots straight into **NVIDIA NIM mode** (`moonshotai/kimi-k3.1-pro`). No setup beyond `pip install`.

> ⚠️ **Key included — handle with care.** This package ships your personal NVIDIA free-tier key in `.env`. Anyone holding the zip can spend your free quota. If you share this package or post it anywhere, **rotate the key** at [build.nvidia.com](https://build.nvidia.com) first (or delete `.env` — the app then runs fully on the offline ML brain, nothing else breaks).

Ask it things:

- **“Morning briefing”** — the full Day 13 rundown
- **“Call sheet for tomorrow”** — printable Day 14 sheet
- **“Call sheet PDF”** — downloadable, print-ready A4 **PDF** call sheet (or the **Download PDF** button in the sheet viewer)
- **“Any conflicts?”** — permit × schedule × crew × weather watch-outs
- **“What if we slip?”** → it asks **“how many days?”** → answer **“2”** → full cost model
- **“My name is Riya”** → saved. **“What do you know about me?”** → recalled.
- **“What about tomorrow?”** — continues your last thread

### NVIDIA free models (build.nvidia.com) — pre-wired in this package

NVIDIA's **build.nvidia.com** hosts capable open models behind a **free** OpenAI-compatible API — and this package already carries your key in **`.env`** (auto-loaded at startup, no exports needed):

```
NVIDIA_API_KEY=nvapi-…          # your free key — see the warning above
NVIDIA_MODEL=moonshotai/kimi-k3.1-pro
NVIDIA_REASONING_EFFORT=low     # nimble tool-routing; set to "none" for plain chat models
```

The hosted model drives **function-calling over the same deterministic tools** (temperature 0.3, `reasoning_effort=low`). The NVIDIA free tier is shared and often queued — when it answers (or when the model/key/quota fails), the agent handles it: healthy NIM → answers via NVIDIA (shown as **NVIDIA · FREE** in the agent badge, `mode: "nvidia"`); anything else → **falls back to the local ML brain automatically** and says so inline. The app never hard-fails.

```bash
NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b python3 app.py   # swap model (any id on your key)
NVIDIA_API_KEY=                   python3 app.py                      # force pure offline ML mode
```

Endpoint overridable via `NVIDIA_BASE_URL`. `.env` values are never committed to docs and are excluded from nothing — they stay on your machine.

### The ML brain (no API key — it just works)

The agent is routed by a **local intent classifier** (`src/nlu.py` → `models/intent_model.joblib`): TF-IDF word (1–2 grams) + char-wb (3–5 grams) features feeding a balanced LogisticRegression, trained on a 2 196-example corpus covering all 33 intents (`scripts/train_intent_model.py`, ~94% 5-fold CV accuracy).

- **Works offline, deterministically** — the model decides *what you want*; the same deterministic tools that power the dashboard render the replies.
- **Low-confidence inputs fall through to a minimal fallback** (never a confident guess) — you'll see the fallback list, and you can phrase it differently.
- **Retrain / extend** the model after editing the corpus: `python3 scripts/train_intent_model.py` — it prints a classification report and rewrites the model artifact.
- First-time setup: `pip3 install -r requirements.txt` (scikit-learn + joblib), then `python3 app.py` as usual. The model is committed — training is only needed to change it.

`PORT=8080 python3 app.py` to change the port.

---

## 🧠 Persistent memory — it saves your inputs

Everything lands in **`data/memory.db`** (SQLite — survives restarts):

| Table | What it keeps |
|---|---|
| `sessions` | One row per conversation; titled from your first input; `New chat` (＋) starts fresh without losing the old one |
| `messages` | **Every input and every reply**, timestamped and keyed to the session |
| `facts` | Durable profile the agent learns: `name`, `role`, `company`, plus `remember …` notes |
| `safety_state` | Tonight’s safety gates — your toggles survive a restart |
| `meta` | Per-session pending slots (e.g. the half-asked slip simulation) and follow-up context |

The agent panel has three tabs: **Chat · History · Memory**.

- **History** — every past session, with input counts. Tap to reopen; delete one or clear all (two-step confirm).
- **Memory** — what I’ve learned about you, one forget-× each, or *Forget everything* (confirm-gated).
- In chat: **“Clear history”** (yes-confirm), **“Forget everything”**, **“Forget my name”** all work and are confirm-gated.

You teach it, it keeps it:

```
You:  my name is Riya Krishnamurthy
Boss: Locked in — I'll call you Riya Krishnamurthy from here on.
You:  I am the line producer
Boss: Good — Line Producer on the unit...
You:  Remember that the hotel GM wants the rooftop booking confirmed before the 10th
Boss: Remembered. I'll carry it into every briefing from now on.
You:  what do you know about me?
Boss: • You are: Riya Krishnamurthy  • Your role: Line Producer  • Note: the hotel GM...
```

---

## What the agent can do

| Tool | Answers |
|---|---|
| `get_production_status` | Day x/24, pages/scenes shot, burn %, risk count, safety score |
| `compose_briefing` | Daily briefing: call times, scenes, weather, open gates, top risks, decisions due |
| `get_schedule` / `get_day_plan` | Any day; range `upcoming\|done\|today\|all` |
| `generate_call_sheet` | Printable call sheet (call times, scenes, cast, safety gates, hospital) |
| `generate_call_sheet_pdf` | **Downloadable, print-ready A4 PDF** call sheet (`GET /api/callsheet/<n>/pdf`) — one-click download or “call sheet PDF” in chat |
| `get_budget_status` | Allocated vs spent, projected final, overrun, hot departments, contingency |
| `detect_conflicts` | Permit × shoot date, stunt blackouts, weather × exteriors, overtime, budget hot spots, safety gates, cast load, hotel buyout cliff |
| `get_location_permits` | Six locations with validity windows, costs, constraints |
| `list_risks` | Risk register, severity-filterable, sorted by L×I |
| `get_safety_status` | Tonight’s checklist — 2 critical gates open (police NOC, rain-rig decision) |
| `get_weather` | IMD shoot-window outlook |
| `simulate_slip` | Sunday-aware new wrap date, payroll vs all-in burn, contingency exhaustion |
| `get_cast_availability` | Cast ledger: rates, days booked |
| `get_overtime_report` | Avg hours, heavy days, meal penalties, projected excess |
| `remember_fact` / `list_facts` | Durable memory (name / role / company / notes) — same fact store in chat and panel |
| `add_budget_entry` | Log an actual / adjustment per department (₹, signed) — dashboards, KPIs, conflicts, briefings and slip sims re-read the ledger |
| `list_budget_entries` / `clear_budget_entries` | Review what you logged; wipe it to revert to unit baseline |
| `add_callsheet_note` / `list_callsheet_notes` | Pin a unit note to a day's call sheet — it prints with the sheet and in the app |

The ML brain and the tools share one ground truth — the model routes, the tools answer from unit data.

## Your edits, persisted (v2.2)

**Budget — log what you actually spend.** In chat: “log ₹2.4 lakh transport diesel” (or “log ₹3 lakh catering advance correction” for an adjustment). Or use **＋ Log spend** in the Budget & Burn panel: department, amount in lakhs (negative = credit), type, note. Entries are stored in `data/memory.db` (`budget_entries`), so:

- the burn %, daily burn, projected overrun, hot-department ranking, KPI row, conflict radar and briefings all recompute from your ledger,
- each department bar shows a “you +2.4L” tag, and the budget foot shows your lifetime totals,
- every entry can be deleted inline; **Clear mine** (or “clear my budget log” in chat, confirmed) wipes your entries back to unit baseline.

**Call sheet — a real PDF.** Every day’s sheet is one click from a print-ready A4 **PDF**: the **Download PDF** button in the sheet viewer, or say **“call sheet PDF”** in chat (the agent hands you the download link). The PDF carries the same live data — call times, location, weather, scenes, cast, safety gates, your unit notes — plus a production-office/hospital emergency strip, and includes your saved notes automatically. Served by `GET /api/callsheet/<n>/pdf`.

**Call sheet — unit notes that print.** In chat: “note on tomorrow's call sheet: generator swap at 10:00” (or on a specific day). Or open a day’s sheet and use the note bar under the sheet. Notes are pinned (`callsheet_notes` table), print in the `UNIT NOTES` section of the sheet, and show as chips in the modal with one-click remove.

**Risk heatmap — removed.** The ranked risk register is now full-width; severity, likelihood × impact and mitigations are unchanged.

## Architecture

```
┌────────────────────────────────────────────────────────┐
│ public/  index.html · styles.css · app.js  (no build)  │
│   dashboard ⇄ fetch /api/* ⇄ Chat | History | Memory   │
├────────────────────────────────────────────────────────┤
│ app.py  (Flask)                                        │
│   static · /api/dashboard · /api/day/<n> · callsheet   │
│   /api/agent · /api/history · /api/memory              │
│   /api/budget/entries · /api/budget/entry/<id>         │
│   /api/callsheet-note/<day>                            │
│   /api/safety/* · /api/agent/tools · /api/health       │
├────────────────────────────────────────────────────────┤
│ src/compute.py  pure engine (budget · KPIs · conflicts)│
│ src/agent.py    tools + memory                         │
│ src/llm.py      NVIDIA NIM brain (free, key in .env)    │
│ src/callsheet_pdf.py  A4 PDF call sheet (fpdf2)         │
│ assets/fonts/   DejaVu Sans/Mono (PDF typography)     │
│ .env             your NVIDIA key (auto-loaded)        │
│ src/nlu.py      local ML intent model (sklearn)        │
│ models/intent_model.joblib  (committed, 2 MB)          │
│ src/store.py    SQLite: sessions · messages · facts    │
│                 · budget_entries · callsheet_notes     │
├────────────────────────────────────────────────────────┤
│ data/production.json  the shoot (internally consistent)│
│ data/memory.db        your inputs & learned facts      │
└────────────────────────────────────────────────────────┘
```

## API surface

`GET /api/dashboard` · `GET /api/day/<n>` · `GET /api/callsheet/<n>` · `GET /api/callsheet/<n>/pdf` · `POST /api/agent {message, sessionId}` · `GET /api/history` · `GET|DELETE /api/history/<sid>` · `DELETE /api/history` · `GET|DELETE /api/memory` · `DELETE /api/memory/<key>` · `POST /api/safety/toggle|reset` · `GET /api/agent/tools` · `GET /api/health` · `GET /api/budget/entries` · `POST /api/budget/entry` · `DELETE /api/budget/entry/<id>` · `DELETE /api/budget/entries` · `GET|POST /api/callsheet-note[/<day>]` · `DELETE /api/callsheet-note/<id>`

### Chat cheatsheet (budget & notes)

| You say | Boss does |
|---|---|
| “log ₹2.4 lakh transport diesel” | Logs actual to Transport & Logistics · ledger re-prices everything |
| “log ₹3 lakh misc spend” → “locations” | Ambiguous → asks which department, then logs |
| “what did I log?” | Your entries + lifetime totals |
| “clear my budget log” → “yes” | Wipes your entries, reverts to baseline |
| “note on tomorrow’s call sheet: …” | Pins the note · prints in UNIT NOTES |
| “show my notes” | All saved unit notes |

## Roadmap

- Movie Magic / Zoho / Shotgun import-export instead of the seed JSON
- Slack / WhatsApp nudges (18:00 gate check, NOC chase, weather go/no-go)
- MAM/dailies webhooks to auto-flip scenes to `shot`
- Budget actuals sync from accounts (Tally/SAP) — until then, the ＋ Log spend panel is the ledger
- Voice readout of call sheets on set

---

*All people, companies and events in this build are fictional. The numbers are internally consistent and deliberately uncomfortable — as real productions are.*
