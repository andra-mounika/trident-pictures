# AI Production Manager (`MONSOON PROTOCOL`) — Project Explanation

## Overview
**AI Production Manager** is a Flask-based web application for managing a film production (*MONSOON PROTOCOL*, an espionage thriller shooting in Bengaluru). It combines a live production dashboard (schedule, budget, risks, safety gates, weather, cast/crew, locations) with an AI agent that can answer questions, run deterministic production calculations, update budget/call-sheet records, and generate downloadable PDF call sheets.

The agent supports two operating modes:
1. **NVIDIA NIM Mode (`src/llm.py`)**: Uses an OpenAI-compatible chat-completions endpoint (`https://integrate.api.nvidia.com/v1/chat/completions`) with tool/function calling when `NVIDIA_API_KEY` is configured.
2. **Local ML Fallback Mode (`src/nlu.py`)**: Uses a local scikit-learn intent classification model (`models/intent_model.joblib`) so the app still works offline or if the hosted LLM is unavailable/rate-limited.

---

## Project Structure

```
ai-production-manager/
├── app.py                        # Flask server, API routes, and dashboard/agent wiring
├── .env                          # Environment configuration (NVIDIA_API_KEY, NVIDIA_MODEL, etc.)
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── data/
│   ├── production.json           # Core production dataset (days, scenes, budget, risks, cast, crew, etc.)
│   └── memory.db                 # SQLite database for sessions, messages, learned facts, safety gates, and entries
├── models/
│   └── intent_model.joblib       # Pre-trained scikit-learn intent classifier for offline NLU
├── scripts/
│   └── train_intent_model.py     # Script to train/rebuild models/intent_model.joblib
├── public/
│   ├── index.html                # Frontend dashboard & chat UI
│   ├── styles.css                # Styling for the dashboard and chat interface
│   ├── app.js                    # Frontend logic (API calls, rendering, chat interactions)
│   └── assets/keyart.jpg         # Key art image asset
└── src/
    ├── agent.py                  # Agent orchestrator, tool definitions, and routing between NIM and local ML
    ├── llm.py                    # NVIDIA NIM client (loads .env, handles tool-calling loop & retries)
    ├── nlu.py                    # Local ML intent classifier wrapper
    ├── compute.py                # Deterministic production calculations (KPIs, budget, conflicts, day lookups)
    ├── store.py                  # SQLite persistence layer (data/memory.db)
    └── callsheet_pdf.py          # PDF call sheet generator
```

---

## How It Works

### 1. Startup & Configuration (`app.py`, `src/llm.py`)
- When `python3 app.py` runs, `src/llm.py` automatically loads `.env` from the project root (without overriding existing environment variables).
- `app.py` initializes SQLite (`store.init()`), loads `data/production.json` via `compute.load_data()`, applies any persisted safety-gate overrides from `data/memory.db`, and builds the agent via `build_agent(DATA)`.
- The Flask server binds to `0.0.0.0` on port `4173` (configurable via `PORT`).

### 2. Dual-Brain Agent Architecture (`src/agent.py`)
- **Primary (NVIDIA NIM)**: `nim_answer()` in `src/llm.py` sends the user prompt, system instructions, and tool schemas to `NVIDIA_URL/chat/completions` using `NVIDIA_MODEL` (currently `nvidia/nemotron-3.5-lightning-30b-a3b`). It executes up to `MAX_TOOL_ROUNDS` (5) of tool calls and grounds all numbers in deterministic tool outputs.
- **Fallback (Local ML)**: If `NVIDIA_API_KEY` is missing or the NIM request fails (e.g., timeout, 4xx/5xx error), `agent.py` silently falls back to `src/nlu.py` (`models/intent_model.joblib`) and deterministic handlers.

### 3. Deterministic Tools & Calculations (`src/compute.py`, `src/callsheet_pdf.py`)
- **Budget & KPIs**: Computes department totals, spend, variance, and overall production KPIs by combining `data/production.json` with user-added budget entries from `data/memory.db`.
- **Conflict Detection**: `detect_conflicts()` checks schedule, safety gates, weather, and budget risks.
- **PDF Call Sheets**: `src/callsheet_pdf.py` generates printable PDF call sheets on demand and returns a download link.

### 4. Persistence (`src/store.py` & `data/memory.db`)
All interactive state is persisted in SQLite (`data/memory.db`):
- Chat sessions and message history
- Learned user/profile facts (`name`, `role`, `company`)
- Safety-gate completion overrides
- User-reported budget entries and call-sheet notes
