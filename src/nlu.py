"""
nlu.py — the local ML brain of the AI Production Manager.

A scikit-learn intent classifier trained on the unit's own utterance corpus
(scripts/train_intent_model.py, 2 000+ examples, 32 intents · word + char
TF-IDF features · balanced LogisticRegression).

No API key, no network, no GPU — fully offline, deterministic, ~2 MB on disk.
Argument extraction (days, amounts, departments, names, severity) is done by
the deterministic parsers in agent.py; the model only decides WHAT the user
wants. Low-confidence predictions fall through to a minimal fallback.
"""
from __future__ import annotations

import threading
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "intent_model.joblib"
CONFIDENCE_FLOOR = 0.33   # below this, route to the minimal fallback (never guess)

_lock = threading.Lock()
_bundle = None
_failed = False


def _load():
    global _bundle, _failed
    if _bundle is not None or _failed:
        return _bundle
    with _lock:
        if _bundle is None and not _failed:
            try:
                import joblib
                _bundle = joblib.load(MODEL_PATH)
            except Exception:
                _failed = True
                return None
    return _bundle


def available() -> bool:
    return _load() is not None


def info() -> dict:
    bundle = _load()
    if not bundle:
        return {"available": False, "model": None, "intents": 0}
    return {"available": True, "model": bundle.get("version", "intent-logreg"),
            "intents": len(bundle.get("intents", [])), "path": str(MODEL_PATH)}


def predict(text: str) -> tuple[str | None, float]:
    bundle = _load()
    if not bundle:
        return None, 0.0
    try:
        proba = bundle["pipeline"].predict_proba([text])[0]
    except Exception:
        return None, 0.0
    idx = int(proba.argmax())
    label = str(bundle["pipeline"].classes_[idx])
    return label, float(proba[idx])
