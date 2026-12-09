#!/usr/bin/env python3
"""
Train the local intent classifier (MONSOON PROTOCOL — AI Production Manager).

Deterministic, offline, tiny. Rebuild any time:
    python3 scripts/train_intent_model.py
Writes models/intent_model.joblib (TF-IDF word+char features · LogisticRegression).
The agent (src/nlu.py) loads it at runtime — no API key, no network.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.metrics import classification_report

random.seed(42)
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "intent_model.joblib"

AMOUNTS = ["₹2.4 lakh", "₹2 lakh", "₹3.5 lakh", "₹5 lakh", "₹45,000", "₹10 lakh", "₹1.2 crore",
           "2.4 lakh", "1.5 lakh", "80k", "₹80,000", "three lakh", "₹90k", "2 lakh"]
DEPTS = ["transport", "catering", "locations", "crew", "camera", "art", "costume", "sound", "vfx",
         "contingency", "insurance", "cast", "props", "grip", "lighting", "logistics", "hotel", "diesel", "fuel", "generator"]
ITEMS = ["diesel for the night shift", "generator fuel", "catering advance", "hotel payment", "permit fee",
         "overtime payout", "camera rental", "costume fittings", "sound consumables", "props for scene 12",
         "crew travel", "location advance", "continuity", "vanu", "tea and snacks", "rainguard material"]
DAYS = ["today", "tomorrow", "day 13", "day 14", "day 15", "day 16", "day 17", "day 18", "day 5", "day 20", "day 21", "day 24"]
NAMES = ["Vikram", "Meera", "Rohit", "Nandita", "Devang", "Priya", "Aditya", "Kavya"]
ROLES = ["line producer", "producer", "director", "dop", "first ad", "stunt coordinator", "art director",
         "safety officer", "production coordinator", "location manager", "production accountant", "gaffer"]
BANNERS = ["Dharma Films", "Excel Entertainment", "Mukta Arts", "Ronnie Screwswala", "a Fox Star Studios banner",
           "the MONSOON unit", "Neeraj's banner", "South Coast Films"]
NOTES = ["the hotel GM wants rooftop confirmed before the 10th", "rain rig decision must land by 6 PM",
         "the NOC is with the DCP office", "catering count is 140 on MG Road nights",
         "Devang's rate is ₹4 lakh per day after Dec 8", "the tunnel set needs the stunt de-risk first",
         "police intimation is mandatory before the night stop", "generator swap happens at 10:00"]

def gen(intent: str, patterns: list[str]) -> list[tuple[str, str]]:
    return [(p, intent) for p in patterns]

corpus: list[tuple[str, str]] = []

# ── status ──
corpus += gen("status", [
    "how is the production doing", "production status", "give me a status update", "status please",
    "what's the overall status", "overview", "how are we placed", "progress report", "kpi check",
    "how's the shoot going", "show me the status", "current status of the production",
    "how many scenes are done", "what's our burn at", "how are we doing overall",
    "unit status", "status of the shoot", "where do we stand overall", "dashboard summary",
    "give me the overview", "quick status", "prod status", "how's filming going", "status",
    "overall progress", "how is the shoot tracking", "project status for the shoot",
])
# ── briefing ──
corpus += gen("briefing", [
    "morning briefing", "briefing for today", "give me the briefing", "daily briefing", "set briefing please",
    "what's today's briefing", "compose the briefing", "briefing", "morning rundown", "morning report",
    "daily report", "set report", "where do we stand today", "how are we doing today",
    "full briefing for today", "briefing for tomorrow", "give me the set report", "today's briefing",
    "brief me for today", "brief me on tomorrow", "the briefing", "can I get the briefing",
    "send the briefing", "morning meeting brief", "daily brief for the unit", "briefing for day 13",
])
# ── call sheet ──
corpus += gen("call_sheet", [
    "call sheet for tomorrow", "show me the call sheet", "print the call sheet", "call sheet",
    "generate the call sheet", "call sheet please", "tomorrow's call sheet", "call sheet for today",
    "can I see the call sheet", "open the call sheet", "callsheet", "callsheet for day 15",
    "call sheet day 14", "day 14 call sheet", "give me tomorrow's call sheet", "print call sheet",
    "show the call sheet for tomorrow", "the call sheet", "call sheet for day 16", "day 16 callsheet",
    "regenerate the call sheet", "call sheet day after tomorrow", "today's call sheet",
])
# ── call sheet PDF ──
corpus += gen("call_sheet_pdf", [
    "call sheet pdf", "call sheet as pdf", "download the call sheet", "download call sheet",
    "export the call sheet as pdf", "pdf call sheet", "give me the call sheet pdf",
    "print-ready call sheet", "printable call sheet pdf", "generate the call sheet pdf",
    "call sheet pdf for tomorrow", "call sheet pdf for today", "call sheet pdf for day 15",
    "download the call sheet pdf", "i need the call sheet as a pdf", "send me the call sheet pdf",
    "save the call sheet as pdf", "call sheet download", "get the pdf of the call sheet",
    "pdf version of the call sheet", "call sheet in pdf format", "export call sheet",
    "call sheet pdf day 14", "day 14 call sheet pdf", "tomorrow call sheet pdf",
    "i want a pdf of the call sheet", "produce the call sheet pdf", "make the call sheet a pdf",
    "can i download the call sheet", "call sheet print pdf", "need the pdf call sheet",
    "grab the call sheet pdf", "pull the call sheet pdf", "the pdf of tomorrow's call sheet",
    "call sheet as a downloadable pdf", "give me a printable call sheet", "print the call sheet pdf",
    "call sheet pdf download", "generate pdf call sheet", "call sheet file",
    "send the pdf call sheet", "forward the call sheet pdf", "email the call sheet as pdf",
    "call sheet for printing", "call sheet to print", "i need a hard copy of the call sheet",
])
# ── schedule ──
corpus += gen("schedule", [
    "what's shooting this week", "upcoming schedule", "show me the schedule", "schedule",
    "what scenes are left", "when do we wrap", "wrap date", "remaining days", "upcoming shoots",
    "what's the schedule look like", "how many days left", "days remaining", "what's next on the schedule",
    "schedule for the rest of the shoot", "which days are left", "what's filming next", "shoot schedule",
    "when does the shoot end", "what's upcoming", "whats shooting today", "scenes done so far",
    "what have we shot already", "behind or ahead of schedule", "shooting calendar", "what's the plan for the rest",
    "done scenes", "remaining scenes", "what scenes are done", "how many days left in the shoot",
])
# ── day plan ──
corpus += gen("day_plan", [
    "what should i know about day 14", "what should i know about day 15", "what should i know about day 16", "what should i know about day 17",
    "what should i know about day 18", "what should i know about day 19", "what should i know about day 20", "what should i know about day 21",
    "prep me for day 14", "prep me for day 15", "prep me for day 16", "prep me for day 17", "prep me for day 20", "prep me for day 22",
    "tell me about day 14", "tell me about day 15", "tell me about day 16", "tell me about day 17", "tell me about day 18", "tell me about day 21",
    "brief me for day 14", "brief me for day 16", "brief me for day 18", "brief me for day 20",
    "give me the lowdown on day 16", "give me the lowdown on day 17", "lowdown on day 15", "rundown for day 17",
    "what do i need for day 16", "what's needed for day 16", "what do i need to know for day 17", "what's needed day 15",
    "walk me through day 16", "walk me through day 17", "day 16 walkthrough", "day 15 briefing please",
    "day 16 need to know", "heads up on day 16", "anything to know about day 18", "anything i should know about day 17",
    "what do i need to know about day 19", "what's the story on day 16", "fill me in on day 16", "fill me in on day 17",
])
corpus += gen("day_plan", [
    "what's on day 16", "plan for day 15", "day 18 plan", "what's shooting on day 14", "day 12 details",
    "day 17 scenes", "what's happening day 20", "show me day 16", "day 15 scenes", "what's slated for day 17",
    "day 16 plan", "details of day 13", "what's the plan for day 21", "day 19 schedule", "scenes on day 22",
    "day 14 — what are we shooting", "day 16 details", "what is day 17 shooting", "day 18 plan please",
    "day 13 recap", "break down day 16", "day 20 breakdown", "shoot plan for day 15", "day 11 brief",
])
# ── budget status ──
corpus += gen("budget_status", [
    "how is the budget", "budget status", "are we over budget", "budget check", "burn rate",
    "how much have we spent", "overrun status", "contingency status", "budget vs spend",
    "are we burning too fast", "show me the budget", "what's our budget situation", "budget health",
    "how's the money looking", "are we in the red", "budget overrun report", "spend report",
    "how's our burn", "is the production over budget", "where are we overspent", "hot departments",
    "which department is over budget", "money status", "cash position", "budget picture", "accounts summary",
])
# ── conflicts ──
corpus += gen("conflicts", [
    "any conflicts", "show conflicts", "conflicts please", "what watch-outs do we have", "red flags",
    "any clashes", "potential conflicts", "show me the watch-outs", "what could blow up today",
    "detect conflicts", "any issues with permits or schedule", "problems on the horizon",
    "what conflicts exist", "conflict report", "watch-outs for the shoot", "what are we missing",
    "issues on set", "any double bookings", "permit and schedule clashes", "what might go wrong this week",
    "flag any issues", "list the conflicts", "the conflicts", "conflict scan", "problem areas",
])
# ── permits ──
corpus += gen("permits", [
    "permit status", "show me the permits", "location permits", "permit check", "what about the lalbagh permit",
    "permit validity", "permit windows", "which locations are cleared", "permits for the shoot", "location status",
    "are the permits in order", "permit details", "list the permits", "permit report", "location clearances",
    "is the MG Road stop permitted", "lalbagh permit", "cubbon park permit", "koramangala permit",
    "permits for next week", "which permits expire when", "permit expiry", "the permits",
])
# ── risks ──
corpus += gen("risks", [
    "top risks", "show the risk register", "risks please", "what are the biggest risks", "critical risks",
    "high risks", "risk report", "risk register", "any risks I should know", "show risks",
    "what could go wrong", "risk list", "biggest risks right now", "list the risks",
    "give me the risks", "severity critical risks", "risk breakdown", "risks for the shoot", "top 3 risks",
    "what are the top risks", "open risks", "risk summary", "the risk list", "risks again",
])
# ── safety ──
corpus += gen("safety", [
    "safety status", "safety checklist", "are the safety gates clear", "safety gates", "tonight's safety checklist",
    "is the ambulance on site", "fire safety status", "egress clear", "safety officer report",
    "get me the safety status", "are we safe to shoot", "safety check", "safety gates status",
    "checklist for tonight", "safety sign-off", "any safety holds", "police NOC status", "safety for the MG Road fight",
    "rain rig decision and safety", "marshals in position", "safety brief", "the safety checklist",
])
# ── weather ──
corpus += gen("weather", [
    "weather this week", "rain outlook", "will it rain tomorrow", "imd forecast", "weather for the shoot",
    "forecast for today", "weather report", "monsoon outlook", "showers expected", "weather tomorrow",
    "do we need the rain rig", "rain forecast for the night shoot", "what's the weather",
    "weather today", "rain chances tomorrow", "imd report for bengaluru", "is it going to rain on set",
    "weather window for the exteriors", "the forecast", "rain risk this week", "weather check", "weather",
])
# ── slip ──
corpus += gen("slip", [
    "what if we slip 2 days", "slip 3 days", "what if the shoot moves back 2 days", "postpone 2 days",
    "delay the shoot by 3 days", "what would it cost to slip a week", "overrun by 2 days", "what if we run late",
    "slip by a day", "push the wrap 3 days", "what-if slip one day", "extra day cost", "cost of an extra day",
    "if we delay 4 days", "slip the schedule by two days", "what happens if we slip a day",
    "model a 2 day slip", "slipping 5 days", "another day of shooting", "add a day to the shoot",
])
# ── cast ──
corpus += gen("cast", [
    "cast availability", "vikram availability", "meera's bookings", "who is on set tomorrow",
    "cast schedule", "vikram's days", "nandita booking", "cast ledger", "rohit availability",
    "devang's days booked", "cast rates", "vikram rate", "when can we shoot vikram",
    "cast load", "is meera available on day 14", "nandita rate", "cast availability for the nights",
    "who do we have for the hero fight", "vikram's booking", "cast for tomorrow", "rohit's rate",
])
# ── overtime ──
corpus += gen("overtime", [
    "overtime report", "union hours", "meal penalties", "how much overtime are we logging", "ot report",
    "hours worked", "average hours per day", "heavy days", "late night penalties", "overtime pressure",
    "are we blowing union hours", "overtime status", "meal penalty report", "ot exposure",
    "how many meal penalties", "projected overtime excess", "overtime for the week", "late wraps this week",
    "union compliance", "overtime risk", "the overtime report", "ot check",
])
# ── budget log (templated) ──
for a in AMOUNTS:
    for d in DEPTS[:10]:
        corpus.append((f"log {a} {d}", "budget_log"))
        corpus.append((f"log {a} for {d}", "budget_log"))
        corpus.append((f"add {a} {d} expense", "budget_log"))
        corpus.append((f"record {a} {d} payment", "budget_log"))
for a in AMOUNTS:
    for item in ITEMS:
        corpus.append((f"log {a} {item}", "budget_log"))
        corpus.append((f"book {a} for {item}", "budget_log"))
        corpus.append((f"add {a} for {item}", "budget_log"))
corpus += gen("budget_log", [
    "log a spend of two lakh for transport diesel", "we spent ₹2 lakh on catering today",
    "paid ₹1.5 lakh for locations advance", "just paid the generator bill of ₹80k",
    "book the hotel payment, ₹4 lakh", "log this expense", "record this payment",
    "we spent 3 lakh on camera rental", "₹5 lakh went out for art department",
    "add this to the budget ledger", "log the diesel expense", "put ₹1 lakh down as actual spend",
    "we paid out 2 lakh today", "log an actual of 1 lakh for sound", "log a credit of ₹50k for transport",
    "correct the catering budget by 2 lakh", "adjustment of 3 lakh to art department",
    "log ₹10 lakh as actual spend for crew", "log the permit fee", "record an expense for the night shoot",
])
# ── budget list ──
corpus += gen("budget_list", [
    "what did I log", "show my budget entries", "list my entries", "recent spend entries", "my budget log",
    "show me my entries", "what have you logged so far", "show my logged expenses", "list my logged entries",
    "what did you log for me", "my entries", "show my log", "recent entries in the budget", "my logged spends",
    "list the budget entries I added", "what entries do I have", "show the budget ledger", "my entry list",
])
# ── budget clear ──
corpus += gen("budget_clear", [
    "clear my budget log", "clear my budget entries", "reset the budget", "wipe my budget entries",
    "remove all my budget edits", "clear budget entries", "wipe the budget log", "delete my budget log",
    "reset my logged expenses", "start the budget over", "clear my entries", "undo my budget entries",
    "wipe all budget entries", "reset budget ledger", "remove my logged spends", "flush my budget log",
])
# ── notes add ──
for d in DAYS:
    corpus.append((f"note on {d}'s call sheet: generator swap at 10:00", "note_add"))
    corpus.append((f"add a note to {d}'s call sheet: rain rig rehearsal at 16:30", "note_add"))
    corpus.append((f"put on {d}'s call sheet: catering count 140", "note_add"))
for item in NOTES[:6]:
    corpus.append((f"note on tomorrow's call sheet: {item}", "note_add"))
    corpus.append((f"call sheet note: {item}", "note_add"))
corpus += gen("note_add", [
    "add a note to the call sheet", "note this on tomorrow's call sheet", "write on the call sheet",
    "save a call sheet note", "callsheet note — generator swap at 10", "put a note on the sheet",
    "pin a note to the call sheet", "add note to tomorrow call sheet", "call sheet note: rain rehearsal at 4:30",
    "note for the call sheet", "leave a note on the sheet for tomorrow", "write a unit note",
    "add note to sheet", "note on the callsheet for tomorrow", "put this on the call sheet",
])
# ── notes list ──
corpus += gen("note_list", [
    "show my notes", "list my call sheet notes", "notes on the call sheet", "what notes did I add",
    "my saved notes", "show the unit notes", "list the notes", "any notes on the sheet",
    "show the notes on tomorrow's sheet", "call sheet notes please", "what did I pin to the sheet",
    "my callsheet notes", "unit notes please", "show notes for day 14", "notes for tomorrow",
])
# ── set name ──
corpus += gen("set_name", [
    "my name is Riya Krishnamurthy", "call me Riya", "i'm Riya", "i am Aditya Menon",
    "my name is Nikhil", "you can call me Meera", "name's Rohit", "i'm called Vikram Singh",
    "my name is Priya Nair", "call me the line producer Riya", "my name is Devang", "i am Kabir",
    "my name is Zoya", "i'm Kavya Reddy", "my name is Arjun Mehta", "call me Siddhant",
])
# ── set role ──
for r in ROLES:
    corpus.append((f"i am the {r}", "set_role"))
    corpus.append((f"i'm the {r}", "set_role"))
corpus += gen("set_role", [
    "i work as the line producer", "i'm the first AD on this unit", "i'm the stunt coordinator",
    "i am the dop", "i'm head of department — safety", "i am in charge of locations",
    "i'm the production accountant", "my role is line producer", "i am the location manager",
])
# ── set company ──
for b in BANNERS:
    corpus.append((f"i work for {b}", "set_company"))
    corpus.append((f"my unit is {b}", "set_company"))
corpus += gen("set_company", [
    "i produce for Spotlight Films", "my banner is Nandi Films", "i freelance for Phantom Pictures",
    "i'm from Ripple Storyworks", "i work at Vermilion Media", "our unit is Cloud9 Films",
    "i'm with Table Six Media", "my company is Lattice Productions", "i work for Blue Lantern Films",
])
# ── remember note ──
for n in NOTES:
    corpus.append((f"remember that {n}", "remember_note"))
    corpus.append((f"remember {n}", "remember_note"))
    corpus.append((f"keep in mind {n}", "remember_note"))
    corpus.append((f"for the record, {n}", "remember_note"))
corpus += gen("remember_note", [
    "remember that the hotel GM wants the rooftop confirmed", "remember the rain rig decision is by 6 pm",
    "note that catering is 140 on MG Road nights", "don't forget the NOC follow-up",
    "remember the DCP office has the NOC", "keep in mind Devang's rate is 4 lakh after dec 8",
    "for the record, the generator swap is at ten", "remember this for me", "note this down",
])
# ── facts list ──
corpus += gen("facts_list", [
    "what do you know about me", "what have you learned about me", "show my profile", "my profile",
    "what do you remember about me", "show my memory", "what have you got on me", "recall my details",
    "what do you have saved about me", "who am I to you", "show what you remember", "my saved profile",
])
# ── facts forget ──
corpus += gen("facts_forget", [
    "forget my name", "forget my role", "forget who i am", "forget my company", "forget my unit",
    "forget the note about the hotel", "forget that note", "remove my name", "delete my profile entry for name",
    "clear my name", "forget my banner", "drop my role", "forget what I told you about the hotel",
])
# ── memory clear all ──
corpus += gen("memory_clear_all", [
    "forget everything", "wipe my memory", "delete everything you know about me", "clear my memory",
    "wipe my profile", "delete my facts", "forget it all", "erase my profile", "reset my memory",
    "clear everything you know about me", "wipe everything", "delete all my facts",
])
# ── history clear ──
corpus += gen("history_clear", [
    "clear history", "clear the chat", "wipe the conversation", "delete this chat", "clear this conversation",
    "wipe history", "reset the chat", "start the conversation over", "clear the board", "wipe this chat",
    "delete my history", "fresh chat", "new conversation", "clear our conversation",
])
# ── greeting ──
corpus += gen("greeting", [
    "hi", "hello", "hey", "namaste", "good morning", "good evening", "yo", "hi there",
    "hey boss", "good afternoon", "morning", "sup", "hello team", "hey there", "good night",
])
# ── help ──
corpus += gen("help", [
    "what can you do", "help", "who are you", "what do you do", "commands", "capabilities",
    "how do you work", "what are you", "show me what you can do", "help me", "what else can you do",
    "list your skills", "how can you help me", "what are your capabilities", "i need help",
])
# ── thanks ──
corpus += gen("thanks", [
    "thanks", "thank you", "thx", "thanks boss", "thank you so much", "cheers", "appreciated", "nice",
    "thanks for the update", "great, thanks", "thank you, that helps", "awesome thanks",
])
# ── follow up ──
corpus += gen("follow_up", [
    "what about tomorrow", "what about day 16", "how about tomorrow", "and day 14?", "and tomorrow?",
    "what about the next day", "how about day 15", "and day 13?", "what about day 12", "how about the 15th",
    "and tomorrow's plan", "what about yesterday", "how about day 21", "and the next shoot?",
])
# ── more detail ──
corpus += gen("more_detail", [
    "tell me more", "more details", "more detail", "tell me more about that", "go on", "expand on that",
    "what else", "give me more detail", "explain that", "more about that", "details please", "tell me more on that",
])

# ── reinforcement: hard negatives & confusable pairs ──
corpus += gen("budget_list", [
    "entries i logged", "show entries logged by me", "list everything in my log", "what all have i logged",
    "show me the entries i added", "the entries i logged today", "which entries did i log",
    "my expense log", "entries logged so far", "display my budget log", "show the entries in my log",
    "what entries have i made", "logged entries", "my spend log", "print my log",
])
corpus += gen("conflicts", [
    "permit vs schedule conflicts", "schedule clashes with permits", "any permit conflicts",
    "permit conflicts", "schedule conflicts", "clashes with permit windows", "double booked days",
    "permit and schedule mismatch", "watchout for permits clashing", "any clash between locations and dates",
    "look for watch-outs", "flag conflicts", "permit clash on MG Road", "lalbagh permit conflicts with shoot days",
    "are there schedule mismatches", "conflicts and clashes", "check for clashes", "schedule vs location issues",
])
corpus += gen("set_name", [
    "i'm Aarav", "it's Riya Krishnamurthy", "it is nikhil chowdhary", "my good name is meera pawar",
    "i'm siddharth", "my name is tanya seth", "call me taneja", "my name is ishita", "i am zoya khan",
    "i'm devang rao", "it's kabir", "my name is rehan", "i'm anthikad", "call me aj",
])
corpus += gen("follow_up", [
    "and day 15?", "and day 17", "what about day 18", "how about day 19", "and what about tomorrow",
    "how about the next one", "and day after tomorrow", "what about the same for day 20", "and day 22",
    "what about for day 13", "and how about day 14", "what about over there",
])
corpus += gen("memory_clear_all", [
    "forget all of it", "wipe everything you have on me", "clear my whole profile", "delete what you know",
    "erase everything you know", "forget all of my details", "wipe all my information", "forget everything you know about me",
    "delete all my memories", "clear everything i told you", "wipe it all", "forget all the notes and facts",
])
corpus += gen("safety", [
    "are we clear on safety", "safety readiness", "is the stretcher in place", "egress route clear",
    "fire exits confirmed", "safety signage up", "walkie check for marshals", "ambulance status",
    "safety officer sign-off", "first aid on set", "rigging safety check", "safety on the rooftop",
])
corpus += gen("budget_clear", [
    "delete all my entries", "remove everything i logged", "reset my budget entries", "wipe my entry log",
    "clear the budget edits", "undo my logged entries", "erase my entries", "clear out my log",
    "delete everything in my budget log", "reset my entries to zero",
])
corpus += gen("budget_status", [
    "what does the money look like", "money look good", "financial picture", "money situation",
    "how's the cash flow", "state of the money", "financial status", "money check",
    "what's the financial position", "how are the finances", "money health", "where are we on money",
    "how are the accounts", "where do we stand on costs", "cost position", "financials",
])
corpus += gen("budget_status", [
    "burn report", "spend vs allocation", "where is the money going", "how much budget is left",
    "are the departments overspent", "contingency burn", "how much is the contingency holding",
    "projected final spend", "final cost projection", "are we bleeding money",
])
corpus += gen("permits", [
    "lalbagh permit expiry", "mg road closure permission", "permissions for the shoot", "permit for the tunnel set",
    "rv studios clearance", "cubbon park morning slot permit", "any expired permits", "permit documentation",
    "which permits are pending", "police permission for the night stop",
])
corpus += gen("facts_list", [
    "list everything you know about me", "show my saved facts", "what's in your memory about me",
    "display my profile", "show the facts you have saved", "what's my profile say", "recite my details",
])
corpus += gen("greeting", [
    "hey boss", "hello boss", "good eve", "hi team", "namaste boss", "hiya", "morning boss",
    "good morning boss", "evening", "good evening team",
])
corpus += gen("thanks", [
    "thanks a lot", "thank you boss", "appreciate it", "thanks for that", "thank you sir",
    "that's helpful, thanks", "thanks mate", "cheers boss",
])
corpus += gen("set_role", [
    "i'm the associate producer", "i am the unit producer", "i'm the executive producer",
    "i am the line producer on this film", "i'm the first AD", "my role here is line producer",
])
corpus += gen("briefing", [
    "let's have the briefing", "run me through today", "walk me through the day", "the day brief",
    "give me the lowdown for today", "daily rundown", "run the briefing", "i want the briefing",
])
corpus += gen("slip", [
    "what if we need one more day", "one extra shooting day", "cost of shooting over",
    "if production overruns by 2 days", "what happens if we overrun", "days over schedule cost",
])

X = [c for c, _ in corpus]
y = [l for _, l in corpus]
print(f"corpus: {len(X)} examples · {len(set(y))} intents")

pipeline = Pipeline([
    ("feats", FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])),
    ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=8.0, solver="lbfgs")),
])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.18, random_state=7, stratify=y)
pipeline.fit(X_tr, y_tr)
print(f"holdout accuracy: {pipeline.score(X_te, y_te):.4f}")
cv = cross_val_score(pipeline, X, y, cv=5)
print(f"5-fold CV accuracy: {cv.mean():.4f} ± {cv.std():.4f}")
print("\n" + classification_report(y_te, pipeline.predict(X_te), zero_division=0))
from sklearn.metrics import confusion_matrix
labels = sorted(set(y))
cm = confusion_matrix(y_te, pipeline.predict(X_te), labels=labels)
print("misclassifications (true → predicted):")
for i, true_label in enumerate(labels):
    for j, pred_label in enumerate(labels):
        if i != j and cm[i, j]:
            print(f"  {true_label:16s} → {pred_label:16s} {cm[i, j]}")

pipeline.fit(X, y)  # final fit on everything
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({"pipeline": pipeline, "version": "intent-logreg-v1", "intents": sorted(set(y))}, MODEL_PATH)
print(f"saved → {MODEL_PATH}  ({MODEL_PATH.stat().st_size/1024:.0f} KB)")
