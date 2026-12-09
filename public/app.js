/* ═══════════════════════════════════════════════════════════
   MONSOON PROTOCOL — AI Production Manager · frontend logic
   ═══════════════════════════════════════════════════════════ */
'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const IN = (n) => Number(n || 0).toLocaleString('en-IN');
const cr = (n) => '₹' + (Number(n || 0) / 1e7).toFixed(2) + ' Cr';
const lakh = (n) => '₹' + (Number(n || 0) / 1e5).toFixed(1) + ' L';
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

let STATE = { data: null, selectedDay: null, sending: false, sessionId: null };
const SESSION_KEY = 'mp_session_id';
function freshSessionId() {
  return (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : 'sess-' + Date.now().toString(16) + Math.random().toString(16).slice(2, 8);
}
function getSessionId() {
  try {
    let sid = localStorage.getItem(SESSION_KEY);
    if (!sid) { sid = freshSessionId(); localStorage.setItem(SESSION_KEY, sid); }
    return sid;
  } catch (_) { return freshSessionId(); }
}
function persistSessionId(sid) {
  STATE.sessionId = sid;
  try { localStorage.setItem(SESSION_KEY, sid); } catch (_) { /* private mode */ }
}

/* ─────────────────────────── boot ─────────────────────────── */
document.addEventListener('DOMContentLoaded', init);

async function init() {
  persistSessionId(getSessionId());
  $('#todayDate').textContent = new Date().toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', timeZone: 'Asia/Kolkata' });
  try {
    const res = await fetch('/api/dashboard');
    if (!res.ok) throw new Error('API ' + res.status);
    STATE.data = await res.json();
  } catch (err) {
    $('#tickerInner').textContent = 'Could not reach unit data service — is the server running? (python3 app.py)';
    STATE.data = null;
  }
  const d = STATE.data;
  if (d) {
    STATE.selectedDay = d.days.find((x) => x.status === 'today')?.day ?? 1;
    renderAgentBadge();
    renderTicker();
    renderKpis();
    renderDayStrip();
    renderDayDetail(STATE.selectedDay);
    renderBudget();
    renderRisks();
    renderSafety();
    renderWeather();
    restoreChat();
  } else {
    renderAgentBadge();   // safe: falls back to ML · MISSING/unavailable state
    appendMsg('bot', mdLite('**Unit data unreachable** — the dashboard will not render until the server is back (`python3 app.py`, port 4173). You can still try me — I will try to answer from the ledger.'));
    updateCounts();
  }
  renderQuickChips();

  // hero CTA buttons → agent
  $$('[data-agent]').forEach((b) => b.addEventListener('click', () => sendAgentMessage(b.dataset.agent)));

  // chat form
  $('#chatForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const v = $('#chatField').value.trim();
    if (v && !STATE.sending) sendAgentMessage(v);
  });
  $('#newChatBtn').addEventListener('click', newChat);
  $$('.agent-tab').forEach((btn) => btn.addEventListener('click', () => switchTab(btn.dataset.tab)));
  $('#historyList').addEventListener('click', onHistoryClick);
  $('#clearHistoryBtn').addEventListener('click', clearAllHistory);
  $('#forgetAllBtn').addEventListener('click', forgetAllFacts);
  $('#memoryList').addEventListener('click', onMemoryClick);

  // modal
  $$('[data-close-modal]').forEach((el) => el.addEventListener('click', closeCallSheet));
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeCallSheet(); });
  $('#printCallSheet').addEventListener('click', () => window.print());

  // safety reset
  $('#safetyReset').addEventListener('click', resetSafety);

  // budget: populate department select + wire controls
  const bfDept = $('#bfDept');
  if (bfDept) bfDept.innerHTML = STATE.data ? STATE.data.budget.lines.map(l => `<option value="${esc(l.dept)}">${esc(l.dept)}</option>`).join('') : '<option>Unit data unavailable</option>';
  $('#budgetLogToggle').addEventListener('click', () => { const f = $('#budgetForm'); f.hidden = !f.hidden; if (!f.hidden) $('#bfAmount').focus(); });
  $('#budgetForm').addEventListener('submit', onBudgetFormSubmit);
  $('#budgetClearBtn').addEventListener('click', clearBudgetEdits);
  $('#budgetEntries').addEventListener('click', onBudgetEntryDelete);
  loadBudgetEntries();

  // call sheet: note bar
  $('#addNoteBtn').addEventListener('click', addCallsheetNote);
  $('#noteInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); addCallsheetNote(); } });
  $('#noteChips').addEventListener('click', onCallsheetNoteDelete);
}

/* ─────────────────────── markdown-lite ─────────────────────── */
function mdLite(text) {
  const parts = String(text).split('```');
  return parts.map((part, i) => {
    const safe = esc(part);
    if (i % 2 === 1) return `<pre>${safe.replace(/^\n+|\n+$/g, '')}</pre>`;
    return safe
      .replace(/\[([^\]]+)\]\((\/api\/[^)\s]+)\)/g, '<a class="api-link" href="$2" download>$1</a>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*([^*\n]+)\*/g, '<em>$1</em>')
      .replace(/\n/g, '<br>');
  }).join('');
}

function toast(msg) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 3400);
}


/* ───────── persistent memory: tabs, restore, history, memory ───────── */
function switchTab(name) {
  $$('.agent-tab').forEach((b) => { const on = b.dataset.tab === name; b.classList.toggle('active', on); b.setAttribute('aria-selected', String(on)); });
  ['chatView', 'historyView', 'memoryView'].forEach((id) => { $('#' + id).hidden = id !== name; });
  if (name === 'historyView') loadHistoryList();
  if (name === 'memoryView') loadMemory();
}
function renderSavedMsg(m) {
  if (m.role === 'user') appendMsg('user', esc(m.content));
  else appendMsg('bot', mdLite(m.content), (m.tools && m.tools.length) ? m.tools : null);
}
async function restoreChat() {
  let restored = 0;
  try {
    const res = await fetch('/api/history/' + encodeURIComponent(STATE.sessionId));
    if (res.ok) {
      const out = await res.json();
      for (const m of (out.messages || [])) { if (m.role !== 'note') { renderSavedMsg(m); restored++; } }
    }
  } catch (_) { /* fresh boot */ }
  if (restored > 0) appendNote('Session restored — ' + restored + ' saved message(s) loaded. I remember everything.');
  else greet();
  updateCounts();
}
function newChat() {
  persistSessionId(freshSessionId());
  $('#chatLog').innerHTML = '';
  greet();
  switchTab('chatView');
  toast('New conversation — the old one lives in History');
  updateCounts();
}
async function updateCounts() {
  try { const h = await (await fetch('/api/history')).json(); $('#historyCount').textContent = h.sessions?.length ? '· ' + h.sessions.length : ''; } catch (_) {}
  try { const mem = await (await fetch('/api/memory')).json(); const n = Object.keys(mem.facts || {}).length; $('#memoryCount').textContent = n ? '· ' + n : ''; } catch (_) {}
}
async function loadHistoryList() {
  const list = $('#historyList');
  try {
    const out = await (await fetch('/api/history')).json();
    const sessions = out.sessions || [];
    $('#historyCount').textContent = sessions.length ? '· ' + sessions.length : '';
    list.innerHTML = sessions.length ? sessions.map((s) => `
      <button class="history-item" data-open="${esc(s.id)}" title="Reopen this session">
        <span class="history-title">${esc(s.title || 'Untitled')}</span>
        <span class="history-meta">${new Date(s.lastAt).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })} · ${s.inputs} input${s.inputs === 1 ? '' : 's'} · ${s.messages} msg${s.messages === 1 ? '' : 's'}</span>
        <span class="history-delete" data-del="${esc(s.id)}" role="button" aria-label="Delete session" title="Delete session">×</span>
      </button>`).join('')
      : '<div class="view-empty">No saved sessions yet.<br>Every input you give me lands here.</div>';
  } catch (_) { list.innerHTML = '<div class="view-empty">Could not load history.</div>'; }
}
async function onHistoryClick(e) {
  const del = e.target.closest('[data-del]');
  if (del) {
    e.stopPropagation();
    const id = del.getAttribute('data-del');
    await fetch('/api/history/' + encodeURIComponent(id), { method: 'DELETE' });
    if (id === STATE.sessionId) { persistSessionId(freshSessionId()); $('#chatLog').innerHTML = ''; greet(); }
    loadHistoryList(); updateCounts();
    toast('Session deleted');
    return;
  }
  const item = e.target.closest('[data-open]');
  if (item) {
    const id = item.getAttribute('data-open');
    try {
      const out = await (await fetch('/api/history/' + encodeURIComponent(id))).json();
      persistSessionId(id);
      $('#chatLog').innerHTML = '';
      for (const m of (out.messages || [])) if (m.role !== 'note') renderSavedMsg(m);
      appendNote('Reopened saved session — every saved input below is yours.');
      switchTab('chatView');
      $('#chatLog').scrollTop = $('#chatLog').scrollHeight;
    } catch (_) { toast('Could not open session'); }
  }
}
async function clearAllHistory() {
  if (!confirm('Wipe ALL saved inputs, replies and sessions? This cannot be undone.')) return;
  await fetch('/api/history', { method: 'DELETE' });
  persistSessionId(freshSessionId());
  $('#chatLog').innerHTML = '';
  greet();
  loadHistoryList(); updateCounts();
  toast('All saved history wiped');
}
async function loadMemory() {
  const list = $('#memoryList');
  try {
    const mem = await (await fetch('/api/memory')).json();
    const facts = mem.facts || {};
    const n = Object.keys(facts).length;
    $('#memoryCount').textContent = n ? '· ' + n : '';
    $('#memoryStats').textContent = `${mem.totalInputs} input${mem.totalInputs === 1 ? '' : 's'} saved · ${mem.sessions} session${mem.sessions === 1 ? '' : 's'} · ${n} fact${n === 1 ? '' : 's'}`;
    if (!n) { list.innerHTML = '<div class="view-empty">No facts yet.<br>Tell me “my name is …” or “remember …” in chat.</div>'; return; }
    const label = (k) => k === 'name' ? 'You are' : k === 'role' ? 'Your role' : k === 'company' ? 'Your unit' : k.startsWith('note:') ? 'Note' : k;
    list.innerHTML = Object.entries(facts).map(([k, v]) => `
      <div class="memory-item">
        <span class="memory-tag">${esc(label(k))}</span>
        <span class="memory-value">${esc(v)}</span>
        <button class="memory-delete" data-key="${esc(k)}" aria-label="Forget ${esc(k)}" title="Forget">×</button>
      </div>`).join('');
  } catch (_) { list.innerHTML = '<div class="view-empty">Could not load memory.</div>'; }
}
async function onMemoryClick(e) {
  const btn = e.target.closest('[data-key]');
  if (!btn) return;
  await fetch('/api/memory/' + encodeURIComponent(btn.getAttribute('data-key')), { method: 'DELETE' });
  loadMemory(); updateCounts();
  toast('Forgotten');
}
async function forgetAllFacts() {
  if (!confirm('Forget everything I have learned about you?')) return;
  await fetch('/api/memory', { method: 'DELETE', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ confirm: true }) });
  loadMemory(); updateCounts();
  toast('Memory wiped — fresh slate');
}


/* ───────── budget: user entries ───────── */
const signedLakh = (n) => (n >= 0 ? '+' : '−') + '₹' + (Math.abs(n) / 1e5).toFixed(1) + ' L';

async function reloadBudget() {
  try {
    const fresh = await (await fetch('/api/dashboard')).json();
    STATE.data = fresh;
    renderKpis();
    renderBudget();
  } catch (_) { /* keep old view */ }
  loadBudgetEntries();
}

async function onBudgetFormSubmit(e) {
  e.preventDefault();
  const dept = $('#bfDept').value;
  const lakh = parseFloat($('#bfAmount').value);
  if (!dept || !Number.isFinite(lakh) || lakh === 0) { toast('Enter a non-zero amount in lakhs'); return; }
  const type = $('#bfType').value;
  const note = $('#bfNote').value.trim();
  try {
    const res = await fetch('/api/budget/entry', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dept, amount: Math.round(lakh * 1e5), type: (type === 'adjustment' || lakh < 0) ? 'adjustment' : 'actual', note }),
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'entry failed');
    $('#budgetForm').hidden = true;
    $('#bfAmount').value = ''; $('#bfNote').value = '';
    await reloadBudget();
    toast(`Logged ${signedLakh(out.amount)} · ${out.dept.split(' &')[0]}`);
  } catch (err) { toast('Could not log entry — ' + err.message); }
}

async function onBudgetEntryDelete(e) {
  const btn = e.target.closest('[data-del-entry]');
  if (!btn) return;
  await fetch('/api/budget/entry/' + encodeURIComponent(btn.getAttribute('data-del-entry')), { method: 'DELETE' });
  await reloadBudget();
  toast('Entry removed — figures revert');
}

async function clearBudgetEdits() {
  const { totals } = await (await fetch('/api/budget/entries')).json();
  if (!totals || !totals.count) { toast('Your log is already empty'); return; }
  if (!confirm(`Remove your ${totals.count} logged entr${totals.count === 1 ? 'y' : 'ies'}? Figures revert to unit baseline.`)) return;
  await fetch('/api/budget/entries', { method: 'DELETE' });
  await reloadBudget();
  toast('Budget edits cleared');
}

async function loadBudgetEntries() {
  const box = $('#budgetEntries');
  if (!box) return;
  try {
    const { entries, totals } = await (await fetch('/api/budget/entries')).json();
    if (!entries.length) { box.innerHTML = ''; return; }
    const rows = entries.slice(0, 4).map((e) => `
      <div class="be-row">
        <span class="be-dept">${esc(e.dept)}</span>
        <span class="be-amt ${e.amount >= 0 ? '' : 'neg'}">${signedLakh(e.amount)}</span>
        <span class="be-note">${esc(e.note || e.type)}</span>
        <button class="memory-delete" data-del-entry="${e.id}" aria-label="Remove entry" title="Remove">×</button>
      </div>`).join('');
    const more = entries.length > 4 ? `<div class="be-more">+ ${entries.length - 4} more — ask the agent “what did I log?”</div>` : '';
    box.innerHTML = `<div class="be-head"><span>YOUR LOGGED ENTRIES · ${totals.count}</span><span class="be-total">${signedLakh(totals.actual)} actuals</span></div>${rows}${more}`;
  } catch (_) { box.innerHTML = ''; }
}

/* ───────── call sheet: unit notes ───────── */
async function renderCallsheetNotes(day) {
  const chips = $('#noteChips');
  if (!chips) return;
  try {
    const { notes } = await (await fetch('/api/callsheet-note/' + day)).json();
    chips.innerHTML = notes.length
      ? notes.map((n) => `<span class="note-chip" title="Added ${new Date(n.createdAt).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })}">“${esc(n.text)}”<button class="note-chip-del" data-del-note="${n.id}" aria-label="Remove note">×</button></span>`).join('')
      : '';
  } catch (_) { chips.innerHTML = ''; }
}
async function refreshCallSheet(day) {
  try { $('#callSheetPre').textContent = await (await fetch(`/api/callsheet/${day}`)).text(); } catch (_) {}
  renderCallsheetNotes(day);
}
async function addCallsheetNote() {
  const input = $('#noteInput');
  const text = input.value.trim();
  if (text.length < 3 || CURRENT_SHEET_DAY == null) { toast('Give me at least a few characters'); return; }
  const res = await fetch('/api/callsheet-note', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ day: CURRENT_SHEET_DAY, text }),
  });
  if (res.ok) { input.value = ''; await refreshCallSheet(CURRENT_SHEET_DAY); toast('Note pinned to the sheet'); }
  else { const out = await res.json().catch(() => ({})); toast(out.error || 'Could not save note'); }
}
async function onCallsheetNoteDelete(e) {
  const btn = e.target.closest('[data-del-note]');
  if (!btn || CURRENT_SHEET_DAY == null) return;
  await fetch('/api/callsheet-note/' + encodeURIComponent(btn.getAttribute('data-del-note')), { method: 'DELETE' });
  await refreshCallSheet(CURRENT_SHEET_DAY);
  toast('Note removed');
}

/* ─────────────────────── agent badge ─────────────────────── */
function renderAgentBadge() {
  const a = (STATE.data && STATE.data.agent) || {};
  const el = $('#agentModeBadge');
  if (a.nvidia) { el.textContent = 'NVIDIA · FREE'; el.classList.add('llm'); $('#agentFoot').textContent = `NVIDIA NIM agent — ${a.nvidiaModel || a.model || 'free model'} (build.nvidia.com) · numbers grounded in unit data via tools`; }
  else if (a.modelLoaded) { el.textContent = 'ML · LOCAL'; el.classList.add('llm'); $('#agentFoot').textContent = `ML agent — local intent model (${a.model || 'intent-logreg'} · ${a.intents || 32} intents) · 100% grounded in unit data · no API key needed`; }
  else { el.textContent = 'ML · MISSING'; $('#agentFoot').textContent = 'ML model not found — run scripts/train_intent_model.py to rebuild models/intent_model.joblib'; }
}

/* ─────────────────────── ticker ─────────────────────── */
function renderTicker() {
  const items = (STATE.data.alerts || []).filter((a) => a.severity === 'critical' || a.severity === 'high');
  const glyph = { critical: '■ CRIT', high: '▲ HIGH' };
  const line = items.map((a) => `${glyph[a.severity] || '•'} — ${a.title}`).join('   ◆   ');
  const full = line + '   ◆   ';
  $('#tickerInner').textContent = full + full; // duplicated for seamless loop
}

/* ─────────────────────── KPIs ─────────────────────── */
function renderKpis() {
  const k = STATE.data.kpis;
  const pagesPct = Math.round((k.pagesShot / k.pagesTotal) * 100);
  const scenesPct = Math.round((k.scenesShot / k.scenesTotal) * 100);
  const cards = [
    { label: 'Schedule', value: (k.scheduleVarianceDays >= 0 ? '+' : '') + k.scheduleVarianceDays + '<small> day</small>', cls: k.scheduleVarianceDays >= 0 ? 'good' : 'bad', sub: k.scheduleNote },
    { label: 'Budget Deployed', value: k.budgetBurnPct + '<small>%</small>', cls: k.budgetBurnPct > 60 ? 'bad' : 'warn', sub: `Projected +${cr(k.projectedOverrunCr * 1e7)} vs sanction` },
    { label: 'Pages Shot', value: k.pagesShot + '<small> / ' + k.pagesTotal + '</small>', cls: 'teal', sub: `${pagesPct}% of script · scenes ${k.scenesShot}/${k.scenesTotal} (${scenesPct}%)` },
    { label: 'Open Risks', value: k.openRisks + `<small> · ${k.criticalRisks} critical</small>`, cls: 'bad', sub: 'Lalbagh permit · stunt cover · police NOC' },
    { label: 'Safety Gates', value: k.safetyScore + '<small> / ' + k.safetyTotal + '</small>', cls: k.safetyScore === k.safetyTotal ? 'good' : 'warn', sub: '2 critical gates open — see checklist' },
    { label: 'Hours / Day', value: k.avgHoursPerDay + '<small> h avg</small>', cls: 'warn', sub: `${k.mealPenalties} meal penalties · union guide 9h` },
  ];
  $('#kpiStrip').innerHTML = cards.map((c) => `
    <div class="kpi">
      <div class="kpi-label">${esc(c.label)}</div>
      <div class="kpi-value ${c.cls}">${c.value}</div>
      <div class="kpi-sub">${esc(c.sub)}</div>
    </div>`).join('');
}

/* ─────────────────────── schedule ─────────────────────── */
function kindGlyph(kind) { return kind === 'night' ? '🌙' : kind === 'split' ? '⛅' : '☀️'; }
const fmtDayLong = (iso) => new Date(iso + 'T00:00:00+05:30').toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'Asia/Kolkata' });

function renderDayStrip() {
  const strip = $('#dayStrip');
  strip.innerHTML = STATE.data.days.map((d) => `
    <button class="day-cell ${d.status} ${d.day === STATE.selectedDay ? 'selected' : ''}" role="tab" aria-selected="${d.day === STATE.selectedDay}" data-day="${d.day}" title="${esc(d.title)}">
      <span class="d-dow">${esc(d.weekday.toUpperCase())} ${d.day}</span>
      <span class="d-num">${d.day}</span>
      <span class="d-kind">${kindGlyph(d.kind)}</span>
      <span class="d-pages">${d.pages}pg</span>
    </button>`).join('');
  $$('.day-cell', strip).forEach((cell) => cell.addEventListener('click', () => {
    STATE.selectedDay = Number(cell.dataset.day);
    $$('.day-cell', strip).forEach((c) => { c.classList.toggle('selected', Number(c.dataset.day) === STATE.selectedDay); c.setAttribute('aria-selected', String(Number(c.dataset.day) === STATE.selectedDay)); });
    renderDayDetail(STATE.selectedDay);
  }));
}

function renderDayDetail(dayNum) {
  const d = STATE.data.days.find((x) => x.day === dayNum);
  const box = $('#dayDetail');
  if (!d) { box.innerHTML = '<div class="dd-empty">Day not found.</div>'; return; }
  const wx = STATE.data.weather.find((w) => w.date === d.date);
  const scenes = STATE.data.scenes.filter((s) => s.day === dayNum);
  const isHeavy = d.estHours >= 10.5;
  const wxChip = wx ? `<span class="meta-chip wx-rain">🌧 ${wx.rainPct}% · ${wx.tempC}°C</span>` : '';

  const sceneRows = scenes.length ? scenes.map((s) => `
    <div class="scene-row">
      <div class="scene-num">${esc(s.scene)}</div>
      <div class="scene-info">
        <div class="scene-head" title="${esc(s.heading)}">${esc(s.heading)}</div>
        <div class="scene-brief">${esc(s.brief)}</div>
        ${s.cast.length ? `<div class="scene-cast">${esc(s.cast.join(' · '))}</div>` : ''}
      </div>
      <div class="scene-right">
        <div class="scene-pages">${s.pages} pgs</div>
        <span class="scene-tag ${esc(s.status)}">${s.status === 'done' ? 'SHOT ✓' : s.status === 'today' ? 'TODAY' : 'SCHEDULED'}</span>
        ${s.stunt ? '<span class="scene-tag stunt">STUNT</span>' : ''}
      </div>
    </div>`).join('')
  : `<div class="dd-empty">${d.status === 'done' ? '✓ Completed — pages banked, rushes in dailies.' : 'Company move day — no scenes scheduled.'}</div>`;

  box.innerHTML = `
    <div class="dd-head">
      <div>
        <div class="dd-title">${esc(d.title)}</div>
        <div class="dd-sub">DAY ${d.day} · ${fmtDayLong(d.date).toUpperCase()} · ${esc(d.locationName)}</div>
      </div>
      <div class="dd-call">
        <div class="dd-time">${esc(d.call)}</div>
        <div class="dd-times">CREW CALL · WRAP ${esc(d.wrap)}</div>
      </div>
    </div>
    <div class="dd-body">
      <div class="dd-meta">
        <span class="meta-chip kind-${d.kind === 'night' ? 'night' : 'day'}">${kindGlyph(d.kind)} ${d.kind.toUpperCase()}</span>
        <span class="meta-chip">⏱ ${d.estHours} hrs</span>
        <span class="meta-chip">📄 ${d.pages} pages</span>
        ${wxChip}
        ${isHeavy ? '<span class="meta-chip heavy">⚠ HEAVY DAY</span>' : ''}
      </div>
      <div class="dd-scenes">${sceneRows}</div>
      <div class="dd-notes">${esc(d.notes)}</div>
      <div class="dd-actions">
        <button class="mini-btn" id="openCallSheet">Generate call sheet →</button>
        <button class="mini-btn" id="askAboutDay">Ask the agent about Day ${d.day}</button>
      </div>
    </div>`;

  $('#openCallSheet').addEventListener('click', () => openCallSheet(dayNum));
  $('#askAboutDay').addEventListener('click', () => sendAgentMessage(`What should I know about Day ${dayNum}?`));
}

/* ─────────────────────── call sheet modal ─────────────────────── */
let CURRENT_SHEET_DAY = null;
async function openCallSheet(dayNum) {
  CURRENT_SHEET_DAY = dayNum;
  const dl = $('#downloadCallSheet');
  if (dl) dl.setAttribute('href', '/api/callsheet/' + dayNum + '/pdf');
  $('#callSheetTitle').textContent = `Call Sheet · Day ${dayNum}`;
  $('#callSheetPre').textContent = 'Fetching call sheet…';
  $('#noteChips').innerHTML = '';
  $('#noteInput').value = '';
  $('#callSheetModal').hidden = false;
  await refreshCallSheet(dayNum);
}
function closeCallSheet() { $('#callSheetModal').hidden = true; }

/* ─────────────────────── budget ─────────────────────── */
function renderBudget() {
  const { lines, summary } = STATE.data.budget;
  const alloc = summary.totalAllocated, spent = summary.totalSpent;
  const pct = Math.min(100, (spent / alloc) * 100);

  // donut
  const R = 78, CIRC = 2 * Math.PI * R;
  $('#budgetDonut').innerHTML = `
    <circle cx="100" cy="100" r="${R}" fill="none" stroke="#1f2330" stroke-width="22"/>
    <circle cx="100" cy="100" r="${R}" fill="none" stroke="url(#amberGrad)" stroke-width="22"
      stroke-linecap="round" stroke-dasharray="${CIRC}" stroke-dashoffset="${CIRC * (1 - pct / 100)}"
      transform="rotate(-90 100 100)" style="transition:stroke-dashoffset 1.4s cubic-bezier(.22,1,.36,1)"/>
    <defs><linearGradient id="amberGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#e0a63a"/><stop offset="1" stop-color="#ffc94d"/>
    </linearGradient></defs>`;
  $('#donutPct').textContent = pct.toFixed(0) + '%';

  $('#budgetTotals').innerHTML = `
    sanction <b>${cr(alloc)}</b><br>
    deployed <b>${cr(spent)}</b><br>
    proj. final <b>${cr(summary.projectedFinal)}</b> <span style="color:${summary.projectedOverrun > 0 ? 'var(--red)' : 'var(--green)'}">(${summary.projectedOverrun >= 0 ? '+' : ''}${cr(summary.projectedOverrun)})</span>`;

  // department bars, hottest first
  const sorted = [...lines].sort((a, b) => (b.spent / b.allocated) - (a.spent / a.allocated));
  $('#deptBars').innerHTML = sorted.map((l) => {
    const ratio = l.spent / l.allocated;
    const over = (l.projectedFinal ?? l.allocated) > l.allocated;
    const w = Math.min(100, ratio * 100);
    const cls = over ? 'over' : ratio > 0.75 ? 'warm' : '';
    const userTag = (l.userActual || 0) !== 0 ? ` · <span class="dept-you">you ${l.userActual >= 0 ? '+' : '−'}${(Math.abs(l.userActual) / 1e5).toFixed(1)}L</span>` : '';
    const userTitle = (l.userActual || 0) !== 0 ? ` · includes your entries (${l.userActual >= 0 ? '+' : ''}${(l.userActual / 1e5).toFixed(1)} L)` : '';
    return `
      <div class="dept-row" title="${esc(l.dept)} — spent ${cr(l.spent)} of ${cr(l.allocated)} · projected final ${cr(l.projectedFinal)}${userTitle}">
        <div class="dept-name">${esc(l.dept)}${userTag}</div>
        <div class="dept-track"><div class="dept-fill ${cls}" style="width:${w}%"></div></div>
        <div class="dept-amt ${over ? 'over' : ''}">${(ratio * 100).toFixed(0)}%${over ? ' ▲' : ''}</div>
      </div>`;
  }).join('');

  const hot = summary.hotDepartments.map((h) => `${h.dept} +${lakh(h.over)}`).join(' · ');
  const contingencyLeft = (summary.contingency?.allocated || 0) - (summary.contingency?.spent || 0);
  const your = (summary.userEntryCount || 0) > 0
    ? `<span><b>Your log:</b> ${summary.userEntryCount} entr${summary.userEntryCount === 1 ? 'y' : 'ies'} · ${summary.userActual >= 0 ? '+' : ''}${(summary.userActual / 1e5).toFixed(1)} L actuals</span>`
    : '';
  $('#budgetFoot').innerHTML = `
    <span><b>Over-allocation watch:</b> ${hot || 'none'}</span>
    ${your}
    <span><b>Contingency intact:</b> ${cr(contingencyLeft)} of ${cr(summary.contingency?.allocated || 0)}</span>`;
}

/* ─────────────────────── risks ─────────────────────── */
function renderRisks() {
  const risks = STATE.data.risks;
  const sorted = [...risks].sort((a, b) => (b.likelihood * b.impact) - (a.likelihood * a.impact));
  $('#riskList').innerHTML = sorted.map((r) => `
    <div class="risk-item ${esc(r.severity)}">
      <div class="risk-id">${esc(r.id)}</div>
      <div style="min-width:0;flex:1">
        <div class="risk-title">${esc(r.title)}</div>
        <div class="risk-mit">↳ ${esc(r.mitigation)}</div>
      </div>
      <span class="risk-badge ${esc(r.status)}">${esc(r.status.toUpperCase())}</span>
    </div>`).join('');
}

/* ─────────────────────── safety ─────────────────────── */
function renderSafety() {
  const items = STATE.data.safetyToday;
  $('#safetyList').innerHTML = items.map((s) => `
    <label class="safety-item ${s.done ? 'done' : ''}" data-id="${esc(s.id)}" tabindex="0">
      <input type="checkbox" ${s.done ? 'checked' : ''} aria-label="${esc(s.item)}">
      <span class="safety-box"><svg viewBox="0 0 24 24" fill="none"><path d="M4 12.5l5 5L20 6.5" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
      <span class="safety-text">${esc(s.item)}${s.critical ? '<span class="crit-flag">CRITICAL</span>' : ''}
        <span class="safety-owner">${esc(s.id)} · ${esc(s.owner)}</span>
      </span>
    </label>`).join('');
  updateSafetyScore();

  $$('.safety-item').forEach((el) => {
    const toggle = () => toggleSafety(el.dataset.id, el);
    el.addEventListener('click', (e) => { e.preventDefault(); toggle(); });
    el.addEventListener('keydown', (e) => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); toggle(); } });
  });
}
async function toggleSafety(id, el) {
  try {
    const res = await fetch('/api/safety/toggle', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id }) });
    if (!res.ok) throw new Error('toggle failed');
    const out = await res.json();
    STATE.data.safetyToday = out.safetyToday;
    STATE.data.kpis.safetyScore = out.safetyScore;
    const item = out.safetyToday.find((s) => s.id === id);
    el.classList.toggle('done', item.done);
    $('input', el).checked = item.done;
    updateSafetyScore();
    toast(`${item.done ? '✓ Gate green' : '■ Gate OPEN'} — ${id}`);
  } catch (_) { toast('Could not toggle — server unreachable'); }
}
function updateSafetyScore() {
  const done = STATE.data.safetyToday.filter((s) => s.done).length;
  $('#safetyScoreNum').textContent = done;
  const kpiEl = $$('.kpi-value')[4];
  if (kpiEl) kpiEl.innerHTML = `${done}<small> / ${STATE.data.safetyToday.length}</small>`;
}
async function resetSafety() {
  try {
    const res = await fetch('/api/safety/reset', { method: 'POST' });
    const out = await res.json();
    STATE.data.safetyToday = out.safetyToday;
    renderSafety();
    toast('Safety board reset to unit baseline');
  } catch (_) { toast('Reset failed'); }
}

/* ─────────────────────── weather ─────────────────────── */
function renderWeather() {
  const icon = (pct) => pct >= 55 ? '🌧️' : pct >= 30 ? '🌦️' : '☀️';
  $('#weatherStrip').innerHTML = STATE.data.weather.map((w) => `
    <div class="wx-card ${w.rainPct >= 55 ? 'wet' : ''}" title="${esc(w.condition)}">
      <div class="wx-day">${esc(w.day.toUpperCase())}</div>
      <div class="wx-icon">${icon(w.rainPct)}</div>
      <div class="wx-temp">${w.tempC}°</div>
      <div class="wx-rain">${w.rainPct}% rain</div>
      <div class="wx-cond">${esc(w.condition)}</div>
    </div>`).join('');
}

/* ─────────────────────── chat ─────────────────────── */
const QUICK = [
  'Morning briefing', 'Any conflicts?', 'Are we over budget?', 'Call sheet tomorrow', 'Call sheet PDF',
  'Safety gates', 'Weather this week', 'What if we slip 2 days?', 'Critical risks only',
];
function renderQuickChips() {
  $('#quickChips').innerHTML = QUICK.map((q) => `<button class="chip">${esc(q)}</button>`).join('');
  $$('.chip', $('#quickChips')).forEach((c) => c.addEventListener('click', () => sendAgentMessage(c.textContent)));
}

function appendMsg(role, html, extra) {
  const div = document.createElement('div');
  div.className = 'msg ' + (role === 'user' ? 'msg-user' : 'msg-bot');
  div.innerHTML = html + (extra ? `<div class="tool-chips">${extra.map((t) => `<span class="tool-chip">${esc(t)}</span>`).join('')}</div>` : '');
  $('#chatLog').appendChild(div);
  $('#chatLog').scrollTop = $('#chatLog').scrollHeight;
  return div;
}
function appendNote(text) {
  const div = document.createElement('div');
  div.className = 'msg-note';
  div.innerHTML = mdLite(text);
  $('#chatLog').appendChild(div);
  $('#chatLog').scrollTop = $('#chatLog').scrollHeight;
}
function showTyping() {
  const div = document.createElement('div');
  div.className = 'msg msg-bot typing-wrap';
  div.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';
  $('#chatLog').appendChild(div);
  $('#chatLog').scrollTop = $('#chatLog').scrollHeight;
  return div;
}
function greet() {
  if (!STATE.data) {
    appendMsg('bot', mdLite('**Unit data unreachable** — I will be able to answer properly once the server is back (`python3 app.py`).'));
    return;
  }
  const k = STATE.data.kpis;
  const name = STATE.data.profile && STATE.data.profile.name;
  appendMsg('bot', mdLite(
    `Namaste${name ? ', **' + esc(name) + '**' : ''}. **Day ${STATE.data.agent.todayNum} of 24** and we’re calling MG Road at 16:00 for the hero fight.\n\n` +
    `Quick read: pages at **${Math.round((k.pagesShot / k.pagesTotal) * 100)}%**, burn at **${k.budgetBurnPct}%**, **${k.criticalRisks} critical risks** open — the police NOC for tonight’s traffic stop is still pending, and Day 19’s Lalbagh permit needs a validity change today.\n\n` +
    `Ask me anything — every input you give me is saved. (Try “what do you know about me?”)`
  ));
  updateCounts();
}
async function sendAgentMessage(text) {
  if (STATE.sending) return;
  STATE.sending = true;
  $('#chatField').value = '';
  appendMsg('user', esc(text));
  const typing = showTyping();
  try {
    const res = await fetch('/api/agent', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, sessionId: STATE.sessionId }),
    });
    const out = await res.json();
    typing.remove();
    if (out.error) { appendMsg('bot', mdLite('**Agent error:** ' + out.error)); }
    else {
      appendMsg('bot', mdLite(out.reply || '(empty)'), out.toolsUsed?.length ? out.toolsUsed : null);
      if (out.note) appendNote(out.note);
      if (out.sessionId && out.sessionId !== STATE.sessionId) persistSessionId(out.sessionId);
      updateCounts();
    }
  } catch (err) {
    typing.remove();
    appendMsg('bot', mdLite('**Connection lost** — the unit server is unreachable. Check that `python3 app.py` is running on port 4173, then try again.'));
  } finally {
    STATE.sending = false;
    $('#chatLog').scrollTop = $('#chatLog').scrollHeight;
  }
}
