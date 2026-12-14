// Instructor: sessions list, context menu and finished-session overview.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Professor: sessions browser ────────────────────────
async function showSessionsScreen() {
    showScreen('screen-prof-sessions');
    await refreshSessionsList();
}

// Leave the open session and return to the sessions list. The session itself stays
// on the server; this is only navigation.
async function backToSessions() {
    disconnectWS();
    stopLiveCountdown();
    APP.sessionId = null;
    rememberOpenSession(null);
    await showSessionsScreen();
}

// The open session is remembered for this tab, so a reload opens it again.
function rememberOpenSession(sid) {
    try {
        if (sid) sessionStorage.setItem('beer_open_session', sid);
        else sessionStorage.removeItem('beer_open_session');
    } catch (e) {}
}
function rememberedOpenSession() {
    try { return sessionStorage.getItem('beer_open_session'); } catch (e) { return null; }
}

// The server lists only the sessions whose owner tokens this browser holds.
async function refreshSessionsList() {
    const tokens = ownerTokens();
    const r = await api('/api/sessions', null, {
        noSession: true, headers: { 'X-Owner-Tokens': Object.values(tokens).join(',') },
    });
    if (r.status === 401 || r.status === 429) { signOut(r.error); return; }
    const list = document.getElementById('sessionsList');
    const empty = document.getElementById('noSessionsMsg');
    const items = r.sessions || [];
    if (!r.error) {
        // Forget tokens of sessions the server no longer has (deleted, or a restart).
        const known = new Set(items.map(s => s.session_id));
        Object.keys(tokens).filter(sid => !known.has(sid)).forEach(forgetOwnerToken);
    }
    if (!items.length) {
        list.innerHTML = '';
        empty.style.display = '';
        return;
    }
    empty.style.display = 'none';
    list.innerHTML = items.map(s => {
        const phaseLabel = ({lobby:'Lobby', designing:'Designing', playing:'Playing', finished:'Finished'})[s.phase] || escapeHtml(s.phase);
        const phaseClass = `phase-${s.phase || 'lobby'}`;
        const updated = s.updated_at ? new Date(s.updated_at * 1000).toLocaleString() : '';
        return `<div class="session-item" data-sid="${s.session_id}"
                 onclick="openSession('${s.session_id}')"
                 oncontextmenu="openSessionCtxMenu(event, '${s.session_id}'); return false;">
            <div class="session-main">
                <div class="session-name">${escapeHtml(s.name || s.session_id)}</div>
                <div class="session-meta">
                    <span class="phase-pill ${phaseClass}">${phaseLabel}</span>
                    <span>${s.player_count} player${s.player_count !== 1 ? 's' : ''}</span>
                    <span>${s.team_count} team${s.team_count !== 1 ? 's' : ''}</span>
                    <span>${weekLabel(s.current_round, s.total_rounds)}</span>
                    <span class="text-muted">${updated}</span>
                </div>
            </div>
            <button class="session-dots" onclick="event.stopPropagation(); openSessionCtxMenu(event, '${s.session_id}')" title="Actions">⋯</button>
        </div>`;
    }).join('');
}

function openCreateSessionDialog() {
    document.getElementById('newSessionName').value = '';
    document.getElementById('createSessionModal').style.display = '';
    setTimeout(() => document.getElementById('newSessionName').focus(), 30);
}
function closeCreateSessionDialog() {
    document.getElementById('createSessionModal').style.display = 'none';
}

async function confirmCreateSession() {
    const name = document.getElementById('newSessionName').value.trim();
    const body = { name };
    if (APP.uiKey) body.api_key = APP.uiKey;
    const r = await api('/api/sessions', body, { noSession: true });
    if (r.status === 401 || r.status === 429) { closeCreateSessionDialog(); signOut(r.error); return; }
    if (r.error) { alert(r.error); return; }
    saveOwnerToken(r.session_id, r.owner_token);
    closeCreateSessionDialog();
    await openSession(r.session_id);
}

async function openSession(sid) {
    APP.sessionId = sid;
    const s = await loadSessionState();
    if (!s) return;
    rememberOpenSession(sid);
    renderSession(s);
    connectWS();
}

// The open session's state, or null after handling an error (sign-in, gone, other).
async function loadSessionState() {
    let s = await fetchState();
    if (s.status === 401 || s.status === 429) { signOut(s.error); return null; }
    if (s.status === 403 || s.status === 404) { handleSessionGone(); return null; }
    if (s.error) { alert(s.error); return null; }
    // Self-hosting: a key entered at sign-in also serves sessions created before it.
    if (!s.ai.available && APP.uiKey) {
        const r = await api('/api/api-key', { api_key: APP.uiKey });
        if (r.error) alert(r.error);
        else s = await fetchState();
    }
    return s;
}

// After a reconnect or a phase change: show the session as the server has it now.
async function resyncInstructor() {
    if (!APP.sessionId) return;
    const s = await loadSessionState();
    if (!s) return;
    const onOverview = document.getElementById('screen-prof-overview').classList.contains('active');
    if (s.phase === 'finished' && onOverview) {
        renderSessionOverview(s);
        return;
    }
    renderSession(s);
}

// The instructor screen for the session's phase, filled from /api/state.
function renderSession(s) {
    APP.ai = s.ai;
    APP.sessionName = s.name;
    APP.playMode = s.settings.play_mode;
    APP.totalRounds = s.total_rounds;
    renderAiUsage(s.ai_usage);
    stopLiveCountdown();
    if (s.phase === 'finished') {
        renderProfResults({ teams: s.teams_summary, standings: s.standings, prizes: s.prizes,
                            game_num: s.game_num, end: s.game_meta && s.game_meta.end,
                            weeks_played: s.weeks_played, game_error: s.game_error });
    } else if (s.phase === 'lobby') {
        initLobbyFromState(s);
        showScreen('screen-lobby');
    } else if (s.phase === 'designing') {
        initDesigningFromState(s);
        showScreen('screen-prof-designing');
    } else if (s.phase === 'playing') {
        initPlayingFromState(s);
        showScreen('screen-prof-playing');
    }
}

// ── Right-click context menu ───────────────────────────
let _ctxSessionId = null;
function openSessionCtxMenu(ev, sid) {
    ev.preventDefault();
    ev.stopPropagation();
    _ctxSessionId = sid;
    const m = document.getElementById('sessionCtxMenu');
    m.style.display = '';
    const x = (ev.clientX || 0);
    const y = (ev.clientY || 0);
    m.style.left = x + 'px';
    m.style.top = y + 'px';
}
function hideSessionCtxMenu() {
    document.getElementById('sessionCtxMenu').style.display = 'none';
    _ctxSessionId = null;
}
document.addEventListener('click', () => hideSessionCtxMenu());

function ctxOpenSession() { if (_ctxSessionId) { const sid = _ctxSessionId; hideSessionCtxMenu(); openSession(sid); } }
async function ctxRenameSession() {
    if (!_ctxSessionId) return;
    const sid = _ctxSessionId;
    hideSessionCtxMenu();
    const name = prompt('New session name:');
    if (!name) return;
    // Simple rename: settings endpoint doesn't cover name; reuse /api/sessions POST? No.
    // We'll PATCH via a tiny endpoint — for now, fall back: not supported.
    alert('Renaming is not implemented yet.');
}
async function ctxDeleteSession() {
    if (!_ctxSessionId) return;
    const sid = _ctxSessionId;
    hideSessionCtxMenu();
    const ok = confirm('Permanently delete this session? This cannot be undone.');
    if (!ok) return;
    const r = await api(`/api/sessions/${encodeURIComponent(sid)}`, null,
                        { method: 'DELETE', noSession: true, sessionId: sid });
    if (r.error) { alert(r.error); return; }
    forgetOwnerToken(sid);
    if (APP.sessionId === sid) APP.sessionId = null;
    refreshSessionsList();
}

// ── Week-by-week details of the current game (instructor) ──
async function showSessionOverview() {
    const s = await fetchState();
    if (s.error) { alert(s.error); return; }
    renderSessionOverview(s);
    showScreen('screen-prof-overview');
}

function backToResults() {
    showScreen('screen-prof-results');
}

function renderSessionOverview(s) {
    document.getElementById('overviewTitle').textContent = `Game ${s.game_num}, week by week`;
    const body = document.getElementById('overviewBody');
    const teams = (s.teams_summary || []).slice().sort((a, b) => a.total_cost - b.total_cost);
    if (!teams.length) { body.innerHTML = '<p class="text-muted">No weeks played yet.</p>'; return; }
    body.innerHTML = teams.map((team, i) => {
        const roleSummary = team.roles.map(r =>
            `<span class="role-badge ${r.role}">${r.role}</span> ${escapeHtml(r.player_name)} <span class="text-muted">(${money(r.cost)})</span>`
        ).join(' · ');
        return `<div class="overview-team">
            <button class="overview-team-head" onclick="toggleOverviewTeam('${team.id}')">
                <div class="lb-rank ${rankClass(i)}">${i + 1}</div>
                <div class="overview-team-info">
                    <div class="team-name">${escapeHtml(team.name)}</div>
                    <div class="team-members">${roleSummary}</div>
                </div>
                <div class="lb-cost">${money(team.total_cost)}</div>
                <span class="overview-toggle" id="overview-toggle-${team.id}">▸</span>
            </button>
            <div class="overview-team-body" id="overview-body-${team.id}" style="display:none">
                ${renderOverviewTeamRounds(team)}
            </div>
        </div>`;
    }).join('');
}

function toggleOverviewTeam(tid) {
    const body = document.getElementById(`overview-body-${tid}`);
    const tog = document.getElementById(`overview-toggle-${tid}`);
    if (!body) return;
    const open = body.style.display !== 'none';
    body.style.display = open ? 'none' : '';
    if (tog) tog.textContent = open ? '▸' : '▾';
}

function renderOverviewTeamRounds(team) {
    const weeks = Math.max(...team.roles.map(r => (r.rounds || []).length), 0);
    if (!weeks) return '<p class="text-muted">No weeks played yet.</p>';
    let html = '';
    for (let i = 0; i < weeks; i++) {
        const rid = `${team.id}-week-${i + 1}`;
        html += `<div class="overview-round">
            <button class="overview-round-head" onclick="toggleOverviewRound('${rid}')">
                <strong>Week ${i + 1}</strong>
                <span class="overview-toggle" id="overview-rtog-${rid}">▸</span>
            </button>
            <div class="overview-round-body" id="overview-rbody-${rid}" style="display:none">`;
        for (const role of ROLES) {
            const r = team.roles.find(x => x.role === role);
            const rd = r && (r.rounds || [])[i];
            if (!rd) continue;
            const view = recordView(rd);
            const stats = seatFields(role).map(([key, label]) => `${label} ${seatValue(key, view)}`).join(' · ');
            html += `<div class="overview-role-row">
                <div class="overview-role-head"><span class="role-badge ${role}">${role}</span> ${escapeHtml(r.player_name)}: ordered <strong>${rd.order}</strong>${orderNote(rd)}</div>
                <div class="overview-role-stats">${stats}</div>
                ${rd.controller === 'ai' && rd.reasoning ? `<div class="overview-reasoning">${escapeHtml(rd.reasoning)}</div>` : ''}
            </div>`;
        }
        html += '</div></div>';
    }
    return html;
}

function toggleOverviewRound(rid) {
    const body = document.getElementById(`overview-rbody-${rid}`);
    const tog = document.getElementById(`overview-rtog-${rid}`);
    if (!body) return;
    const open = body.style.display !== 'none';
    body.style.display = open ? 'none' : '';
    if (tog) tog.textContent = open ? '▸' : '▾';
}
