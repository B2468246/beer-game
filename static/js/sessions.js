// Instructor: sessions list, context menu and finished-session overview.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Professor: sessions browser ────────────────────────
async function showSessionsScreen() {
    showScreen('screen-prof-sessions');
    await refreshSessionsList();
}

// Leave the currently-opened session and return to the sessions list.
// The session itself stays on the server — this is only a UI navigation.
async function backToSessions() {
    try { if (APP.ws) { APP.ws.close(); } } catch (e) {}
    APP.ws = null;
    APP.sessionId = null;
    await showSessionsScreen();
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
                    <span>Round ${s.current_round}/${s.total_rounds}</span>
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
    let s = await fetchState();
    if (s.status === 401 || s.status === 429) { signOut(s.error); return; }
    if (s.status === 403 || s.status === 404) { handleSessionGone(); return; }
    if (s.error) { alert(s.error); return; }
    // Self-hosting: a key entered at sign-in also serves sessions created before it.
    if (!s.ai.available && APP.uiKey) {
        const r = await api('/api/api-key', { api_key: APP.uiKey });
        if (r.error) alert(r.error);
        else s = await fetchState();
    }
    APP.ai = s.ai;
    renderAiUsage(s.ai_usage);
    connectWS();
    if (s.phase === 'finished') {
        renderSessionOverview(s);
        showScreen('screen-prof-overview');
    } else if (s.phase === 'lobby') {
        initLobbyFromState(s);
        initLobby();
        showScreen('screen-lobby');
    } else if (s.phase === 'designing') {
        initDesigningFromState(s);
        showScreen('screen-prof-designing');
    } else if (s.phase === 'playing') {
        initPlayingFromState(s);
        showScreen('screen-prof-playing');
    }
}

function backToSessionsList() {
    APP.sessionId = null;
    try { if (APP.ws) APP.ws.close(); } catch (e) {}
    APP.ws = null;
    showSessionsScreen();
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

// ── Finished-session overview ──────────────────────────
function renderSessionOverview(s) {
    document.getElementById('overviewTitle').textContent =
        `Session Overview — Round ${s.current_round}/${s.total_rounds}`;
    const body = document.getElementById('overviewBody');
    const teams = (s.teams_summary || []).slice().sort((a,b) => teamScore(a) - teamScore(b));
    if (!teams.length) { body.innerHTML = '<p class="text-muted">This session has no completed rounds yet.</p>'; return; }
    body.innerHTML = teams.map((team, i) => {
        const rankClass = i === 0 ? 'gold' : i === 1 ? 'silver' : i === 2 ? 'bronze' : 'other';
        const roleSummary = team.roles.map(r =>
            `<span class="role-badge ${r.role}">${r.role}</span> ${escapeHtml(r.player_name)} <span class="text-muted">(${roleScore(r).toFixed(2)})</span>`
        ).join(' · ');
        return `<div class="overview-team">
            <div class="overview-team-head" onclick="toggleOverviewTeam('${team.id}')">
                <div class="lb-rank ${rankClass}">${i+1}</div>
                <div class="overview-team-info">
                    <div class="team-name">${escapeHtml(team.name)}</div>
                    <div class="team-members">${roleSummary}</div>
                </div>
                <div class="lb-cost">${teamScore(team).toFixed(2)}<span class="unit">EUR</span></div>
                <span class="overview-toggle" id="overview-toggle-${team.id}">▸</span>
            </div>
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
    const ROLES_ORDER = ['Retailer', 'Wholesaler', 'Distributor', 'Manufacturer'];
    const maxRound = Math.max(...team.roles.map(r => (r.rounds || []).length), 0);
    if (!maxRound) return '<p class="text-muted">No round data.</p>';
    let html = '';
    for (let i = 0; i < maxRound; i++) {
        const rid = `${team.id}-round-${i+1}`;
        html += `<div class="overview-round">
            <div class="overview-round-head" onclick="toggleOverviewRound('${rid}')">
                <strong>Round ${i+1}</strong>
                <span class="overview-toggle" id="overview-rtog-${rid}">▸</span>
            </div>
            <div class="overview-round-body" id="overview-rbody-${rid}" style="display:none">`;
        for (const roleName of ROLES_ORDER) {
            const r = team.roles.find(x => x.role === roleName);
            if (!r) continue;
            const rd = (r.rounds || [])[i];
            if (!rd) continue;
            html += `<div class="overview-role-row">
                <div class="overview-role-head"><span class="role-badge ${roleName}">${roleName}</span> ${escapeHtml(r.player_name)} — ordered <strong>${rd.order}</strong>${rd.ai_fallback ? ' <span class="fallback-badge">AI fallback</span>' : ''}</div>
                <div class="overview-role-stats">Demand ${rd.demand} · Stock ${rd.inventory} · Backlog ${rd.backlog} · Pipeline ${rd.pipeline} · Cost ${rd.cost.toFixed(2)} EUR</div>
                ${rd.reasoning ? `<div class="overview-reasoning">${escapeHtml(rd.reasoning)}</div>` : ''}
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
