// Student: joining, design screen, order input, own role data and results.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Student: Join ──────────────────────────────────────
function updateJoinInfo(info) {
    const jc = document.getElementById('joinPlayerCount');
    if (jc) jc.textContent = info.joinable ? `${info.player_count} player${info.player_count !== 1 ? 's' : ''} joined`
        : 'This game has already started or is full. Ask your instructor.';
}

// Joining returns a player secret that this browser keeps; with it the student gets
// their seat back after a reload, and nobody else can act in their name.
async function joinGame() {
    if (!APP.sessionId) {
        alert('No session in this link. Ask your instructor for a fresh join link.');
        return;
    }
    const name = document.getElementById('playerNameInput').value.trim();
    if (!name) return;
    const body = { name };
    const known = loadPlayerIdentity(APP.sessionId);
    if (known) body.player_secret = known.secret;
    const result = await api('/api/join', body);
    if (result.error) { alert(result.error); return; }
    usePlayerIdentity(APP.sessionId,
                      { player_id: result.player_id, name: result.name, secret: result.player_secret });
    connectWS();
    const s = await fetchState();
    if (s.error) { alert(s.error); return; }
    handleReconnect(s);
}

function updateGamesRemaining(player, s) {
    const el = document.getElementById('gamesRemainingInfo');
    if (el && player) el.textContent = `${player.games_remaining} of ${s.settings.total_games} games left in this session.`;
}

// After a reconnect or a phase change: show the session as the server has it now.
async function resyncStudent() {
    if (!APP.sessionId || !APP.playerSecret) return;
    const s = await fetchState();
    if (s.status === 404) { handleSessionGone(); return; }
    if (s.status === 401) { handleSocketRefused(); return; }
    if (s.error) return;   // the next reconnect tries again
    handleReconnect(s);
}

// Show the screen for the session's phase, filled from /api/state.
function handleReconnect(s) {
    const player = s.players[APP.playerId];
    APP.roles = player.roles || [];
    if (!APP.roles.includes(APP.activeRole)) APP.activeRole = APP.roles[0] || null;
    APP.totalRounds = s.total_rounds;
    APP.guide = s.guide;
    if (s.settings && s.settings.play_mode) APP.playMode = s.settings.play_mode;
    const team = s.teams.find(t => t.members.some(m => m.id === APP.playerId));
    APP.teamId = team ? team.id : null;
    APP.teamName = team ? team.name : '';

    document.getElementById('welcomeName').textContent = APP.playerName;
    updateGamesRemaining(player, s);
    updatePlayerList(null, s.progress.players);
    document.querySelectorAll('.multi-role-note').forEach(el => { el.textContent = multiRoleNote(APP.roles); });
    document.getElementById('aiPartnerNote').textContent = aiPartnerNote(team);
    if (s.phase !== 'finished') document.getElementById('gameOverPeekModal').style.display = 'none';

    // Without a design step (human modes) the design phase lasts only a moment.
    if (s.phase === 'lobby' || (s.phase === 'designing' && APP.playMode !== 'ai')) {
        showPhaseScreen('screen-student-waiting');
    }
    else if (s.phase === 'designing') {
        if (player.locked_in) {
            showPhaseScreen('screen-student-locked');
            initDesigningFromState(s);
        } else if (team) {
            buildDesignScreen(team, player.custom_prompts || {});
            showPhaseScreen('screen-student-design');
        }
    }
    else if (s.phase === 'playing') {
        showPhaseScreen('screen-student-playing');
        initStudentPlayingFromState(s);
        if (s.open_orders && s.open_orders.length) {
            renderOrderForms(s.open_orders, s.open_orders[0].view.week);
        } else {
            closeOrderForms();
        }
        renderPause(s.paused);
    }
    else if (s.phase === 'finished') {
        renderStudentResultScreen({ teams: s.teams_summary, standings: s.standings,
                                    prizes: s.prizes, game_num: s.game_num }, s);
        showPhaseScreen('screen-student-results');
    }
}

// Screens where a student needs the rules: the guide comes first, once per session and mode.
const GUIDED_SCREENS = new Set(['screen-student-design', 'screen-student-playing']);

// While the guide is open, the screen behind it is only updated; closing the guide
// shows the current one.
function showPhaseScreen(id) {
    if (guideOpen()) { guideReturnScreen = id; return; }
    if (GUIDED_SCREENS.has(id) && !guideSeen()) { openGuide(id); return; }
    showScreen(id);
}

// A player with more than one role is told why (small team or the only player).
function multiRoleNote(roles) {
    if (roles.length === ROLES.length) {
        return 'You play all four roles because you are the only player. In class, each role ' +
            'is played by a different person who sees only their own stage.';
    }
    if (roles.length > 1) {
        return `Your team has fewer than four players, so you play neighboring roles: ${theRoles(roles)}.`;
    }
    return '';
}

// Humans + AI agents: which teammates are AI agents. The server sends who plays each
// seat only if the instructor tells players (otherwise players see role names only).
function aiPartnerNote(team) {
    if (APP.playMode !== 'mixed' || !team || !team.controllers) return '';
    const aiRoles = ROLES.filter(role => team.controllers[role] === 'ai');
    if (!aiRoles.length) return '';
    return `In your team, AI agents play ${theRoles(aiRoles)}.`;
}

// ── Student: a game begins ─────────────────────────────
function handleStudentGameBegin() {
    closeOrderForms();
    resyncStudent();
}

// The design screen: one instructions box per role, filled with the instructions the
// player locked in last time. A resync while the player is typing keeps the text.
function buildDesignScreen(team, saved) {
    const typing = document.getElementById('screen-student-design').classList.contains('active');
    const typed = {};
    if (typing) {
        document.querySelectorAll('.strategy-textarea').forEach(t => { typed[t.dataset.role] = t.value; });
    }
    const teammates = team.members.map(m => {
        return `<div class="mt-4">${roleBadges(m.roles || [])} ${escapeHtml(m.name)}${m.id === APP.playerId ? ' (you)' : ''}</div>`;
    }).join('');
    document.getElementById('studentTeamInfo').innerHTML =
        `<h2>${escapeHtml(team.name)}</h2><div class="text-sm">${teammates}</div>`;

    const pickers = document.getElementById('strategyPickers');
    pickers.innerHTML = APP.roles.map(role => `
        <div class="mb-20">
            <h3><label for="custom-prompt-${role}"><span class="role-badge ${role}">${role}</span> Instructions for your agent</label></h3>
            <p class="hint mt-4 mb-8">Tell your AI agent how to decide its order each week. If you leave this empty, the agent simply aims for the lowest total cost of the team.</p>
            <textarea id="custom-prompt-${role}" data-role="${role}" class="strategy-textarea" maxlength="${APP.config.limits.max_prompt_chars}" placeholder="How should your agent decide its order each week?"></textarea>
        </div>`).join('');
    for (const role of APP.roles) {
        document.getElementById(`custom-prompt-${role}`).value = typed[role] ?? saved[role] ?? '';
    }
}

async function lockIn() {
    const custom_prompts = {};
    for (const role of APP.roles) {
        custom_prompts[role] = document.getElementById(`custom-prompt-${role}`).value.trim();
    }
    const empty = APP.roles.filter(role => !custom_prompts[role]);
    const agents = empty.length === 1 ? 'That agent aims' : 'Those agents aim';
    if (empty.length && !confirm(`The instructions for ${theRoles(empty)} are empty. ` +
                                 `${agents} for the lowest total cost of the team. Lock in anyway?`)) {
        return;
    }
    const result = await api('/api/lock-in', { custom_prompts });
    if (result.error) { alert(result.error); return; }
    // Reset Ready button on entry to locked screen
    const rb = document.getElementById('readyBtn');
    const rh = document.getElementById('readyHint');
    if (rb) { rb.style.display = ''; rb.disabled = false; }
    if (rh) { rh.style.display = 'none'; }
    showScreen('screen-student-locked');
    updateLockInProgress(result.locked, result.total);
    updateReadyProgress(0, result.total);
}

// ── Student: Playing ───────────────────────────────────
function initStudentPlayingFromState(s) {
    updatePlayHeader(s.current_round);
    if (s.rounds_data && APP.teamId && s.rounds_data[APP.teamId]) {
        renderStudentRoleData(s.rounds_data[APP.teamId], s.current_round, s.teams_summary);
    }
}

// ── Human seats: the order form ──────────────────────
// One form per seat this student plays. The figures are the server's seat view, the
// same numbers an AI agent in that seat is told. The order box starts empty.
function handleOrderRequest(msg) {
    renderOrderForms(msg.requests || [], msg.round);
}

function renderOrderForms(requests, week) {
    if (!requests.length) return;
    const panel = document.getElementById('humanOrderPanel');
    const forms = document.getElementById('humanOrderForms');
    const submitBtn = document.getElementById('humanOrderSubmitBtn');
    const waiting = document.getElementById('humanOrderWaiting');

    // A resync while the player is typing keeps what they typed.
    const typed = {};
    if (APP.openWeek === week) {
        forms.querySelectorAll('.human-order-input').forEach(i => { typed[i.dataset.role] = i.value; });
    }
    APP.openWeek = week;
    APP.openViews = {};
    APP.submittedOrders = {};
    requests.forEach(r => {
        APP.openViews[r.role] = r.view;
        if (r.submitted != null) APP.submittedOrders[r.role] = r.submitted;
    });
    document.getElementById('humanOrderTitle').textContent = `${weekLabel(week, APP.totalRounds)}: place your order`;
    forms.className = requests.length > 1 ? 'order-forms multi' : 'order-forms';
    forms.innerHTML = requests.map(r => orderFormHtml(r, typed[r.role])).join('');

    const allSubmitted = requests.every(r => r.submitted != null);
    submitBtn.style.display = allSubmitted ? 'none' : '';
    waiting.style.display = allSubmitted ? '' : 'none';
    forms.querySelectorAll('.human-order-input').forEach(i => { i.disabled = allSubmitted; });
    panel.style.display = '';
    updatePlayHeader(week);
    // The form replaces the "week in progress" note while the player has to decide.
    const note = document.getElementById('roundProcessingNote');
    if (note) note.style.display = 'none';
    refreshBoard();

    if (!allSubmitted) {
        const first = forms.querySelector('.human-order-input');
        if (first) first.focus({ preventScroll: true });
    }
}

function orderFormHtml(r, typed) {
    const figures = seatFields(r.role).map(([key, label, help]) => `
        <div class="figure" title="${escapeHtml(help)}">
            <div class="figure-label">${label}</div>
            <div class="figure-value">${seatValue(key, r.view)}</div>
        </div>`).join('');
    const last = r.last_order != null ? `Last week you ordered ${r.last_order}.` : 'This is your first order.';
    const maxOrder = APP.config.limits.max_order;
    const inputId = `human-order-${r.role}`;
    return `<div class="order-form">
        <div class="order-form-head"><span class="role-badge ${r.role}">${r.role}</span></div>
        <div class="figures">${figures}</div>
        <div class="order-entry">
            <label for="${inputId}">${r.role === 'Factory' ? 'Units to brew' : 'Units to order'}<span class="visually-hidden"> as ${r.role}</span></label>
            <input type="number" id="${inputId}" class="human-order-input" data-role="${r.role}"
                   inputmode="numeric" min="0" max="${maxOrder}" step="1" aria-describedby="${inputId}-hint"
                   value="${r.submitted != null ? r.submitted : escapeHtml(typed || '')}"
                   onkeydown="if(event.key==='Enter')submitHumanOrders()">
            <span class="hint" id="${inputId}-hint">${last} A whole number from 0 to ${maxOrder}.</span>
        </div>
    </div>`;
}

// An order this many times the incoming order (and at least LARGE_ORDER_MIN) is
// confirmed first, to catch typing mistakes such as 80 for 8.
const LARGE_ORDER_FACTOR = 5;
const LARGE_ORDER_MIN = 20;

async function submitHumanOrders() {
    const inputs = [...document.querySelectorAll('.human-order-input')];
    const submitBtn = document.getElementById('humanOrderSubmitBtn');
    const waiting = document.getElementById('humanOrderWaiting');
    const maxOrder = APP.config.limits.max_order;

    if (inputs.some(i => i.value.trim() === '')) {
        alert(inputs.length > 1 ? 'Enter an order for each of your roles.' : 'Enter your order.');
        return;
    }
    const orders = inputs.map(i => ({ role: i.dataset.role, order: Number(i.value) }));
    if (orders.some(o => !Number.isInteger(o.order) || o.order < 0 || o.order > maxOrder)) {
        alert(`Each order must be a whole number from 0 to ${maxOrder}.`);
        return;
    }
    const large = orders.filter(o => {
        const incoming = APP.openViews[o.role] ? APP.openViews[o.role].incoming_order : 0;
        return o.order >= Math.max(LARGE_ORDER_MIN, LARGE_ORDER_FACTOR * incoming);
    });
    if (large.length && !confirm(large.map(o => `${o.role}: ${o.order} units`).join('\n') +
                                 '\n\nThis is a large order. Place it?')) {
        return;
    }
    submitBtn.style.display = 'none';
    for (const o of orders) {
        const r = await api('/api/submit-order', { role: o.role, round: APP.openWeek, order: o.order });
        if (r.error) { alert(r.error); submitBtn.style.display = ''; return; }
        APP.submittedOrders[o.role] = o.order;
    }
    inputs.forEach(i => i.disabled = true);
    waiting.style.display = '';
    refreshBoard();
}

// How many orders of the open week are in. The server leaves the counts out while the
// other seats of the team are hidden (they would tell how many students play).
function handleOrderSubmitted(msg) {
    const progress = document.getElementById('humanOrderProgress');
    if (!progress) return;
    progress.textContent = msg.orders_expected == null ? ''
        : `(${msg.orders_received} of ${msg.orders_expected} orders in)`;
}

// The week is over (or the game was ended): the form closes, and the board and the
// header go back to the last week played.
function closeOrderForms() {
    const panel = document.getElementById('humanOrderPanel');
    if (panel) panel.style.display = 'none';
    const progress = document.getElementById('humanOrderProgress');
    if (progress) progress.textContent = '';
    APP.openWeek = null;
    APP.openViews = {};
    APP.submittedOrders = {};
    refreshBoard();
    if (document.getElementById('playWeek')) updatePlayHeader(boardWeek());
}

function updateStudentPlaying(msg) {
    const team = msg.teams.find(t => t.id === APP.teamId);
    if (!team) return;
    const data = {};
    for (const r of team.roles) data[r.role] = r.rounds || [];
    renderStudentRoleData(data, msg.round, msg.teams);
}

// The line above the order form: the own role(s), the team and the week.
function updatePlayHeader(week) {
    const roles = document.getElementById('playRoles');
    roles.innerHTML = roleBadges(APP.roles);
    document.getElementById('playTeam').textContent = APP.teamName;
    document.getElementById('playWeek').textContent = week ? weekLabel(week, APP.totalRounds) : '';
}

// The weekly history of the active role: the numbers decided on, the order, the week's cost.
function renderStudentRoleData(roleData, round, teamsSummary) {
    const role = APP.activeRole;
    if (!role || !roleData[role]) return;

    if (APP.roles.length > 1) {
        const tabsEl = document.getElementById('roleTabs');
        tabsEl.style.display = 'flex';
        tabsEl.innerHTML = APP.roles.map(r =>
            `<button class="tab" role="tab" aria-selected="${r === APP.activeRole}" onclick="switchRole('${r}')">${r}</button>`
        ).join('');
    }

    renderGameBoard(roleData, round, teamsSummary);
    requestAnimationFrame(() => renderCharts(roleData, role));
    updatePlayHeader(APP.openWeek || round);

    const fields = seatFields(role);
    const showReasoning = APP.playMode === 'ai';   // the own seats are AI agents
    document.getElementById('roundTableHead').innerHTML = `<tr><th>Week</th>` +
        fields.map(([, label, help]) => `<th title="${escapeHtml(help)}">${label}</th>`).join('') +
        `<th>Order</th><th>Week cost</th>${showReasoning ? '<th>Reasoning</th>' : ''}</tr>`;
    const rounds = roleData[role] || [];
    document.getElementById('roundTableBody').innerHTML = rounds.map(r => {
        const view = recordView(r);
        const cells = fields.map(([key]) =>
            `<td class="${key === 'backlog' && r.backlog > 0 ? 'backlog-cell' : ''}">${seatValue(key, view)}</td>`
        ).join('');
        return `<tr><td>${r.round}</td>${cells}
            <td class="order-cell">${r.order}${orderNote(r)}</td>
            <td class="cost-cell">${money(r.cost)}</td>
            ${showReasoning ? `<td>${reasoningCell(r)}</td>` : ''}</tr>`;
    }).join('');
}

// Orders nobody chose: fixed warm-up orders, automatic orders for a player who did not
// order in time, and AI fallbacks.
function orderNote(r) {
    if (r.controller === 'warm_up') return ' <span class="text-muted text-xs">(warm-up)</span>';
    if (r.auto_order) return ' <span class="auto-badge" title="No order was placed in time, so the last order was repeated">auto</span>';
    if (r.ai_fallback) return ' <span class="fallback-badge" title="No AI decision this week: the order was the incoming order">fallback</span>';
    return '';
}

function reasoningCell(r) {
    if (!r.reasoning) return '';
    return `<button class="link-button" aria-expanded="false" onclick="this.textContent = toggleNext(this) ? 'Hide' : 'Show'">Show</button>
        <div class="reasoning-box" hidden>${escapeHtml(r.reasoning)}</div>`;
}

function switchRole(role) {
    APP.activeRole = role;
    fetchState().then(s => {
        if (s.rounds_data && APP.teamId) {
            renderStudentRoleData(s.rounds_data[APP.teamId], s.current_round, s.teams_summary);
        }
    });
}

// ── Student: Results ───────────────────────────────────
// This game's ranking of teams by total cost, with the student's own team marked.
function renderStudentResults(teams, gameNum) {
    const sorted = [...teams].sort((a, b) => a.total_cost - b.total_cost);
    const ranks = rankNumbers(sorted.map(t => t.total_cost));
    const myTeam = sorted.find(t => t.id === APP.teamId);
    const rank = myTeam ? ranks[sorted.indexOf(myTeam)] : null;
    document.getElementById('studentFinalRank').innerHTML = myTeam ? `
        <div class="rank-big">Rank ${rank} of ${sorted.length}</div>
        <p class="lead">${escapeHtml(myTeam.name)}: team cost ${money(myTeam.total_cost)}</p>` : '';
    document.getElementById('studentLeaderboardNote').textContent = `(game ${gameNum})`;
    document.getElementById('studentLeaderboard').innerHTML = sorted.map((team, i) => {
        const isMe = team.id === APP.teamId;
        return `<div class="leaderboard-item${isMe ? ' is-me' : ''}">
            <div class="lb-rank ${rankClass(ranks[i] - 1)}">${ranks[i]}</div>
            <div class="lb-info"><div class="team-name">${escapeHtml(team.name)}${isMe ? ' (your team)' : ''}</div></div>
            <div class="lb-cost">${money(team.total_cost)}</div>
        </div>`;
    }).join('');
}
