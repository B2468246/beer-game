// Student: joining, design screen, order input, own role data and results.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Student: Join ──────────────────────────────────────
async function joinGame() {
    if (!APP.sessionId) {
        alert('No session in this link. Ask your professor for a fresh join link.');
        return;
    }
    const name = document.getElementById('playerNameInput').value.trim();
    if (!name) return;
    const result = await api('/api/join', { name });
    if (result.error) { alert(result.error); return; }
    APP.playerId = result.player_id;
    APP.playerName = name;
    localStorage.setItem('beer_player_id', APP.playerId);
    localStorage.setItem('beer_player_name', APP.playerName);
    document.getElementById('welcomeName').textContent = name;
    // Fetch fresh state so we can show games_remaining
    try {
        const s = await (await fetch('/api/state')).json();
        const player = s.players && s.players[APP.playerId];
        if (player) updateGamesRemaining(player, s);
    } catch (e) {}
    showScreen('screen-student-waiting');
}

function updateGamesRemaining(player, s) {
    const el = document.getElementById('gamesRemainingInfo');
    if (!el || !player) return;
    const max = (s.settings && (s.settings.total_games ?? s.settings.max_games_per_player)) || 0;
    const played = player.games_played || 0;
    const remaining = player.games_remaining != null ? player.games_remaining : Math.max(0, max - played);
    if (max > 0) {
        el.textContent = `Games remaining: ${remaining} of ${max}`;
    }
}

function handleReconnect(s) {
    const player = s.players[APP.playerId];
    APP.roles = player.roles || [];
    APP.activeRole = APP.roles[0] || null;
    if (s.settings && s.settings.play_mode) APP.playMode = s.settings.play_mode;
    // Find team
    for (const t of s.teams) {
        if (t.members.some(m => (m.id || m) === APP.playerId)) {
            APP.teamId = t.id;
            break;
        }
    }

    document.getElementById('welcomeName').textContent = APP.playerName;
    updateGamesRemaining(player, s);
    // Update waiting-screen player count + start button
    if (s.players) {
        const plist = {};
        for (const [pid, p] of Object.entries(s.players)) plist[pid] = { name: p.name };
        updatePlayerList(plist, Object.keys(plist).length);
    }

    if (s.phase === 'lobby') showScreen('screen-student-waiting');
    else if (s.phase === 'designing') {
        if (player.locked_in) {
            showScreen('screen-student-locked');
            initDesigningFromState(s);
        } else { buildStudentDesignScreen(s); showScreen('screen-student-design'); }
    }
    else if (s.phase === 'playing') {
        initStudentPlayingFromState(s);
        renderPause(s.paused);
        showScreen('screen-student-playing');
    }
    else if (s.phase === 'finished') showScreen('screen-student-results');
}

// ── Student: Game Started ──────────────────────────────
function handleStudentGameStarted(msg) {
    // Find this player's team and roles
    for (const team of msg.teams) {
        for (const member of team.members) {
            if ((member.id || member) === APP.playerId) {
                APP.teamId = team.id;
                APP.roles = member.roles;
                APP.activeRole = APP.roles[0];
                if (APP.playMode === 'human') {
                    // Human mode: skip design — guide shown on game_begin
                    return;
                }
                // AI mode: show guide first, then design screen
                showGuide('ai', 'screen-student-design', () => {
                    buildDesignScreenFromTeam(team, msg.teams);
                });
                return;
            }
        }
    }
}

function buildStudentDesignScreen(s) {
    for (const team of s.teams) {
        if (team.members.some(m => (m.id || m) === APP.playerId)) {
            APP.teamId = team.id;
            buildDesignScreenFromTeam(team, s.teams);
            return;
        }
    }
}

function buildDesignScreenFromTeam(team, allTeams) {
    // Team info
    const infoDiv = document.getElementById('studentTeamInfo');
    const teammates = team.members.map(m => {
        const roles = m.roles || [];
        return `<span class="role-badge ${roles[0]}">${roles.join(', ')}</span> ${m.name}${m.id === APP.playerId ? ' (you)' : ''}`;
    }).join('<br>');
    infoDiv.innerHTML = `<h2>${team.name}</h2><div class="text-sm mt-8">${teammates}</div>`;

    // Strategy pickers — free-text prompt per role
    const pickers = document.getElementById('strategyPickers');
    pickers.innerHTML = '';
    for (const role of APP.roles) {
        pickers.innerHTML += `
        <div class="mb-20">
            <h3><span class="role-badge ${role}">${role}</span> — Design Your Agent</h3>
            <p class="hint mt-4 mb-8">Write instructions that tell your AI agent how to decide order quantities each round.</p>
            <textarea id="custom-prompt-${role}" class="strategy-textarea" placeholder="e.g. Order exactly what was demanded. / Keep a safety stock of 5 units above expected demand. / Be conservative for the first 4 rounds, then match the average of the last 3 demands plus 2 extra."></textarea>
        </div>`;
    }
}

async function lockIn() {
    const strategies = {};
    const custom_prompts = {};
    for (const role of APP.roles) {
        const prompt = document.getElementById(`custom-prompt-${role}`).value.trim();
        if (!prompt) { alert(`Please write a strategy for ${role}`); return; }
        strategies[role] = 'custom';
        custom_prompts[role] = prompt;
    }
    const result = await api('/api/lock-in', { player_id: APP.playerId, strategies, custom_prompts });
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
    if (s.rounds_data && APP.teamId && s.rounds_data[APP.teamId]) {
        for (const role of APP.roles) {
            const rounds = s.rounds_data[APP.teamId][role] || [];
            // render
        }
        renderStudentRoleData(s.rounds_data[APP.teamId], s.current_round, s.total_rounds, s.teams_summary);
    }
}

// ── Human Mode: Order Input ──────────────────────────
function handleOrderRequest(msg) {
    const panel = document.getElementById('humanOrderPanel');
    const title = document.getElementById('humanOrderTitle');
    const forms = document.getElementById('humanOrderForms');
    const submitBtn = document.getElementById('humanOrderSubmitBtn');
    const waiting = document.getElementById('humanOrderWaiting');

    title.textContent = `Round ${msg.round} / ${msg.total_rounds} — Place Your Orders`;

    // Find requests for this player
    const myRequests = (msg.requests || []).filter(r => r.player_id === APP.playerId);
    if (!myRequests.length) return;

    forms.style.display = 'grid';
    forms.style.gridTemplateColumns = myRequests.length > 1 ? 'repeat(auto-fit, minmax(220px, 1fr))' : '1fr';
    forms.style.gap = '12px';
    forms.innerHTML = myRequests.map(r => `
        <div class="card" style="background:var(--bg);padding:16px;margin:0">
            <div class="flex justify-between items-center mb-8">
                <span class="role-badge ${r.role}" style="font-size:15px">${r.role}</span>
                <span class="text-muted text-sm">${r.team_name}</span>
            </div>
            <div class="settings-grid" style="gap:8px;grid-template-columns:1fr 1fr 1fr">
                <div class="text-center">
                    <div class="text-muted text-xs">Demand</div>
                    <div style="font-size:22px;font-weight:800;color:#E67E22">${r.demand}</div>
                </div>
                <div class="text-center">
                    <div class="text-muted text-xs">Inventory</div>
                    <div style="font-size:22px;font-weight:800;color:${r.inventory > 0 ? '#27AE60' : '#95a5a6'}">${r.inventory}</div>
                </div>
                <div class="text-center">
                    <div class="text-muted text-xs">Backlog</div>
                    <div style="font-size:22px;font-weight:800;color:${r.backlog > 0 ? '#E74C3C' : '#95a5a6'}">${r.backlog}</div>
                </div>
            </div>
            <div class="flex items-center gap-8 mt-8" style="font-size:12px;color:var(--text-muted)">
                <span>Pipeline: ${r.pipeline}</span>
                <span>|</span>
                <span>Incoming: ${r.incoming_shipment}</span>
                <span>|</span>
                <span>Cost so far: ${r.cumulative_cost.toFixed(2)} EUR</span>
            </div>
            <div class="form-group mt-12" style="margin-bottom:0">
                <label style="font-weight:700">Your Order</label>
                <input type="number" id="human-order-${r.role}" class="human-order-input"
                       data-role="${r.role}" data-team="${r.team_id}"
                       value="${r.demand}" min="0" style="font-size:20px;text-align:center;font-weight:700"
                       onkeydown="if(event.key==='Enter')submitHumanOrders()">
            </div>
        </div>
    `).join('');

    submitBtn.style.display = '';
    waiting.style.display = 'none';
    panel.style.display = '';

    // Scroll the panel into view and focus first input
    setTimeout(() => {
        panel.scrollIntoView({ behavior: 'smooth', block: 'center' });
        const first = forms.querySelector('.human-order-input');
        if (first) first.focus();
    }, 100);
}

async function submitHumanOrders() {
    const inputs = document.querySelectorAll('.human-order-input');
    const submitBtn = document.getElementById('humanOrderSubmitBtn');
    const waiting = document.getElementById('humanOrderWaiting');

    submitBtn.style.display = 'none';

    for (const input of inputs) {
        const order = parseInt(input.value) || 0;
        const role = input.dataset.role;
        const teamId = input.dataset.team;
        await api('/api/submit-order', {
            player_id: APP.playerId,
            team_id: teamId,
            role: role,
            order: Math.max(0, order),
        });
    }

    // Disable inputs
    inputs.forEach(i => i.disabled = true);
    waiting.style.display = '';
}

function handleOrderSubmitted(msg) {
    const progress = document.getElementById('humanOrderProgress');
    if (progress) {
        progress.textContent = `(${msg.orders_received} / ${msg.orders_expected})`;
    }
    // If all orders are in, hide the panel (round_complete will follow)
    if (msg.orders_received >= msg.orders_expected) {
        setTimeout(() => {
            const p = document.getElementById('humanOrderPanel');
            if (p) p.style.display = 'none';
        }, 500);
    }
}

function updateStudentPlaying(msg) {
    // Find this player's team
    const team = msg.teams.find(t => t.id === APP.teamId);
    if (!team) return;

    updateStudentRoundProgress(msg.round, msg.total_rounds);

    // Build round data from team.roles
    const data = {};
    for (const r of team.roles) {
        data[r.role] = r.rounds || [];
    }
    renderStudentRoleData(data, msg.round, msg.total_rounds, msg.teams);
}

function updateStudentRoundProgress(round, total) {
    document.getElementById('studentRoundProgress').textContent = `Round ${round} / ${total}`;
    document.getElementById('studentRoundBar').style.width = `${(round/total)*100}%`;
}

function renderStudentRoleData(roleData, round, totalRounds, teamsSummary) {
    const role = APP.activeRole;
    if (!role || !roleData[role]) return;

    document.getElementById('studentRoleTitle').innerHTML =
        `<span class="role-badge ${role}">${role}</span> — ${APP.playerName}`;

    // Role tabs
    if (APP.roles.length > 1) {
        const tabsEl = document.getElementById('roleTabs');
        tabsEl.style.display = 'flex';
        tabsEl.innerHTML = APP.roles.map(r =>
            `<div class="tab ${r === APP.activeRole ? 'active' : ''}" onclick="switchRole('${r}')">${r}</div>`
        ).join('');
    }

    renderGameBoard(roleData, round, totalRounds, teamsSummary);

    // Charts
    requestAnimationFrame(() => renderCharts(roleData, role, totalRounds));

    // Update round progress
    updateStudentRoundProgress(round, totalRounds);

    // Round table
    const tbody = document.getElementById('roundTableBody');
    const rounds = roleData[role] || [];
    tbody.innerHTML = rounds.map(r => `<tr>
        <td>${r.round}</td>
        <td>${r.demand}</td>
        <td>${r.inventory}</td>
        <td class="${r.backlog > 0 ? 'backlog-cell' : ''}">${r.backlog}</td>
        <td>${r.pipeline}</td>
        <td class="order-cell">${r.order}</td>
        <td class="cost-cell">${r.cost.toFixed(2)}</td>
        <td><span class="reasoning-toggle" onclick="this.nextElementSibling.classList.toggle('open')">&#129302; AI</span>
            <div class="reasoning-box">${escapeHtml(r.reasoning || '')}</div></td>
    </tr>`).join('');

    // Team costs
    const tc = document.getElementById('teamCostsOverview');
    const myTeam = teamsSummary ? teamsSummary.find(t => t.id === APP.teamId) : null;
    if (myTeam) {
        tc.innerHTML = myTeam.roles.map(r =>
            `<div class="team-cost-row">
                <span><span class="role-badge ${r.role}">${r.role}</span> ${r.player_name}</span>
                <span class="cost-cell">${r.cost.toFixed(2)} EUR</span>
            </div>`
        ).join('') + `<div class="team-cost-total">
            <span>Total Team Cost</span><span class="value">${myTeam.total_cost.toFixed(2)} EUR</span>
        </div>`;
    }
}

function switchRole(role) {
    APP.activeRole = role;
    fetchState().then(s => {
        if (s.rounds_data && APP.teamId) {
            renderStudentRoleData(s.rounds_data[APP.teamId], s.current_round, s.total_rounds, s.teams_summary);
        }
    });
}

// ── Student: Results ───────────────────────────────────
function renderStudentResults(msg, leaderboardTeams, gameNum) {
    const teams = leaderboardTeams || msg.teams;
    const isMultiGame = (gameNum || 1) > 1;
    const myTeam = teams.find(t => t.id === APP.teamId);
    const rank = myTeam ? teams.indexOf(myTeam) + 1 : '?';
    const costLabel = isMultiGame ? 'cumulative' : 'total';
    document.getElementById('studentFinalRank').innerHTML = `
        <div class="counter">#${rank}</div>
        <p class="mt-8" style="font-size:18px">${myTeam ? myTeam.name : ''} — ${myTeam ? teamScore(myTeam).toFixed(2) : '?'} EUR ${isMultiGame ? '<span class="text-muted text-sm">(cumulative)</span>' : ''}</p>`;

    // Leaderboard note
    const note = document.getElementById('studentLeaderboardNote');
    if (note && isMultiGame) note.textContent = `(cumulative — ${gameNum} games)`;

    // Play-again button: show only if student still has games left
    fetchState().then(s => {
        const me = s && s.players && s.players[APP.playerId];
        const btn = document.getElementById('studentPlayAgainBtn');
        const hint = document.getElementById('studentPlayAgainHint');
        if (!btn || !me) return;
        const remaining = me.games_remaining != null ? me.games_remaining : 0;
        if (remaining > 0) {
            btn.style.display = '';
            if (hint) hint.textContent = `You have ${remaining} game${remaining !== 1 ? 's' : ''} left`;
        } else {
            btn.style.display = 'none';
            if (hint) hint.textContent = 'No games remaining';
        }
    }).catch(() => {});

    // Leaderboard (cumulative)
    const container = document.getElementById('studentLeaderboard');
    container.innerHTML = teams.map((team, i) => {
        const rankClass = i === 0 ? 'gold' : i === 1 ? 'silver' : i === 2 ? 'bronze' : 'other';
        const isMe = team.id === APP.teamId;
        return `<div class="leaderboard-item" style="${isMe ? 'background:#EBF5FB' : ''}">
            <div class="lb-rank ${rankClass}">${i+1}</div>
            <div class="lb-info">
                <div class="team-name">${team.name}${isMe ? ' (you)' : ''}</div>
            </div>
            <div class="lb-cost">${teamScore(team).toFixed(2)} EUR</div>
        </div>`;
    }).join('');
}
