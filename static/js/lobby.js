// Lobby, settings, starting a game and design-phase progress.
// Classic script: functions are global so inline onclick handlers can call them.

function initLobby() {
    if (!APP.sessionId) return;
    const url = `${location.origin}/?join=true&s=${encodeURIComponent(APP.sessionId)}`;
    document.getElementById('joinUrl').textContent = url;
}

function initLobbyFromState(s) {
    initLobby();
    applySettings(s.settings);
    const players = {};
    for (const [pid, p] of Object.entries(s.players)) players[pid] = { name: p.name };
    updatePlayerList(players, Object.keys(players).length);
    renderTeamPlan(s.team_plan);
}

// Instructor: the teams a start would form now (sizes and what that means).
function renderTeamPlan(plan) {
    const el = document.getElementById('teamPlanNote');
    if (el && plan) el.textContent = plan.note;
}

// Show the server's settings in the lobby form.
function applySettings(settings) {
    for (const [k, v] of Object.entries(settings)) {
        const el = document.getElementById(`set-${k}`);
        if (!el) continue;
        if (el.type === 'checkbox') el.checked = v;
        else el.value = v;
    }
    showDemandOptions(settings.demand_type);
    setPlayMode(settings.play_mode, true);
}

function copyJoinLink() {
    const url = document.getElementById('joinUrl').textContent;
    navigator.clipboard.writeText(url);
}

// Instructor: the names in the lobby. Students only get the count.
function updatePlayerList(players, count) {
    const list = document.getElementById('playerList');
    const countEl = document.getElementById('playerCountLobby');
    const emptyMsg = document.getElementById('noPlayersMsg');
    if (countEl) countEl.textContent = `(${count})`;
    if (emptyMsg) emptyMsg.style.display = count > 0 ? 'none' : 'block';

    if (list && players) {
        list.innerHTML = '';
        for (const p of Object.values(players)) {
            const chip = document.createElement('div');
            chip.className = 'player-chip';
            chip.textContent = p.name;
            list.appendChild(chip);
        }
    }

    // Student waiting screen
    const wc = document.getElementById('waitingPlayerCount');
    if (wc) wc.textContent = count;
    const jc = document.getElementById('joinPlayerCount');
    if (jc) jc.textContent = `${count} player${count !== 1 ? 's' : ''} joined`;
}

// ── Settings ───────────────────────────────────────────
// Without a usable API key the AI mode is greyed out with the server's reason.
function setPlayMode(mode, fromServer) {
    const aiAvailable = !APP.ai || APP.ai.available;
    if (mode === 'ai' && !aiAvailable && !fromServer) return;
    APP.playMode = mode;
    const aiBtn = document.getElementById('mode-ai');
    const humanBtn = document.getElementById('mode-human');
    const hint = document.getElementById('playModeHint');
    if (aiBtn) {
        aiBtn.className = mode === 'ai' ? 'btn btn-primary' : 'btn btn-outline';
        aiBtn.disabled = !aiAvailable;
    }
    if (humanBtn) humanBtn.className = mode === 'human' ? 'btn btn-primary' : 'btn btn-outline';
    if (hint) {
        hint.textContent = !aiAvailable ? APP.ai.reason
            : mode === 'ai' ? 'Students write instructions for AI agents; the agents place every order.'
            : 'Students place every order themselves, week by week.';
    }
    if (!fromServer) updateSetting('play_mode', mode);
}

// The server checks every value; a refused one is reset to the server's setting.
const WHOLE_NUMBER_SETTINGS = ['rounds', 'total_games', 'warm_up_weeks', 'lead_time', 'initial_inventory',
    'initial_pipeline', 'step_demand_before', 'step_demand_after', 'step_round', 'demand_seed'];
const NUMBER_SETTINGS = ['holding_cost', 'backlog_cost', 'demand_mean', 'demand_std'];

async function updateSetting(key, value) {
    const v = WHOLE_NUMBER_SETTINGS.includes(key) ? parseInt(value, 10)
        : NUMBER_SETTINGS.includes(key) ? parseFloat(value) : value;
    const r = await api('/api/settings', { [key]: v });
    if (r.error) {
        alert(r.error);
        const s = await fetchState();
        if (!s.error) applySettings(s.settings);
    }
}

function showDemandOptions(val) {
    document.getElementById('set-demand_type').value = val;
    document.getElementById('demand-step-opts').style.display = val === 'step' ? '' : 'none';
    document.getElementById('demand-normal-opts').style.display = val === 'normal' ? '' : 'none';
}

function updateDemandType(val) {
    showDemandOptions(val);
    updateSetting('demand_type', val);
}

// ── Professor: Start / Begin ───────────────────────────
async function startGame() {
    const result = await api('/api/start', {});
    if (result.error) { alert(result.error); return; }
}

function initDesigningFromState(s) {
    renderTeamsOverview(s.teams);
    const { locked_in: locked, ready, players: total } = s.progress;
    updateLockInProgress(locked, total);
    updateReadyProgress(ready, total);
    // A student who pressed Ready sees the waiting hint instead of the button.
    if (APP.isStudent) {
        const ready = !!s.players[APP.playerId].ready_to_start;
        const btn = document.getElementById('readyBtn');
        btn.style.display = ready ? 'none' : '';
        btn.disabled = false;
        document.getElementById('readyHint').style.display = ready ? '' : 'none';
    }
}

function renderTeamsOverview(teams) {
    const container = document.getElementById('teamsOverview');
    container.innerHTML = teams.map(team => {
        const members = team.members.map(m =>
            `<span class="role-badge ${m.roles[0]}">${m.roles.join(', ')}</span> ${escapeHtml(m.name)}`
        ).join('<br>');
        return `<div class="card" style="box-shadow:none;border:1px solid var(--border);padding:16px;margin-bottom:8px">
            <strong>${escapeHtml(team.name)}</strong><br><div class="text-sm mt-8">${members}</div>
        </div>`;
    }).join('');
}

function updateLockInProgress(locked, total) {
    APP.lockedIn = { locked, total };
    document.getElementById('lockInProgress').textContent = `Agents locked in: ${locked} / ${total}`;
    document.getElementById('lockInBar').style.width = total > 0 ? `${(locked/total)*100}%` : '0%';

    const lw = document.getElementById('lockWaitProgress');
    if (lw) lw.textContent = `${locked} / ${total} locked in`;
}

function updateReadyProgress(ready, total) {
    const rp = document.getElementById('readyProgress');
    if (rp) rp.textContent = `${ready} / ${total} ready`;
    const prp = document.getElementById('profReadyProgress');
    if (prp) prp.textContent = `Ready to start: ${ready} / ${total}`;
}

async function unlockStrategies() {
    const r = await api('/api/unlock', {});
    if (r.error) { alert(r.error); return; }
    showScreen('screen-student-design');
}

async function pressReady() {
    const btn = document.getElementById('readyBtn');
    const hint = document.getElementById('readyHint');
    if (btn) btn.disabled = true;
    const r = await api('/api/ready', {});
    if (r.error) {
        if (btn) btn.disabled = false;
        alert(r.error);
        return;
    }
    if (btn) { btn.style.display = 'none'; }
    if (hint) { hint.style.display = ''; }
    updateReadyProgress(r.ready, r.total);
}

// The instructor may begin before everyone has locked in (one absent student must not
// hold up the class).
async function beginGame() {
    const { locked, total } = APP.lockedIn || { locked: 0, total: 0 };
    if (locked < total) {
        const missing = total - locked;
        const ok = confirm(`${missing} player${missing === 1 ? ' has' : 's have'} not locked in. ` +
            'Their agents play with the instructions they locked in last time, or with the default ' +
            'goal (lowest total cost of the team). Begin now?');
        if (!ok) return;
    }
    const r = await api('/api/begin', {});
    if (r.error) alert(r.error);
}
