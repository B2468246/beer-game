// Lobby, settings, starting a game and design-phase progress.
// Classic script: functions are global so inline onclick handlers can call them.

function initLobby() {
    if (!APP.sessionId) return;
    const url = `${location.origin}/?join=true&s=${encodeURIComponent(APP.sessionId)}`;
    document.getElementById('joinUrl').textContent = url;
}

function initLobbyFromState(s) {
    APP.sessionId = s.session_id;
    initLobby();
    // Restore settings
    for (const [k, v] of Object.entries(s.settings)) {
        const el = document.getElementById(`set-${k}`);
        if (el) el.value = v;
    }
    updateDemandType(s.settings.demand_type);
    if (s.settings.play_mode) setPlayMode(s.settings.play_mode, true);
    // Restore players
    if (s.players) {
        const players = {};
        for (const [pid, p] of Object.entries(s.players)) players[pid] = { name: p.name };
        updatePlayerList(players, Object.keys(players).length);
    }
}

function copyJoinLink() {
    const url = document.getElementById('joinUrl').textContent;
    navigator.clipboard.writeText(url);
}

function updatePlayerList(players, count) {
    const list = document.getElementById('playerList');
    const countEl = document.getElementById('playerCountLobby');
    const emptyMsg = document.getElementById('noPlayersMsg');
    if (countEl) countEl.textContent = `(${count})`;
    if (emptyMsg) emptyMsg.style.display = count > 0 ? 'none' : 'block';

    if (list) {
        list.innerHTML = '';
        for (const [pid, p] of Object.entries(players)) {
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

    // Show "Start Game Now" button once we have at least 4 players
    const startBtn = document.getElementById('studentStartBtn');
    const hint = document.getElementById('waitingHint');
    if (startBtn && hint && APP.isStudent) {
        if (count >= 4) {
            startBtn.style.display = '';
            hint.textContent = 'Click Start when everyone is ready';
            hint.classList.remove('pulse');
        } else {
            startBtn.style.display = 'none';
            hint.textContent = `Waiting for ${4 - count} more player${4 - count !== 1 ? 's' : ''}…`;
            hint.classList.add('pulse');
        }
    }
}

async function studentStartGame() {
    const r = await api('/api/start', {});
    if (r.error) { alert(r.error); return; }
}

async function studentPlayAgain() {
    // Keep same teams, go directly back to agent design screen.
    // No professor action needed — each group restarts independently.
    const r = await api('/api/restart', {});
    if (r.error) { alert(r.error); return; }
    // The ws broadcast of 'game_restarted' will show the design screen
    // for all players in the session automatically.
}

// ── Settings ───────────────────────────────────────────
function setPlayMode(mode, fromServer) {
    APP.playMode = mode;
    const aiBtn = document.getElementById('mode-ai');
    const humanBtn = document.getElementById('mode-human');
    const hint = document.getElementById('playModeHint');
    if (aiBtn) aiBtn.className = mode === 'ai' ? 'btn btn-primary' : 'btn btn-outline';
    if (humanBtn) humanBtn.className = mode === 'human' ? 'btn btn-primary' : 'btn btn-outline';
    if (hint) hint.textContent = mode === 'ai'
        ? 'AI agents decide orders based on strategies designed by students.'
        : 'Students manually enter order quantities each round.';
    if (!fromServer) updateSetting('play_mode', mode);
}

async function updateSetting(key, value) {
    const v = ['rounds','lead_time','initial_inventory','initial_pipeline','step_demand_before',
               'step_demand_after','step_round','total_games'].includes(key) ? parseInt(value) :
              ['holding_cost','backlog_cost','demand_std'].includes(key) ? parseFloat(value) : value;
    await api('/api/settings', { [key]: v });
}

function updateDemandType(val) {
    document.getElementById('set-demand_type').value = val;
    document.getElementById('demand-step-opts').style.display = val === 'step' ? '' : 'none';
    document.getElementById('demand-variance-opts').style.display = val === 'step_variance' ? '' : 'none';
    updateSetting('demand_type', val);
}

// ── Professor: Start / Begin ───────────────────────────
async function startGame() {
    const result = await api('/api/start', {});
    if (result.error) { alert(result.error); return; }
}

function handleProfGameStarted(msg) {
    if (APP.playMode === 'human') {
        // Human mode: skip designing, professor goes to playing screen
        // (game_begin WS message will handle this)
        return;
    }
    showScreen('screen-prof-designing');
    renderTeamsOverview(msg.teams);
    updateLockInProgress(0, countTotalPlayers(msg.teams));
}

function initDesigningFromState(s) {
    renderTeamsOverview(s.teams);
    const locked = Object.values(s.players).filter(p => p.locked_in).length;
    const ready = Object.values(s.players).filter(p => p.ready_to_start).length;
    const total = Object.keys(s.players).length;
    updateLockInProgress(locked, total);
    updateReadyProgress(ready, total);
    // If this student already pressed Ready, hide the button
    if (APP.isStudent && APP.playerId && s.players[APP.playerId] && s.players[APP.playerId].ready_to_start) {
        const btn = document.getElementById('readyBtn');
        const hint = document.getElementById('readyHint');
        if (btn) btn.style.display = 'none';
        if (hint) hint.style.display = '';
    }
}

function renderTeamsOverview(teams) {
    const container = document.getElementById('teamsOverview');
    container.innerHTML = teams.map(team => {
        const members = team.members.map(m =>
            `<span class="role-badge ${m.roles[0]}">${m.roles.join(', ')}</span> ${m.name}`
        ).join('<br>');
        return `<div class="card" style="box-shadow:none;border:1px solid var(--border);padding:16px;margin-bottom:8px">
            <strong>${team.name}</strong><br><div class="text-sm mt-8">${members}</div>
        </div>`;
    }).join('');
}

function countTotalPlayers(teams) {
    const ids = new Set();
    teams.forEach(t => t.members.forEach(m => ids.add(m.id || m)));
    return ids.size;
}

function updateLockInProgress(locked, total) {
    document.getElementById('lockInProgress').textContent = `Agents locked in: ${locked} / ${total}`;
    document.getElementById('lockInBar').style.width = total > 0 ? `${(locked/total)*100}%` : '0%';
    document.getElementById('beginBtn').disabled = locked < total;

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
    const r = await api('/api/unlock', { player_id: APP.playerId });
    if (r.error) { alert(r.error); return; }
    showScreen('screen-student-design');
}

async function pressReady() {
    const btn = document.getElementById('readyBtn');
    const hint = document.getElementById('readyHint');
    if (btn) btn.disabled = true;
    const r = await api('/api/ready', { player_id: APP.playerId });
    if (r.error) {
        if (btn) btn.disabled = false;
        alert(r.error);
        return;
    }
    if (btn) { btn.style.display = 'none'; }
    if (hint) { hint.style.display = ''; }
    updateReadyProgress(r.ready, r.total);
}

async function beginGame() {
    await api('/api/begin', {});
}
