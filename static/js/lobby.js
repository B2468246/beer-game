// Lobby, settings, starting a game and design-phase progress.
// Classic script: functions are global so inline onclick handlers can call them.

// The join link uses the address this page was opened with; "localhost" works only on
// this computer, so the instructor is told how to reach it from other devices.
function initLobby() {
    if (!APP.sessionId) return;
    const url = `${location.origin}/?join=true&s=${encodeURIComponent(APP.sessionId)}`;
    document.getElementById('joinUrl').textContent = url;
    const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
    document.getElementById('joinLinkLocalNote').style.display = local ? '' : 'none';
}

function initLobbyFromState(s) {
    APP.guide = s.guide;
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
    applyHumanRoles(settings.human_roles);
    setPlayMode(settings.play_mode, true);
}

async function copyJoinLink() {
    const button = document.getElementById('copyJoinBtn');
    try {
        await navigator.clipboard.writeText(document.getElementById('joinUrl').textContent);
        button.textContent = 'Copied';
    } catch (e) {
        button.textContent = 'Select the link to copy it';
    }
    setTimeout(() => { button.textContent = 'Copy link'; }, 2000);
}

// What students will read before they play, written by the server from the settings.
async function previewGuide() {
    const s = await fetchState();
    if (s.error) { alert(s.error); return; }
    renderGuide(document.getElementById('guidePreviewBody'), s.guide);
    document.getElementById('guidePreviewModal').style.display = '';
}

function closeGuidePreview() {
    document.getElementById('guidePreviewModal').style.display = 'none';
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
    if (wc) wc.textContent = count === 1 ? 'You are the only player so far.' : `${count} players have joined.`;
}

// ── Settings ───────────────────────────────────────────
const PLAY_MODES = ['human', 'ai', 'mixed'];

// Without a usable API key both modes with AI agents are greyed out with the server's reason.
function setPlayMode(mode, fromServer) {
    const aiAvailable = !APP.ai || APP.ai.available;
    if (mode !== 'human' && !aiAvailable && !fromServer) return;
    APP.playMode = mode;
    for (const m of PLAY_MODES) {
        const btn = document.getElementById(`mode-${m}`);
        btn.setAttribute('aria-pressed', String(m === mode));
        btn.disabled = m !== 'human' && !aiAvailable;
    }
    document.getElementById('playModeHint').textContent = aiAvailable ? '' : APP.ai.reason;
    document.getElementById('mixedOptions').style.display = mode === 'mixed' ? '' : 'none';
    renderAiUsage();
    if (!fromServer) updateSetting('play_mode', mode);
}

// Humans + AI agents: the roles students play. One to three stay ticked: the last
// ticked role cannot be unticked and a fourth cannot be ticked.
function applyHumanRoles(roles) {
    document.querySelectorAll('.human-role').forEach(box => {
        box.checked = roles.includes(box.value);
        box.disabled = box.checked ? roles.length <= 1 : roles.length >= ROLES.length - 1;
    });
}

function updateHumanRoles() {
    const roles = [...document.querySelectorAll('.human-role')].filter(b => b.checked).map(b => b.value);
    applyHumanRoles(roles);
    updateSetting('human_roles', roles);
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

// ── Instructor: start and begin ───────────────────────────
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

// Every team with its players and, in the Humans + AI agents mode, its AI seats.
function renderTeamsOverview(teams) {
    const container = document.getElementById('teamsOverview');
    container.innerHTML = teams.map(team => {
        const controllers = team.controllers || {};
        const aiSeats = ROLES.filter(role => controllers[role] === 'ai' && !team.role_map[role]);
        const members = team.members.map(m => `<div class="mt-4">${roleBadges(m.roles)} ${escapeHtml(m.name)}</div>`)
            .concat(aiSeats.map(role => `<div class="mt-4">${roleBadges([role])} AI agent</div>`))
            .join('');
        return `<div class="team-box">
            <strong>${escapeHtml(team.name)}</strong><div class="text-sm">${members}</div>
        </div>`;
    }).join('');
}

function updateLockInProgress(locked, total) {
    APP.lockedIn = { locked, total };
    document.getElementById('lockInProgress').textContent = `Instructions locked in: ${locked} of ${total}`;
    document.getElementById('lockInBar').style.width = total > 0 ? `${(locked/total)*100}%` : '0%';

    const lw = document.getElementById('lockWaitProgress');
    if (lw) lw.textContent = `${locked} of ${total} players locked in`;
}

function updateReadyProgress(ready, total) {
    const rp = document.getElementById('readyProgress');
    if (rp) rp.textContent = `${ready} of ${total} players ready`;
    const prp = document.getElementById('profReadyProgress');
    if (prp) prp.textContent = `Ready: ${ready} of ${total}`;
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
