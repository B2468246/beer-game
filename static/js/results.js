// Instructor: live leaderboard, results, prizes and post-game controls.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Professor: Playing ─────────────────────────────────
function initPlayingFromState(s) {
    APP.totalRounds = s.total_rounds;
    if (s.teams_summary && s.teams_summary.length) {
        renderLeaderboard(s.teams_summary);
        updateRoundProgress(s.current_round);
    }
    renderPause(s.pause);
}

// Instructor: banner with the reason and a Resume button. Students: a short note.
function renderPause(pause) {
    const banner = document.getElementById('pauseBanner');
    const note = document.getElementById('studentPauseNote');
    if (APP.isStudent) {
        if (note) note.style.display = pause ? '' : 'none';
        return;
    }
    if (!banner) return;
    banner.style.display = pause ? '' : 'none';
    document.getElementById('pauseDetail').textContent = pause ? pause.detail : '';
}

async function resumeGame() {
    const r = await api('/api/resume', {});
    if (r && r.error) alert(r.error);
}

// Instructor: AI calls, tokens and estimated cost of this session, and what is left on
// the server. Shown in every element with class "ai-usage".
function renderAiUsage(usage) {
    if (!usage || APP.isStudent) return;
    if (APP.ai && !APP.ai.available && usage.session.calls === 0) {
        document.querySelectorAll('.ai-usage').forEach(el => { el.textContent = ''; });
        return;
    }
    const fmt = n => Number(n).toLocaleString('en-US');
    const { session, limits } = usage;
    let text = `AI usage in this session: ${fmt(session.calls)} calls, ` +
        `${fmt(session.input_tokens)} input and ${fmt(session.output_tokens)} output tokens, ` +
        `about $${session.estimated_cost_usd.toFixed(2)}. ` +
        `Left on this server: ${fmt(limits.calls_left)} of ${fmt(limits.max_calls)} calls`;
    if (limits.budget_usd != null) {
        text += `, $${limits.budget_left_usd.toFixed(2)} of the $${limits.budget_usd.toFixed(2)} budget`;
    }
    document.querySelectorAll('.ai-usage').forEach(el => { el.textContent = text + '.'; });
}

// Weeks in which an AI seat could not decide and ordered its incoming order instead.
function fallbackBadge(rounds) {
    const n = (rounds || []).filter(rd => rd.ai_fallback).length;
    if (!n) return '';
    return ` <span class="fallback-badge" title="Weeks without an AI decision: the order was the incoming order">${n} AI fallback${n === 1 ? '' : 's'}</span>`;
}

function handleRoundComplete(msg) {
    if (!APP.isStudent) {
        renderLeaderboard(msg.teams);
        updateRoundProgress(msg.round);
        renderAiUsage(msg.ai_usage);
    } else {
        updateStudentPlaying(msg);
    }
}

function updateRoundProgress(week) {
    const total = APP.totalRounds;
    const el = document.getElementById('roundProgress');
    if (el) el.textContent = weekLabel(week, total);
    const bar = document.getElementById('roundBar');
    if (bar) bar.style.width = total ? `${(week / total) * 100}%` : '0%';
}

function rankClass(i) {
    return i === 0 ? 'gold' : i === 1 ? 'silver' : i === 2 ? 'bronze' : 'other';
}

// Teams of one game, cheapest first; a click opens the cost per role.
function teamRankingHtml(teams) {
    const sorted = [...teams].sort((a, b) => a.total_cost - b.total_cost);
    return sorted.map((team, i) => {
        const maxCost = Math.max(...team.roles.map(r => r.cost), 1);
        const rolesHtml = team.roles.map(r =>
            `<div class="bar-row">
                <div class="bar-label"><span class="role-badge ${r.role}">${r.role}</span> <span class="text-muted text-xs">${escapeHtml(r.player_name)}</span>${fallbackBadge(r.rounds)}</div>
                <div class="bar-track"><div class="bar-fill medium" style="width:${Math.max(r.cost / maxCost * 100, 8)}%">${money(r.cost)}</div></div>
            </div>`
        ).join('');
        return `<button class="leaderboard-item" onclick="this.nextElementSibling.classList.toggle('open')">
            <div class="lb-rank ${rankClass(i)}">${i + 1}</div>
            <div class="lb-info">
                <div class="team-name">${escapeHtml(team.name)}</div>
                <div class="team-members">${[...new Set(team.roles.map(r => r.player_name))].map(escapeHtml).join(' · ')}</div>
            </div>
            <div class="lb-cost">${money(team.total_cost)}<span class="unit">team cost</span></div>
        </button>
        <div class="lb-details"><div class="bar-chart">${rolesHtml}</div></div>`;
    }).join('');
}

function renderLeaderboard(teams) {
    document.getElementById('leaderboard').innerHTML = teamRankingHtml(teams);
}

// The winning team of this game and, if the instructor turned them on, the cheapest
// stage per role across teams.
function renderPrizes(prizes, containerId, cardId) {
    const el = document.getElementById(containerId);
    const card = document.getElementById(cardId);
    if (!el || !prizes || !prizes.best_team) { if (card) card.style.display = 'none'; return; }
    if (card) card.style.display = '';
    const bt = prizes.best_team;
    const perRole = Object.values(prizes.best_per_role || {});
    const roleCards = perRole.map(p => `
        <div class="role-winner-card">
            <span class="role-badge ${p.role}">${p.role}</span>
            <div class="winner-info">
                <div class="winner-name">${escapeHtml(p.player_name)}</div>
                <div class="winner-team">${escapeHtml(p.team_name)}</div>
            </div>
            <div class="winner-cost">${money(p.cost)}</div>
        </div>`).join('');
    el.innerHTML = `
        <div class="best-team-banner">
            <div class="info">
                <div class="label">Winning team</div>
                <div class="team">${escapeHtml(bt.team_name)}</div>
                <div class="members">${(bt.player_names || []).map(escapeHtml).join(' · ')}</div>
            </div>
            <div class="cost">${money(bt.total_cost)}<span class="unit">team cost</span></div>
        </div>
        ${perRole.length ? `<div class="role-winners-title">Lowest cost per role (individual prizes)</div>
        <div class="role-winners">${roleCards}</div>` : ''}`;
}

// Players ranked over all finished games by their teams' average cost per game.
function renderStandings(standings, gameNum, containerId, cardId) {
    const card = document.getElementById(cardId);
    const body = document.getElementById(containerId);
    if (!card || !body) return;
    if (!standings || !standings.length || gameNum < 2) { card.style.display = 'none'; return; }
    card.style.display = '';
    body.innerHTML = `<table class="data-table">
        <thead><tr><th>Rank</th><th>Player</th><th>Games</th><th>Total team cost</th><th>Average per game</th></tr></thead>
        <tbody>${standings.map((p, i) => `<tr${p.player_id === APP.playerId ? ' class="is-me"' : ''}>
            <td>${i + 1}</td><td>${escapeHtml(p.name)}</td><td>${p.games}</td>
            <td>${money(p.total_cost)}</td><td>${money(p.average_cost)}</td></tr>`).join('')}
        </tbody></table>`;
}

// ── Professor: Results ─────────────────────────────────
function bullwhipCell(value) {
    return value == null
        ? '<span class="text-muted" title="Customer demand did not vary, so the ratio is not defined">n/a</span>'
        : value.toFixed(2);
}

function renderBullwhip(teams, containerId, cardId) {
    const card = document.getElementById(cardId);
    const body = document.getElementById(containerId);
    if (!card || !body || !teams || !teams.length) return;
    const rows = teams.filter(t => t.roles.some(r => 'bullwhip' in r)).map(team => {
        const byRole = Object.fromEntries(team.roles.map(r => [r.role, r.bullwhip]));
        return `<tr><td>${escapeHtml(team.name)}</td>${ROLES.map(role => `<td>${bullwhipCell(byRole[role])}</td>`).join('')}</tr>`;
    }).join('');
    if (!rows) { card.style.display = 'none'; return; }
    body.innerHTML = `<table class="data-table">
        <thead><tr><th>Team</th>${ROLES.map(r => `<th><span class="role-badge ${r}">${r}</span></th>`).join('')}</tr></thead>
        <tbody>${rows}</tbody></table>`;
    card.style.display = '';
}

// Instructor: the results of the finished game, from the game_finished message or
// from /api/state after a reload (both carry teams, standings, prizes, game_num).
function renderProfResults(result) {
    document.getElementById('profLeaderboardNote').textContent = `(game ${result.game_num})`;
    document.getElementById('finalLeaderboard').innerHTML = teamRankingHtml(result.teams);
    renderPrizes(result.prizes, 'profPrizes', 'profPrizesCard');
    renderBullwhip(result.teams, 'profBullwhipBody', 'profBullwhipCard');
    renderStandings(result.standings, result.game_num, 'profStandingsBody', 'profStandingsCard');
    showScreen('screen-prof-results');
}

function handleGameFinished(msg) {
    closeOrderForms();
    if (!APP.isStudent) {
        renderProfResults(msg);
        return;
    }
    fetchState().then(s => { if (!s.error) renderStudentResultScreen(msg, s); });
    // A short look at the own team before the full results screen.
    showGameOverPeek(msg.teams.find(t => t.id === APP.teamId));
}

// Student: the results of the finished game (`result` has teams, standings, prizes and
// game_num, from the game_finished message or from /api/state) and every game's weeks.
function renderStudentResultScreen(result, s) {
    renderStudentResults(result.teams, result.game_num);
    renderPrizes(result.prizes, 'studentPrizes', 'studentPrizesCard');
    renderBullwhip(result.teams.filter(t => t.id === APP.teamId), 'studentBullwhipBody', 'studentBullwhipCard');
    renderStandings(result.standings, result.game_num, 'studentStandingsBody', 'studentStandingsCard');
    const allGames = buildAllGamesData(s, result.teams);
    renderStudentTeamSummary(allGames);
    renderReasoningArchive(allGames);
}

function buildAllGamesData(stateData, currentTeams) {
    const games = [];
    for (const entry of stateData.game_history || []) {
        // Teams can be formed again between games: the server names the student's team.
        const teamId = entry.own_team_id || APP.teamId;
        const rd = entry.rounds_data && teamId ? entry.rounds_data[teamId] : null;
        const ts = (entry.teams_summary || []).find(t => t.id === teamId);
        if (rd || ts) games.push({ gameNum: entry.game_num || (games.length + 1), roleData: rd, team: ts });
    }
    const currentRd = stateData.rounds_data && APP.teamId ? stateData.rounds_data[APP.teamId] : null;
    const currentTeam = (currentTeams || []).find(t => t.id === APP.teamId);
    if (currentRd || currentTeam) {
        games.push({ gameNum: games.length + 1, roleData: currentRd, team: currentTeam });
    }
    return games;
}

// ── Game-over peek (own team before the results screen) ──
function showGameOverPeek(team) {
    const modal = document.getElementById('gameOverPeekModal');
    const body = document.getElementById('gameOverPeekBody');
    if (!modal || !body) {
        showScreen('screen-student-results');
        return;
    }
    if (!team) {
        body.innerHTML = '<p class="text-muted">The results are ready.</p>';
    } else {
        const roleLines = team.roles.map(r =>
            `<div class="flex justify-between" style="padding:4px 0">
                <span><span class="role-badge ${r.role}">${r.role}</span> ${escapeHtml(r.player_name)}</span>
                <strong>${money(r.cost)}</strong>
            </div>`
        ).join('');
        body.innerHTML = `
            <div style="font-size:15px;margin-bottom:10px">
                <strong>${escapeHtml(team.name)}</strong>: total cost
                <strong style="font-size:20px">${money(team.total_cost)}</strong>
            </div>
            ${roleLines}
            <p class="text-muted text-sm mt-12">The next screen shows the ranking and every week of your team.</p>
        `;
    }
    modal.style.display = '';
}

function dismissGameOverPeek() {
    const modal = document.getElementById('gameOverPeekModal');
    if (modal) modal.style.display = 'none';
    showScreen('screen-student-results');
}

async function restartGame() {
    const r = await api('/api/restart', {});
    if (r.error) alert(r.error);
}
async function newGame() {
    const r = await api('/api/new-game', {});
    if (r.error) alert(r.error);
}
async function kickAllPlayers() {
    const count = document.querySelectorAll('#playerList .player-chip').length;
    const msg = count > 0
        ? `This will remove all ${count} player(s) and clear the session.\n\nType RESET to confirm:`
        : `This will clear the session.\n\nType RESET to confirm:`;
    const answer = prompt(msg);
    if (answer !== 'RESET') return;
    const r = await api('/api/kick-all', {});
    if (r.error) alert(r.error);
}

// The CSV needs the owner token, so it is fetched and then saved as a file.
async function exportCsv() {
    let resp;
    try {
        resp = await fetch(urlWithSession('/api/export-csv'), { headers: authHeaders(APP.sessionId) });
    } catch (e) {
        alert('The server cannot be reached. Please try again.');
        return;
    }
    if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        alert(data.error || `The export failed (${resp.status}).`);
        return;
    }
    const url = URL.createObjectURL(await resp.blob());
    const link = document.createElement('a');
    link.href = url;
    link.download = 'beer_game_results.csv';
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
}
