// Instructor: live leaderboard, results, prizes and post-game controls.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Instructor: playing ─────────────────────────────────
function initPlayingFromState(s) {
    APP.totalRounds = s.total_rounds;
    renderLeaderboard(s.teams_summary || []);
    updateRoundProgress(s.weeks_played);
    renderPause(s.pause);
    renderLivePanel(s.live);
}

// Instructor: banner with the reason and a Resume button. Students: a short note.
function renderPause(pause) {
    APP.paused = !!pause;
    const banner = document.getElementById('pauseBanner');
    const note = document.getElementById('studentPauseNote');
    if (APP.isStudent) {
        if (note) note.style.display = pause ? '' : 'none';
        return;
    }
    if (!banner) return;
    banner.style.display = pause ? '' : 'none';
    document.getElementById('pauseDetail').textContent = pause ? pause.detail : '';
    document.getElementById('pauseBtn').style.display = pause ? 'none' : '';
    document.getElementById('resumeBtn').style.display = pause ? '' : 'none';
}

async function pauseGame() {
    const r = await api('/api/pause', {});
    if (r.error) alert(r.error);
}

async function resumeGame() {
    const r = await api('/api/resume', {});
    if (r.error) alert(r.error);
}

async function advanceWeek() {
    const btn = document.getElementById('advanceBtn');
    btn.disabled = true;
    const r = await api('/api/advance', {});
    if (r.error) { alert(r.error); btn.disabled = false; }
}

async function endGame() {
    if (!confirm('End this game now? The weeks played so far become the result. This cannot be undone.')) return;
    const r = await api('/api/end', {});
    if (r.error) alert(r.error);
}

// ── Instructor: live panel ─────────────────────────────
// Who has not ordered yet in the open week, and when the week closes on its own.
let liveCountdown = { timer: null, deadline: null };

function stopLiveCountdown() {
    clearInterval(liveCountdown.timer);
    liveCountdown = { timer: null, deadline: null };
}

function formatSeconds(seconds) {
    const s = Math.max(0, Math.round(seconds));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function liveSummaryText(live) {
    if (!live.open) {
        return APP.playMode === 'ai' ? 'The AI agents are deciding.' : 'Preparing the next week.';
    }
    const counts = `${live.orders_received} of ${live.orders_expected} orders in.`;
    if (live.advancing) return `${counts} Closing the week now.`;
    if (APP.paused) return `${counts} The countdown is stopped while the game is paused.`;
    const left = (liveCountdown.deadline - Date.now()) / 1000;
    return `${counts} The week closes on its own in ${formatSeconds(left)}.`;
}

function seatStatusHtml(seat) {
    if (seat.controller === 'ai') return '<span class="seat-status ai">AI agent</span>';
    if (seat.order_status === 'waiting') return '<span class="seat-status waiting">waiting</span>';
    if (seat.order_status === 'submitted') return '<span class="seat-status submitted">ordered</span>';
    return '';
}

function renderLivePanel(live) {
    const panel = document.getElementById('livePanel');
    if (!panel || APP.isStudent) return;
    stopLiveCountdown();
    if (!live) { panel.style.display = 'none'; return; }
    panel.style.display = '';
    document.getElementById('liveTitle').textContent = live.week
        ? `${weekLabel(live.week, APP.totalRounds)}` : 'Starting the game';
    document.getElementById('advanceBtn').disabled = !live.open || live.advancing;
    document.getElementById('advanceHint').style.display = APP.playMode === 'ai' ? 'none' : '';
    document.getElementById('liveTeams').innerHTML = live.teams.map(team => {
        const waiting = team.seats.filter(seat => seat.order_status === 'waiting').length;
        return `<div class="live-team">
            <div class="live-team-name"><span>${escapeHtml(team.name)}</span>
                <span class="text-muted text-sm">${waiting ? `${waiting} waiting` : ''}</span></div>
            ${team.seats.map(seat => `<div class="live-seat">
                <span class="role-badge ${seat.role}">${seat.role}</span>
                <span class="name">${escapeHtml(seat.player_name || '')}</span>
                ${seatStatusHtml(seat)}
            </div>`).join('')}
        </div>`;
    }).join('');

    const summary = document.getElementById('liveSummary');
    if (live.open && !APP.paused && !live.advancing && live.seconds_left != null) {
        liveCountdown.deadline = Date.now() + live.seconds_left * 1000;
        liveCountdown.timer = setInterval(() => { summary.textContent = liveSummaryText(live); }, 1000);
    }
    summary.textContent = liveSummaryText(live);
}

// Instructor: AI calls, tokens and estimated cost of this session, and what is left on
// the server. Shown in every element with class "ai-usage", unless the session has made
// no AI calls and plays the human mode or cannot use AI agents.
function renderAiUsage(usage = APP.aiUsage) {
    if (!usage || APP.isStudent) return;
    APP.aiUsage = usage;
    const unused = usage.session.calls === 0 && (APP.playMode === 'human' || (APP.ai && !APP.ai.available));
    const fmt = n => Number(n).toLocaleString('en-US');
    const { session, limits } = usage;
    let text = `AI usage in this session: ${fmt(session.calls)} calls, ` +
        `${fmt(session.input_tokens)} input and ${fmt(session.output_tokens)} output tokens, ` +
        `about $${session.estimated_cost_usd.toFixed(2)}. ` +
        `Left on this server: ${fmt(limits.calls_left)} of ${fmt(limits.max_calls)} calls`;
    if (limits.budget_usd != null) {
        text += `, $${limits.budget_left_usd.toFixed(2)} of the $${limits.budget_usd.toFixed(2)} budget`;
    }
    document.querySelectorAll('.ai-usage').forEach(el => { el.textContent = unused ? '' : `${text}.`; });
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

// Instructor: a new game began (or play again): start from the server's state.
function handleProfGameBegin() {
    resyncInstructor();
}

// Instructor: how many weeks of the game are played.
function updateRoundProgress(weeksPlayed) {
    const total = APP.totalRounds;
    const el = document.getElementById('roundProgress');
    if (el) el.textContent = `${weeksPlayed} of ${total} weeks played`;
    const bar = document.getElementById('roundBar');
    if (bar) bar.style.width = total ? `${(weeksPlayed / total) * 100}%` : '0%';
}

function rankClass(i) {
    return i === 0 ? 'gold' : i === 1 ? 'silver' : i === 2 ? 'bronze' : 'other';
}

// Teams of one game, cheapest first; a click opens the cost per role.
function teamRankingHtml(teams) {
    const sorted = [...teams].sort((a, b) => a.total_cost - b.total_cost);
    const ranks = rankNumbers(sorted.map(t => t.total_cost));
    return sorted.map((team, i) => {
        const maxCost = Math.max(...team.roles.map(r => r.cost), 1);
        const rolesHtml = team.roles.map(r =>
            `<div class="bar-row">
                <div class="bar-label"><span class="role-badge ${r.role}">${r.role}</span> <span class="text-muted text-xs">${escapeHtml(r.player_name)}</span>${fallbackBadge(r.rounds)}</div>
                <div class="bar-track"><div class="bar-fill" style="width:${Math.max(r.cost / maxCost * 100, 8)}%">${money(r.cost)}</div></div>
            </div>`
        ).join('');
        return `<div class="ranking-entry">
            <button class="leaderboard-item" aria-expanded="false" onclick="toggleNext(this)">
                <span class="lb-rank ${rankClass(ranks[i] - 1)}">${ranks[i]}</span>
                <span class="lb-info">
                    <span class="team-name">${escapeHtml(team.name)}</span>
                    <span class="team-members">${[...new Set(team.roles.map(r => r.player_name))].map(escapeHtml).join(' · ')}</span>
                </span>
                <span class="lb-cost">${money(team.total_cost)}<span class="unit">team cost</span></span>
            </button>
            <div class="lb-details" hidden><div class="bar-chart">${rolesHtml}</div></div>
        </div>`;
    }).join('');
}

function renderLeaderboard(teams) {
    document.getElementById('leaderboard').innerHTML = teamRankingHtml(teams);
}

// The winning team of this game and, if the instructor turned them on, the cheapest
// stage per role across teams. Teams or stages with the same lowest cost all win.
function renderPrizes(prizes, containerId, cardId) {
    const el = document.getElementById(containerId);
    const card = document.getElementById(cardId);
    const winners = (prizes && prizes.best_teams) || [];
    if (!el || !winners.length) { if (card) card.style.display = 'none'; return; }
    if (card) card.style.display = '';
    const label = winners.length > 1 ? 'Winning team (tie)' : 'Winning team';
    const perRole = Object.values(prizes.best_per_role || {}).flat();
    const roleCards = perRole.map(p => `
        <div class="role-winner-card">
            <span class="role-badge ${p.role}">${p.role}</span>
            <div class="winner-info">
                <div class="winner-name">${escapeHtml(p.player_name)}</div>
                <div class="winner-team">${escapeHtml(p.team_name)}</div>
            </div>
            <div class="winner-cost">${money(p.cost)}</div>
        </div>`).join('');
    const banners = winners.map(bt => `
        <div class="best-team-banner">
            <div class="info">
                <div class="label">${label}</div>
                <div class="team">${escapeHtml(bt.team_name)}</div>
                <div class="members">${(bt.player_names || []).map(escapeHtml).join(' · ')}</div>
            </div>
            <div class="cost">${money(bt.total_cost)}<span class="unit">team cost</span></div>
        </div>`).join('');
    el.innerHTML = `${banners}
        ${perRole.length ? `<div class="role-winners-title">Lowest cost per role (individual prizes)</div>
        <div class="role-winners">${roleCards}</div>` : ''}`;
}

// Players ranked over all finished games by their team's cost against the average team
// of the same game, so games of different length compare fairly. The total team cost
// is for information. Shown from the second game on.
function renderStandings(standings, gameNum, containerId, cardId) {
    const card = document.getElementById(cardId);
    const body = document.getElementById(containerId);
    if (!card || !body) return;
    if (!standings || !standings.length || gameNum < 2) { card.style.display = 'none'; return; }
    card.style.display = '';
    body.innerHTML = `<table class="data-table">
        <thead><tr><th>Rank</th><th>Player</th><th>Team cost vs. average team</th><th>Games</th><th>Weeks</th><th>Total team cost</th></tr></thead>
        <tbody>${standings.map(p => `<tr${p.player_id === APP.playerId ? ' class="is-me"' : ''}>
            <td>${p.rank}</td><td>${escapeHtml(p.name)}</td><td>${relativeCostText(p.relative_cost)}</td>
            <td>${p.games}</td><td>${p.weeks}</td><td>${money(p.total_cost)}</td></tr>`).join('')}
        </tbody></table>`;
}

// ── Instructor and student: results ────────────────────
// What the bullwhip effect is, shown only with the results of a finished game.
const BULLWHIP_NOTE = 'In many supply chains, orders vary more the further a stage is from the ' +
    'customers. This is called the bullwhip effect. The ratio is the variance of a stage\'s orders ' +
    'divided by the variance of customer demand over the game: 1 means the orders varied as much ' +
    'as customer demand, more than 1 means they varied more. n/a means customer demand did not vary.';

function bullwhipCell(value) {
    return value == null ? '<span class="text-muted">n/a</span>' : value.toFixed(2);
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
    card.querySelector('.bullwhip-note').textContent = BULLWHIP_NOTE;
    body.innerHTML = `<table class="data-table">
        <thead><tr><th>Team</th>${ROLES.map(r => `<th><span class="role-badge ${r}">${r}</span></th>`).join('')}</tr></thead>
        <tbody>${rows}</tbody></table>`;
    card.style.display = '';
}

// How the game ended, when it did not run to its last week.
function gameEndText(result) {
    const weeks = `${result.weeks_played} week${result.weeks_played === 1 ? '' : 's'}`;
    if (result.game_error) return `${result.game_error} Weeks played: ${result.weeks_played}.`;
    if (result.end !== 'ended') return '';
    if (!result.weeks_played) {
        return 'You ended this game before the first week was played. It does not count as a game.';
    }
    const cover = result.weeks_played === 1 ? 'that week' : 'those weeks';
    return `You ended this game after ${weeks}. The results cover ${cover}.`;
}

// Instructor: the results of the finished game, from the game_finished message or
// from /api/state after a reload (both carry teams, standings, prizes, game_num and
// how the game ended).
function renderProfResults(result) {
    stopLiveCountdown();
    const endText = gameEndText(result);
    const note = document.getElementById('gameEndNote');
    note.style.display = endText ? '' : 'none';
    note.classList.toggle('pause-banner', !!result.game_error);
    document.getElementById('gameEndText').textContent = endText;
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
        renderAiUsage(msg.ai_usage);   // after the unused calls went back to the server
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
            `<div class="team-cost-row">
                <span><span class="role-badge ${r.role}">${r.role}</span> ${escapeHtml(r.player_name)}</span>
                <span class="cost-cell">${money(r.cost)}</span>
            </div>`
        ).join('');
        body.innerHTML = `
            ${roleLines}
            <div class="team-cost-total"><span>${escapeHtml(team.name)}: team cost</span><span class="value">${money(team.total_cost)}</span></div>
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
    const players = count === 1 ? 'the 1 player' : `all ${count} players`;
    const msg = count > 0
        ? `This removes ${players} and clears the session.\n\nType RESET to confirm:`
        : 'This clears the session.\n\nType RESET to confirm:';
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
