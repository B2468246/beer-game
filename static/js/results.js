// Instructor: live leaderboard, results, prizes and post-game controls.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Professor: Playing ─────────────────────────────────
function initPlayingFromState(s) {
    if (s.teams_summary && s.teams_summary.length) {
        renderLeaderboard(s.teams_summary);
        updateRoundProgress(s.current_round, s.total_rounds);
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
        updateRoundProgress(msg.round, msg.total_rounds);
        renderAiUsage(msg.ai_usage);
    } else {
        updateStudentPlaying(msg);
    }
}

function updateRoundProgress(round, total) {
    const el = document.getElementById('roundProgress');
    if (el) el.textContent = `Round ${round} / ${total}`;
    const bar = document.getElementById('roundBar');
    if (bar) bar.style.width = `${(round/total)*100}%`;
}

function teamScore(team) {
    return (team.scored_cost != null ? team.scored_cost : team.total_cost);
}
function roleScore(r) {
    return (r.scored_cost != null ? r.scored_cost : r.cost);
}

function renderLeaderboard(teams) {
    const container = document.getElementById('leaderboard');
    const sorted = [...teams].sort((a, b) => teamScore(a) - teamScore(b));
    container.innerHTML = sorted.map((team, i) => {
        const rankClass = i === 0 ? 'gold' : i === 1 ? 'silver' : i === 2 ? 'bronze' : 'other';
        const memberRows = team.roles.map(r =>
            `<div class="bar-row">
                <div class="bar-label"><span class="role-badge ${r.role}">${r.role}</span> <span class="text-muted text-xs">${escapeHtml(r.player_name)}</span>${fallbackBadge(r.rounds)}</div>
                <div class="bar-track"><div class="bar-fill medium" style="width:${Math.min(Math.max(roleScore(r) / Math.max(...team.roles.map(roleScore), 1) * 100, 8), 100)}%">${roleScore(r).toFixed(2)} EUR</div></div>
            </div>`
        ).join('');
        return `<div class="leaderboard-item" onclick="(this.nextElementSibling||{}).classList && this.nextElementSibling.classList.toggle('open')">
            <div class="lb-rank ${rankClass}">${i+1}</div>
            <div class="lb-info">
                <div class="team-name">${escapeHtml(team.name)}</div>
                <div class="team-members">${team.roles.map(r => escapeHtml(r.player_name)).join(' · ')}</div>
            </div>
            <div class="lb-cost">${teamScore(team).toFixed(2)}<span class="unit">EUR Total</span></div>
        </div>
        <div class="lb-details">
            <div class="bar-chart">${memberRows}</div>
        </div>`;
    }).join('');
}

function renderPrizes(prizes, containerId, cardId) {
    const el = document.getElementById(containerId);
    const card = document.getElementById(cardId);
    if (!el || !prizes || !prizes.best_team) { if (card) card.style.display = 'none'; return; }
    if (card) { card.style.display = ''; card.classList.add('prizes-card'); }
    const bt = prizes.best_team;
    const roleCards = Object.values(prizes.best_per_role || {}).map(p => `
        <div class="role-winner-card">
            <span class="role-badge ${p.role}">${p.role}</span>
            <div class="winner-info">
                <div class="winner-name">${escapeHtml(p.player_name)}</div>
                <div class="winner-team">${escapeHtml(p.team_name)}</div>
            </div>
            <div class="winner-cost">${p.scored_cost.toFixed(2)}</div>
        </div>`).join('');
    el.innerHTML = `
        <div class="best-team-banner">
            <div class="medal">🏆</div>
            <div class="info">
                <div class="label">Champion Team</div>
                <div class="team">${escapeHtml(bt.team_name)}</div>
                <div class="members">${(bt.player_names || []).map(escapeHtml).join(' · ')}</div>
            </div>
            <div class="cost">${bt.scored_cost.toFixed(2)}<span class="unit">EUR Total</span></div>
        </div>
        <div class="role-winners-title">⭐ Best Individual per Role</div>
        <div class="role-winners">${roleCards}</div>`;
}

// ── Professor: Results ─────────────────────────────────
function renderBullwhip(bullwhip, teams, containerId, cardId) {
    const card = document.getElementById(cardId);
    const body = document.getElementById(containerId);
    if (!card || !body || !bullwhip) return;
    const ROLES_BW = ['Retailer', 'Wholesaler', 'Distributor', 'Manufacturer'];
    const teamNames = {};
    (teams || []).forEach(t => { teamNames[t.id] = t.name; });
    let html = '<table style="width:100%;border-collapse:collapse;font-size:14px"><thead><tr style="border-bottom:2px solid var(--border)">' +
        '<th style="text-align:left;padding:8px 6px">Team</th>' +
        ROLES_BW.map(r => `<th style="text-align:center;padding:8px 6px"><span class="role-badge ${r}">${r}</span></th>`).join('') +
        '</tr></thead><tbody>';
    for (const [tid, bw] of Object.entries(bullwhip)) {
        html += `<tr style="border-bottom:1px solid var(--border)"><td style="padding:8px 6px;font-weight:600">${escapeHtml(teamNames[tid] || tid)}</td>`;
        ROLES_BW.forEach(r => {
            const val = bw[r] || 0;
            const color = val > 2 ? '#E74C3C' : val > 1.2 ? '#E67E22' : '#27AE60';
            html += `<td style="text-align:center;padding:8px 6px;font-weight:700;color:${color}">${val.toFixed(2)}</td>`;
        });
        html += '</tr>';
    }
    html += '</tbody></table>';
    body.innerHTML = html;
    card.style.display = '';
}

function handleGameFinished(msg) {
    const gameNum = msg.game_num || 1;
    const isMultiGame = gameNum > 1;
    const leaderboardTeams = isMultiGame ? (msg.cumulative_teams || msg.teams) : msg.teams;

    if (!APP.isStudent) {
        showScreen('screen-prof-results');
        renderFinalResults(leaderboardTeams);
        renderPrizes(msg.prizes, 'profPrizes', 'profPrizesCard');
        renderBullwhip(msg.bullwhip, msg.teams, 'profBullwhipBody', 'profBullwhipCard');
        // Cumulative note
        if (isMultiGame) {
            const note = document.getElementById('profLeaderboardNote');
            if (note) note.textContent = `(cumulative — ${gameNum} games)`;
            const cn = document.getElementById('profPrizesCumNote');
            if (cn) cn.style.display = '';
        }
        renderThisGamePerformance(msg.teams, 'profThisGameBody', 'profThisGameCard', 'profThisGameLabel', gameNum);
    } else {
        // Pre-render the results screen silently so everything is ready
        // behind the peek modal.
        renderStudentResults(msg, leaderboardTeams, gameNum);
        renderPrizes(msg.prizes, 'studentPrizes', 'studentPrizesCard');
        renderBullwhip(msg.bullwhip, msg.teams, 'studentBullwhipBody', 'studentBullwhipCard');
        if (isMultiGame) {
            const cn = document.getElementById('studentPrizesCumNote');
            if (cn) cn.style.display = '';
        }
        renderThisGamePerformance(msg.teams, 'studentThisGameBody', 'studentThisGameCard', 'studentThisGameLabel', gameNum);

        fetchState().then(s => {
            const roleData = (s.rounds_data && APP.teamId) ? s.rounds_data[APP.teamId] : null;
            // Combine history + current game for team summary and reasoning
            const allGames = buildAllGamesData(s, msg.teams);
            renderStudentTeamSummary(null, null, null, allGames);
            renderReasoningArchive(null, allGames);
        }).catch(() => {});

        // Show peek modal with the student's team summary BEFORE throwing
        // them to the results screen. They dismiss with "See Full Results".
        const myTeam = (msg.teams || []).find(t => t.id === APP.teamId);
        showGameOverPeek(myTeam);
    }
}

function buildAllGamesData(stateData, currentTeams) {
    const games = [];
    const history = stateData.game_history || [];
    // Historical games
    for (const entry of history) {
        // Teams can be reshuffled between games: the server names the student's team.
        const teamId = entry.own_team_id || APP.teamId;
        const rd = entry.rounds_data && teamId ? entry.rounds_data[teamId] : null;
        const ts = (entry.teams_summary || []).find(t => t.id === teamId);
        if (rd || ts) {
            games.push({
                gameNum: entry.game_num || (games.length + 1),
                roleData: rd,
                team: ts,
                totalRounds: entry.total_rounds,
            });
        }
    }
    // Current game
    const currentRd = stateData.rounds_data && APP.teamId ? stateData.rounds_data[APP.teamId] : null;
    const currentTeam = (currentTeams || []).find(t => t.id === APP.teamId);
    if (currentRd || currentTeam) {
        games.push({
            gameNum: games.length + 1,
            roleData: currentRd,
            team: currentTeam,
            totalRounds: stateData.total_rounds,
        });
    }
    return games;
}

function renderThisGamePerformance(teams, bodyId, cardId, labelId, gameNum) {
    const body = document.getElementById(bodyId);
    const card = document.getElementById(cardId);
    const label = document.getElementById(labelId);
    if (!body || !card || !teams || !teams.length) return;
    if (label) label.textContent = `(Game ${gameNum})`;
    card.style.display = '';
    const sorted = [...teams].sort((a, b) => teamScore(a) - teamScore(b));
    body.innerHTML = sorted.map((team, i) => {
        const rolesHtml = team.roles.map(r =>
            `<div class="flex justify-between" style="padding:3px 0;font-size:14px">
                <span><span class="role-badge ${r.role}">${r.role}</span> ${escapeHtml(r.player_name)}</span>
                <strong>${roleScore(r).toFixed(2)} EUR</strong>
            </div>`
        ).join('');
        const isMe = team.id === APP.teamId;
        return `<div class="card mb-12" style="box-shadow:none;border:1px solid var(--border);${isMe ? 'background:#FEFCF3' : ''}">
            <div class="flex justify-between items-center mb-8">
                <strong>${escapeHtml(team.name)}</strong>
                <span style="color:#E67E22;font-weight:800;font-size:18px">${teamScore(team).toFixed(2)} EUR</span>
            </div>
            ${rolesHtml}
        </div>`;
    }).join('');
}

// ── Game-Over Peek (brief team summary before results screen) ──
function showGameOverPeek(team) {
    const modal = document.getElementById('gameOverPeekModal');
    const body = document.getElementById('gameOverPeekBody');
    if (!modal || !body) {
        showScreen('screen-student-results');
        return;
    }
    if (!team) {
        body.innerHTML = '<p class="text-muted">Final results are ready.</p>';
    } else {
        const roleLines = team.roles.map(r =>
            `<div class="flex justify-between" style="padding:4px 0">
                <span><span class="role-badge ${r.role}">${r.role}</span> ${escapeHtml(r.player_name)}</span>
                <strong>${roleScore(r).toFixed(2)} EUR</strong>
            </div>`
        ).join('');
        body.innerHTML = `
            <div style="font-size:15px;margin-bottom:10px">
                <strong>${escapeHtml(team.name)}</strong> — total cost
                <span style="color:#E67E22;font-weight:800;font-size:20px">${teamScore(team).toFixed(2)} EUR</span>
            </div>
            ${roleLines}
            <p class="text-muted text-sm mt-12">You'll find the full round-by-round breakdown and AI reasoning on the next screen.</p>
        `;
    }
    modal.style.display = '';
}

function dismissGameOverPeek() {
    const modal = document.getElementById('gameOverPeekModal');
    if (modal) modal.style.display = 'none';
    showScreen('screen-student-results');
}

function renderFinalResults(teams) {
    const container = document.getElementById('finalLeaderboard');
    // Sort by score ascending (lower cost = better)
    const sorted = [...teams].sort((a, b) => teamScore(a) - teamScore(b));
    container.innerHTML = sorted.map((team, i) => {
        const rankClass = i === 0 ? 'gold' : i === 1 ? 'silver' : i === 2 ? 'bronze' : 'other';
        const maxCost = Math.max(...team.roles.map(r => roleScore(r)), 1);
        const rolesHtml = team.roles.map(r => {
            const c = roleScore(r);
            const pct = Math.min((c / maxCost) * 100, 100);
            return `<div class="bar-row">
                <div class="bar-label"><span class="role-badge ${r.role}">${r.role}</span> <span class="text-muted text-xs">${escapeHtml(r.player_name)}</span>${fallbackBadge(r.rounds)}</div>
                <div class="bar-track"><div class="bar-fill medium" style="width:${Math.max(pct, 8)}%">${c.toFixed(2)} EUR</div></div>
            </div>`;
        }).join('');

        return `<div class="leaderboard-item" onclick="(this.nextElementSibling||{}).classList && this.nextElementSibling.classList.toggle('open')">
            <div class="lb-rank ${rankClass}">${i+1}</div>
            <div class="lb-info">
                <div class="team-name">${escapeHtml(team.name)}</div>
                <div class="team-members">${team.roles.map(r => escapeHtml(r.player_name)).join(' · ')}</div>
            </div>
            <div class="lb-cost">${teamScore(team).toFixed(2)}<span class="unit">EUR Total</span></div>
        </div>
        <div class="lb-details">
            <div class="bar-chart">${rolesHtml}</div>
        </div>`;
    }).join('');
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
