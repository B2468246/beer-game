// Student: round-by-round team summary and reasoning archive.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Student team-summary card (round-by-round, collapsible) ──
function toggleStudentTeamSummary() {
    const body = document.getElementById('studentTeamSummaryBody');
    const arrow = document.getElementById('studentTeamSummaryToggle');
    if (!body) return;
    const open = body.style.display !== 'none';
    body.style.display = open ? 'none' : '';
    if (arrow) arrow.innerHTML = open ? '&#9656;' : '&#9662;';
}

// Pending chart draws, keyed by game-group id. Filled by
// renderStudentTeamSummary; drained by toggleGameGroup on expand so
// canvases only draw once they have real layout dimensions.
window.__pendingTeamCharts = window.__pendingTeamCharts || {};

function renderStudentTeamSummary(team, roleData, totalRounds, allGames) {
    const body = document.getElementById('studentTeamSummaryBody');
    if (!body) return;

    // Support multi-game: allGames is an array of {gameNum, team, roleData, totalRounds}
    const games = allGames || [{ gameNum: 1, team, roleData, totalRounds }];

    body.innerHTML = games.map(g => {
        if (!g.team) return '';
        const inner = renderTeamGameInner(g.gameNum, g.team);
        return renderGameGroup('team', g.gameNum, inner);
    }).join('');

    // Stash data per game so the charts can be drawn when the game
    // group is expanded (canvases inside a hidden block have zero size).
    games.forEach(g => {
        if (!g.team) return;
        window.__pendingTeamCharts[`team-game-${g.gameNum}`] = {
            roleData: g.roleData,
            totalRounds: g.totalRounds,
            team: g.team,
        };
    });
}

function renderTeamGameInner(gameNum, team) {
    const overview = team.roles.map(r =>
        `<div class="team-cost-row">
            <span><span class="role-badge ${r.role}">${r.role}</span> ${escapeHtml(r.player_name)}</span>
            <span class="cost-cell">${roleScore(r).toFixed(2)} EUR</span>
        </div>`
    ).join('') + `<div class="team-cost-total">
        <span>Total Team Cost</span><span class="value">${teamScore(team).toFixed(2)} EUR</span>
    </div>`;

    return `
        <div class="charts-row">
            <div class="chart-container">
                <h3>Team Cumulative Costs (per role)</h3>
                <canvas id="chartTeamRoles-g${gameNum}" class="chart-canvas"></canvas>
                <div class="chart-legend">
                    <div class="chart-legend-item"><div class="chart-legend-dot" style="background:#FF7043"></div> Retailer</div>
                    <div class="chart-legend-item"><div class="chart-legend-dot" style="background:#66BB6A"></div> Wholesaler</div>
                    <div class="chart-legend-item"><div class="chart-legend-dot" style="background:#42A5F5"></div> Distributor</div>
                    <div class="chart-legend-item"><div class="chart-legend-dot" style="background:#AB47BC"></div> Manufacturer</div>
                </div>
            </div>
            <div class="chart-container">
                <h3>Team Total Cumulative Cost</h3>
                <canvas id="chartTeamTotal-g${gameNum}" class="chart-canvas"></canvas>
                <div class="chart-legend">
                    <div class="chart-legend-item"><div class="chart-legend-dot" style="background:#E67E22"></div> Your Team (all 4 roles)</div>
                </div>
            </div>
        </div>

        <div class="chart-container mt-16">
            <h3>Bullwhip Effect per Stage</h3>
            <p class="text-muted" style="font-size:12px;margin-bottom:8px">
                Bullwhip = Var(Orders) / Var(Demand) &nbsp;&mdash;&nbsp; values &gt; 1 mean the stage amplifies demand variability.
            </p>
            <canvas id="chartBullwhip-g${gameNum}" class="chart-canvas" style="height:180px"></canvas>
        </div>

        <div class="card mt-16" style="box-shadow:none;border:1px solid var(--border)">
            <h3>Team Overview</h3>
            <div class="mt-8">${overview}</div>
        </div>

        <div class="mt-16">${renderTeamSummaryTables(team)}</div>
    `;
}

function drawTeamChartsForGame(gameNum, roleData, totalRounds) {
    if (!roleData) return;
    const total = totalRounds || Math.max(
        ...Object.values(roleData).map(rs => (rs || []).length), 0
    );
    const ROLE_COLORS = { Retailer: '#FF7043', Wholesaler: '#66BB6A', Distributor: '#42A5F5', Manufacturer: '#AB47BC' };
    const teamRoleDatasets = Object.keys(ROLE_COLORS).map(rn => ({
        data: (roleData[rn] || []).map(r => r.cumulative_cost),
        color: ROLE_COLORS[rn], fill: false,
    }));
    drawLineChart(`chartTeamRoles-g${gameNum}`, teamRoleDatasets, total);

    const nRounds = Math.max(...Object.values(roleData).map(rs => (rs || []).length), 0);
    const teamTotal = [];
    for (let i = 0; i < nRounds; i++) {
        let sum = 0;
        for (const rn of Object.keys(ROLE_COLORS)) {
            const rs = roleData[rn] || [];
            if (rs[i]) sum += rs[i].cumulative_cost;
        }
        teamTotal.push(sum);
    }
    drawLineChart(`chartTeamTotal-g${gameNum}`, [{ data: teamTotal, color: '#E67E22', fill: true }], total);
    drawBullwhipChart(`chartBullwhip-g${gameNum}`, roleData);
}

function renderTeamSummaryTables(team) {
    const ROLES_ORDER = ['Retailer', 'Wholesaler', 'Distributor', 'Manufacturer'];
    const roles = ROLES_ORDER
        .map(r => team.roles.find(x => x.role === r))
        .filter(r => r && (r.rounds || []).length);
    if (!roles.length) return '<p class="text-muted">No round data.</p>';

    let html = `<div class="team-summary-head">
        <strong>${escapeHtml(team.name)}</strong>
        <span class="team-summary-total">Total ${teamScore(team).toFixed(2)} EUR</span>
    </div>`;

    for (const r of roles) {
        const rounds = r.rounds || [];
        const rows = rounds.map((rd, i) => `
            <tr>
                <td class="num">${i + 1}</td>
                <td class="num">${rd.demand}</td>
                <td class="num"><strong>${rd.order}</strong></td>
                <td class="num">${rd.inventory}</td>
                <td class="num">${rd.backlog}</td>
                <td class="num">${rd.pipeline}</td>
                <td class="num">${rd.cost.toFixed(2)}</td>
            </tr>`).join('');
        html += `<div class="team-role-block">
            <div class="team-role-head">
                <span class="role-badge ${r.role}">${r.role}</span>
                <span class="team-role-name">${escapeHtml(r.player_name)}</span>
                <span class="team-role-cost">${roleScore(r).toFixed(2)} EUR</span>
            </div>
            <div class="team-role-table-wrap">
            <table class="team-summary-table">
                <thead><tr>
                    <th>Round</th><th>Demand</th><th>Order</th>
                    <th>Stock</th><th>Backlog</th><th>Pipeline</th><th>Cost</th>
                </tr></thead>
                <tbody>${rows}</tbody>
            </table>
            </div>
        </div>`;
    }
    return html;
}

function toggleReasoningArchive() {
    const body = document.getElementById('reasoningArchiveBody');
    const arrow = document.getElementById('reasoningArchiveToggle');
    if (!body) return;
    const open = body.style.display !== 'none';
    body.style.display = open ? 'none' : '';
    if (arrow) arrow.innerHTML = open ? '&#9656;' : '&#9662;';
}

function renderReasoningArchive(roleData, allGames) {
    const body = document.getElementById('reasoningArchiveBody');
    if (!body) return;
    const ROLES_ORDER = ['Retailer', 'Wholesaler', 'Distributor', 'Manufacturer'];

    function buildGameReasoning(rd, gameNum) {
        if (!rd) return '';
        const roles = ROLES_ORDER.filter(r => rd[r] && rd[r].length);
        if (!roles.length) return '';
        const maxRound = Math.max(...roles.map(r => rd[r].length));
        let inner = '';
        for (let i = 0; i < maxRound; i++) {
            inner += `<div class="reasoning-round"><div class="reasoning-round-head">Round ${i + 1}</div>`;
            for (const role of roles) {
                const r = rd[role][i];
                if (!r) continue;
                const reasoning = (r.reasoning || '').toString();
                inner += `<div class="reasoning-entry">
                    <div class="reasoning-role"><span class="role-badge ${role.toLowerCase()}">${role}</span> ordered <strong>${r.order}</strong></div>
                    <div class="reasoning-text">${escapeHtml(reasoning)}</div>
                </div>`;
            }
            inner += '</div>';
        }
        return renderGameGroup('reas', gameNum, inner);
    }

    if (allGames && allGames.length) {
        body.innerHTML = allGames.map(g => buildGameReasoning(g.roleData, g.gameNum)).join('');
    } else if (roleData) {
        body.innerHTML = buildGameReasoning(roleData, 1);
    } else {
        body.innerHTML = '<p class="text-muted">No reasoning recorded.</p>';
    }
}

// ── Game-level collapsible group (shared by reasoning archive + team summary) ──
function renderGameGroup(prefix, gameNum, innerHtml) {
    const gid = `${prefix}-game-${gameNum}`;
    return `<div class="game-group">
        <div class="game-group-head" onclick="toggleGameGroup('${gid}')">
            <strong>Game ${gameNum}</strong>
            <span class="overview-toggle" id="${gid}-tog">▸</span>
        </div>
        <div class="game-group-body" id="${gid}-body" style="display:none">${innerHtml}</div>
    </div>`;
}

function toggleGameGroup(gid) {
    const b = document.getElementById(`${gid}-body`);
    const t = document.getElementById(`${gid}-tog`);
    if (!b) return;
    const open = b.style.display !== 'none';
    b.style.display = open ? 'none' : '';
    if (t) t.textContent = open ? '▸' : '▾';
    // Draw the team charts the first time the group is expanded. Canvases
    // need real layout dimensions, so this must happen AFTER display flips.
    if (!open && window.__pendingTeamCharts && window.__pendingTeamCharts[gid]) {
        const p = window.__pendingTeamCharts[gid];
        const gameNum = parseInt(gid.split('-').pop(), 10);
        requestAnimationFrame(() => drawTeamChartsForGame(gameNum, p.roleData, p.totalRounds));
    }
}
