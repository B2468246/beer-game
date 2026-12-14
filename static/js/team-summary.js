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

function renderStudentTeamSummary(games) {
    const body = document.getElementById('studentTeamSummaryBody');
    if (!body) return;
    body.innerHTML = games.filter(g => g.team)
        .map(g => renderGameGroup('team', g.gameNum, renderTeamGameInner(g.gameNum, g.team)))
        .join('');
    // Charts are drawn when the game group is opened (hidden canvases have no size).
    games.forEach(g => {
        if (g.team) window.__pendingTeamCharts[`team-game-${g.gameNum}`] = { roleData: g.roleData, team: g.team };
    });
}

const ROLE_COLORS = { Retailer: '#FF7043', Wholesaler: '#66BB6A', Distributor: '#42A5F5', Factory: '#AB47BC' };

function roleLegendHtml() {
    return ROLES.map(r => `<div class="chart-legend-item"><div class="chart-legend-dot" style="background:${ROLE_COLORS[r]}"></div> ${r}</div>`).join('');
}

function renderTeamGameInner(gameNum, team) {
    const overview = team.roles.map(r =>
        `<div class="team-cost-row">
            <span><span class="role-badge ${r.role}">${r.role}</span> ${escapeHtml(r.player_name)}</span>
            <span class="cost-cell">${money(r.cost)}</span>
        </div>`
    ).join('') + `<div class="team-cost-total">
        <span>Team cost</span><span class="value">${money(team.total_cost)}</span>
    </div>`;

    return `
        <div class="charts-row">
            <div class="chart-container">
                <h3>Orders of every stage</h3>
                <canvas id="chartTeamOrders-g${gameNum}" class="chart-canvas"></canvas>
                <div class="chart-legend">${roleLegendHtml()}
                    <div class="chart-legend-item"><div class="chart-legend-dot" style="background:#7F8C8D"></div> Customer demand</div>
                </div>
            </div>
            <div class="chart-container">
                <h3>Cost so far per role</h3>
                <canvas id="chartTeamRoles-g${gameNum}" class="chart-canvas"></canvas>
                <div class="chart-legend">${roleLegendHtml()}</div>
            </div>
        </div>

        <div class="chart-container mt-16">
            <h3>Bullwhip effect per stage</h3>
            <p class="text-muted" style="font-size:12px;margin-bottom:8px">
                Variance of the stage's orders divided by the variance of customer demand over the game.
                1 means no amplification; n/a when customer demand did not vary.
            </p>
            <canvas id="chartBullwhip-g${gameNum}" class="chart-canvas" style="height:180px"></canvas>
        </div>

        <div class="card mt-16" style="box-shadow:none;border:1px solid var(--border)">
            <h3>Team overview</h3>
            <div class="mt-8">${overview}</div>
        </div>

        <div class="mt-16">${renderTeamSummaryTables(team)}</div>
    `;
}

function drawTeamChartsForGame(gameNum, roleData, team) {
    if (!roleData) return;
    const weeks = Math.max(...ROLES.map(r => (roleData[r] || []).length), 0);
    const customer = (roleData.Retailer || []).map(r => r.demand);
    drawLineChart(`chartTeamOrders-g${gameNum}`, [
        ...ROLES.map(r => ({ data: (roleData[r] || []).map(x => x.order), color: ROLE_COLORS[r] })),
        { data: customer, color: '#7F8C8D' },
    ], weeks);
    drawLineChart(`chartTeamRoles-g${gameNum}`,
        ROLES.map(r => ({ data: (roleData[r] || []).map(x => x.cumulative_cost), color: ROLE_COLORS[r] })),
        weeks);
    drawBullwhipChart(`chartBullwhip-g${gameNum}`,
        Object.fromEntries(team.roles.map(r => [r.role, r.bullwhip])), ROLE_COLORS);
}

function renderTeamSummaryTables(team) {
    const roles = ROLES.map(r => team.roles.find(x => x.role === r)).filter(r => r && (r.rounds || []).length);
    if (!roles.length) return '<p class="text-muted">No weeks played.</p>';

    return roles.map(r => {
        const fields = seatFields(r.role);
        const head = `<tr><th>Week</th>${fields.map(([, label, help]) => `<th title="${escapeHtml(help)}">${label}</th>`).join('')}<th>Order</th><th>Week cost</th></tr>`;
        const rows = r.rounds.map(rd => {
            const view = recordView(rd);
            return `<tr><td class="num">${rd.round}</td>${fields.map(([key]) => `<td class="num">${seatValue(key, view)}</td>`).join('')}
                <td class="num"><strong>${rd.order}</strong>${orderNote(rd)}</td><td class="num">${money(rd.cost)}</td></tr>`;
        }).join('');
        return `<div class="team-role-block">
            <div class="team-role-head">
                <span class="role-badge ${r.role}">${r.role}</span>
                <span class="team-role-name">${escapeHtml(r.player_name)}</span>
                <span class="team-role-cost">${money(r.cost)}</span>
            </div>
            <div class="team-role-table-wrap">
                <table class="team-summary-table"><thead>${head}</thead><tbody>${rows}</tbody></table>
            </div>
        </div>`;
    }).join('');
}

function toggleReasoningArchive() {
    const body = document.getElementById('reasoningArchiveBody');
    const arrow = document.getElementById('reasoningArchiveToggle');
    if (!body) return;
    const open = body.style.display !== 'none';
    body.style.display = open ? 'none' : '';
    if (arrow) arrow.innerHTML = open ? '&#9656;' : '&#9662;';
}

// What each AI agent said, week by week. Hidden when no seat was played by an agent.
function renderReasoningArchive(games) {
    const card = document.getElementById('reasoningArchiveCard');
    const body = document.getElementById('reasoningArchiveBody');
    if (!body) return;
    const html = games.map(g => reasoningForGame(g.roleData, g.gameNum)).join('');
    if (card) card.style.display = html ? '' : 'none';
    body.innerHTML = html;
}

function reasoningForGame(roleData, gameNum) {
    if (!roleData) return '';
    const weeks = Math.max(...ROLES.map(r => (roleData[r] || []).length), 0);
    let inner = '';
    for (let i = 0; i < weeks; i++) {
        const entries = ROLES.map(role => [role, (roleData[role] || [])[i]])
            .filter(([, r]) => r && r.controller === 'ai')
            .map(([role, r]) => `<div class="reasoning-entry">
                <div class="reasoning-role"><span class="role-badge ${role}">${role}</span> ordered <strong>${r.order}</strong>${orderNote(r)}</div>
                <div class="reasoning-text">${escapeHtml(r.reasoning || '')}</div>
            </div>`).join('');
        if (entries) inner += `<div class="reasoning-round"><div class="reasoning-round-head">Week ${i + 1}</div>${entries}</div>`;
    }
    return inner ? renderGameGroup('reas', gameNum, inner) : '';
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
        requestAnimationFrame(() => drawTeamChartsForGame(gameNum, p.roleData, p.team));
    }
}
