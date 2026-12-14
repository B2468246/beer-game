// Student: every game of the own team week by week, and what its AI agents said.
// Classic script: functions are global so inline onclick handlers can call them.

// Charts of a game group, drawn when the group is first opened (a hidden canvas has
// no size): {groupId: {roleData, team}}.
const pendingTeamCharts = {};

function renderStudentTeamSummary(games) {
    const body = document.getElementById('studentTeamSummaryBody');
    if (!body) return;
    body.innerHTML = games.filter(g => g.team)
        .map(g => renderGameGroup('team', g.gameNum, renderTeamGameInner(g.gameNum, g.team)))
        .join('');
    games.forEach(g => {
        if (g.team) pendingTeamCharts[`team-game-${g.gameNum}`] = { roleData: g.roleData, team: g.team };
    });
}

// Line colors of the four stages, dark enough to read on white.
const ROLE_COLORS = { Retailer: '#C4501F', Wholesaler: '#2E7D32', Distributor: '#1565C0', Factory: '#7B1FA2' };
const CUSTOMER_COLOR = '#5F6B76';

function roleLegendHtml() {
    return ROLES.map(r => `<div class="chart-legend-item"><span class="chart-legend-dot" style="background:${ROLE_COLORS[r]}"></span> ${r}</div>`).join('');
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
                <canvas id="chartTeamOrders-g${gameNum}" class="chart-canvas" role="img"
                        aria-label="Line chart of the orders of every stage and the customer demand, by week. The tables below have the same numbers."></canvas>
                <div class="chart-legend">${roleLegendHtml()}
                    <div class="chart-legend-item"><span class="chart-legend-dot" style="background:${CUSTOMER_COLOR}"></span> Customer demand</div>
                </div>
            </div>
            <div class="chart-container">
                <h3>Cost so far per role</h3>
                <canvas id="chartTeamRoles-g${gameNum}" class="chart-canvas" role="img"
                        aria-label="Line chart of the cost so far of every stage, by week. The tables below have the same numbers."></canvas>
                <div class="chart-legend">${roleLegendHtml()}</div>
            </div>
        </div>

        <div class="chart-container">
            <h3>Bullwhip effect per stage</h3>
            <canvas id="chartBullwhip-g${gameNum}" class="chart-canvas short" role="img"
                    aria-label="Bar chart of the bullwhip ratio of every stage: ${ROLES.map(r => `${r} ${bullwhipText(team, r)}`).join(', ')}"></canvas>
        </div>

        <div class="team-box">
            <h3>Team overview</h3>
            <div class="mt-8">${overview}</div>
        </div>

        <div class="mt-16">${renderTeamSummaryTables(team)}</div>
    `;
}

function bullwhipText(team, role) {
    const seat = team.roles.find(r => r.role === role);
    return seat && seat.bullwhip != null ? seat.bullwhip.toFixed(2) : 'n/a';
}

function drawTeamChartsForGame(gameNum, roleData, team) {
    if (!roleData) return;
    const weeks = Math.max(...ROLES.map(r => (roleData[r] || []).length), 0);
    const customer = (roleData.Retailer || []).map(r => r.demand);
    drawLineChart(`chartTeamOrders-g${gameNum}`, [
        ...ROLES.map(r => ({ data: (roleData[r] || []).map(x => x.order), color: ROLE_COLORS[r] })),
        { data: customer, color: CUSTOMER_COLOR },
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

// ── One collapsible block per game (team summary and reasoning archive) ──
function renderGameGroup(prefix, gameNum, innerHtml) {
    const gid = `${prefix}-game-${gameNum}`;
    return `<div class="game-group">
        <button class="game-group-head" aria-expanded="false" onclick="toggleGameGroup(this, '${gid}')">
            <strong>Game ${gameNum}</strong>
            <span class="disclosure-mark" aria-hidden="true"></span>
        </button>
        <div class="game-group-body" hidden>${innerHtml}</div>
    </div>`;
}

// The team charts are drawn the first time a game group is opened.
function toggleGameGroup(button, gid) {
    const opened = toggleNext(button);
    const pending = pendingTeamCharts[gid];
    if (opened && pending) {
        delete pendingTeamCharts[gid];
        const gameNum = parseInt(gid.split('-').pop(), 10);
        requestAnimationFrame(() => drawTeamChartsForGame(gameNum, pending.roleData, pending.team));
    }
}
