// The animated supply-chain game board.
// Classic script: functions are global so inline onclick handlers can call them.

// Full screen shows the board alone; Esc or the button ends it.
function setFullscreen(on) {
    const board = document.getElementById('gameBoard');
    if (!board) return;
    board.classList.toggle('fullscreen', on);
    document.getElementById('fullscreenBtn').textContent = on ? 'Exit full screen (Esc)' : 'Full screen';
    document.body.style.overflow = on ? 'hidden' : '';
}

function toggleFullscreen() {
    setFullscreen(!document.getElementById('gameBoard').classList.contains('fullscreen'));
}

function exitFullscreen() {
    const board = document.getElementById('gameBoard');
    if (board && board.classList.contains('fullscreen')) setFullscreen(false);
}

document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') exitFullscreen();
});

// ═══ The board: static SVG buildings, cards, trucks and week badge drawn from the data ═══

const SVG_NS = 'http://www.w3.org/2000/svg';
const XHTML_NS = 'http://www.w3.org/1999/xhtml';
const TRUCK_W = 84;
const TRUCK_H = 52;

// Building positions in SVG coordinates (matching the static SVG)
const BUILDING_POS = {
    Retailer:     { x: 380,  y: 280 },
    Wholesaler:   { x: 1420, y: 280 },
    Distributor:  { x: 380,  y: 780 },
    Factory:      { x: 1420, y: 780 },
    Customer:     { x: 170,  y: 420 },
};

// Info card positions: two layouts
// SOLO layout (all 4 roles): 2x2 grid in the center of the board
const CARD_POS_SOLO = {
    Retailer:     { x: 520,  y: 80,  w: 210, h: 200 },
    Wholesaler:   { x: 1080, y: 80,  w: 210, h: 200 },
    Distributor:  { x: 520,  y: 500, w: 210, h: 200 },
    Factory:      { x: 1080, y: 500, w: 210, h: 200 },
};
// SINGLE role layout: one card prominently placed near the player's building
const CARD_POS_SINGLE = {
    Retailer:     { x: 500,  y: 100, w: 240, h: 230 },
    Wholesaler:   { x: 1080, y: 100, w: 240, h: 230 },
    Distributor:  { x: 500,  y: 500, w: 240, h: 230 },
    Factory:      { x: 1080, y: 500, w: 240, h: 230 },
};

// Road segment mapping:
// segPath-0: Factory(1420,780) -> Distributor(380,780)  = Distributor's pipeline_detail
// segPath-1: Distributor(380,780) -> Wholesaler(1420,280) = Wholesaler's pipeline_detail
// segPath-2: Wholesaler(1420,280) -> Retailer(380,280) = Retailer's pipeline_detail
// segPath-3: Retailer(380,280) -> Customer(170,420) = Retailer's shipped amount
const SEG_ROLE_MAP = [
    { pathId: 'segPath-0', role: 'Distributor' },
    { pathId: 'segPath-1', role: 'Wholesaler' },
    { pathId: 'segPath-2', role: 'Retailer' },
];

// Animation state
let _truckAnim = { progress: 1, rafId: null, startTime: null };

function animateTrucksIn() {
    if (_truckAnim.rafId) cancelAnimationFrame(_truckAnim.rafId);
    _truckAnim.progress = 0;
    _truckAnim.startTime = null;
    const DURATION = 3000; // ms

    function step(ts) {
        if (!_truckAnim.startTime) _truckAnim.startTime = ts;
        const elapsed = ts - _truckAnim.startTime;
        _truckAnim.progress = Math.min(1, elapsed / DURATION);
        // Ease out cubic
        _truckAnim.progress = 1 - Math.pow(1 - _truckAnim.progress, 3);
        _renderTrucksAtProgress(_truckAnim.progress);
        if (elapsed < DURATION) {
            _truckAnim.rafId = requestAnimationFrame(step);
        } else {
            _truckAnim.rafId = null;
        }
    }
    _truckAnim.rafId = requestAnimationFrame(step);
}

// Cache pipeline data for truck rendering during animation
let _cachedTruckData = null;

// One truck at fraction `frac` of a road, carrying `units`, with an upright label;
// without a label when the load is not shown (null: a teammate's road during play).
function drawTruck(trucksG, labelsG, path, frac, units) {
    const pathLen = path.getTotalLength();
    const clamped = Math.max(0.001, Math.min(0.999, frac));
    const pt = path.getPointAtLength(pathLen * clamped);
    const pt2 = path.getPointAtLength(Math.min(pathLen, pathLen * clamped + 0.6));
    const angle = Math.atan2(pt2.y - pt.y, pt2.x - pt.x) * 180 / Math.PI;
    // Keep trucks right side up: mirror them when they drive to the left.
    const leftward = angle > 90 || angle < -90;
    let displayAngle = leftward ? angle + 180 : angle;
    if (displayAngle > 180) displayAngle -= 360;

    const g = document.createElementNS(SVG_NS, 'g');
    g.setAttribute('transform',
        `translate(${pt.x.toFixed(2)},${pt.y.toFixed(2)}) rotate(${displayAngle.toFixed(2)}) scale(${leftward ? -1 : 1},1)`);
    g.setAttribute('filter', 'url(#truckShadow)');
    const use = document.createElementNS(SVG_NS, 'use');
    use.setAttribute('href', '#truck');
    use.setAttribute('x', -TRUCK_W / 2);
    use.setAttribute('y', -TRUCK_H / 2);
    use.setAttribute('width', TRUCK_W);
    use.setAttribute('height', TRUCK_H);
    g.appendChild(use);
    trucksG.appendChild(g);
    if (units == null) return;

    const label = document.createElementNS(SVG_NS, 'g');
    label.setAttribute('transform', `translate(${pt.x.toFixed(2)},${(pt.y - 38).toFixed(2)})`);
    const bg = document.createElementNS(SVG_NS, 'rect');
    bg.setAttribute('x', '-15'); bg.setAttribute('y', '-11');
    bg.setAttribute('width', '30'); bg.setAttribute('height', '17');
    bg.setAttribute('rx', '4');
    bg.setAttribute('class', 'truck-label-bg');
    label.appendChild(bg);
    const txt = document.createElementNS(SVG_NS, 'text');
    txt.setAttribute('x', '0'); txt.setAttribute('y', '2');
    txt.setAttribute('class', 'truck-label');
    txt.textContent = units;
    label.appendChild(txt);
    labelsG.appendChild(label);
}

function _renderTrucksAtProgress(progress) {
    if (!_cachedTruckData) return;
    const { segments, customerShipped } = _cachedTruckData;
    const trucksG = document.getElementById('trucks');
    const labelsG = document.getElementById('truck-labels');
    if (!trucksG || !labelsG) return;
    trucksG.textContent = '';
    labelsG.textContent = '';

    // One truck per week of transit on the three roads between the stages.
    segments.forEach(seg => {
        const path = document.getElementById(seg.pathId);
        const slots = seg.pipelineDetail || [];
        if (!path) return;
        slots.forEach((units, slot) => drawTruck(trucksG, labelsG, path, (slot + progress) / slots.length, units));
    });

    // The Retailer's shipment to the customers.
    const customerPath = document.getElementById('segPath-3');
    if (customerShipped != null && customerPath) {
        drawTruck(trucksG, labelsG, customerPath, progress * 0.8 + 0.1, customerShipped);
    }
}

// The figures on a stage's info card: the same labels as the order form and history.
const CARD_FIELDS = ['on_hand', 'backlog', 'in_transit', 'on_order', 'in_production', 'incoming_order', 'cost_so_far'];

// The last data the board was drawn with, so an opening order form can redraw the cards.
let _boardArgs = null;

// The last week the board shows, or null before the first one.
function boardWeek() {
    return _boardArgs ? _boardArgs.round : null;
}

// Draw the board for the latest completed week and animate the trucks.
function renderGameBoard(roleData, round, teamsSummary) {
    _boardArgs = { roleData, round, teamsSummary };
    refreshBoard();
    animateBoardTrucks(roleData);
    showReasoningBubble(roleData, round);
}

// Station labels, the player's info cards and the week badge. While an order form is
// open, the cards show that week's figures (the same numbers as the form).
function refreshBoard() {
    if (!_boardArgs) return;
    const { roleData, round, teamsSummary } = _boardArgs;
    const role = APP.activeRole;
    if (!document.getElementById('gameSvg')) return;

    const myTeam = teamsSummary ? teamsSummary.find(t => t.id === APP.teamId) : null;
    const playerNames = {};
    if (myTeam) for (const r of myTeam.roles) playerNames[r.role] = r.player_name;

    ROLES.forEach(s => {
        const buildingG = document.getElementById(`building-${s}`);
        if (buildingG) buildingG.setAttribute('opacity', s === role ? '1' : '0.45');
        const labelEl = document.getElementById(`label-${s}`);
        if (labelEl) {
            labelEl.textContent = s;
            if (playerNames[s]) {
                const tspan = document.createElementNS(SVG_NS, 'tspan');
                tspan.setAttribute('class', 'player');
                tspan.textContent = ` · ${playerNames[s]}`;
                labelEl.appendChild(tspan);
            }
        }
    });
    const custG = document.getElementById('building-Customer');
    if (custG) custG.setAttribute('opacity', role === 'Retailer' ? '1' : '0.45');

    const cardsG = document.getElementById('info-cards');
    if (cardsG) {
        cardsG.textContent = '';
        const myRoles = APP.roles || [];
        const cardLayout = myRoles.length === 4 ? CARD_POS_SOLO : CARD_POS_SINGLE;
        myRoles.forEach(s => {
            const cp = cardLayout[s];
            const rows = roleData[s] || [];
            const last = rows[rows.length - 1];
            const view = APP.openViews[s] || (last && 'inventory' in last ? recordView(last) : null);
            if (!cp || !view) return;
            // In an open week: the order placed for it, if any; otherwise last week's.
            const order = APP.openViews[s] ? APP.submittedOrders[s] : last.order;
            cardsG.appendChild(infoCard(s, view, order, cp, s === role));
        });
    }

    const openWeek = Object.keys(APP.openViews).length ? APP.openWeek : null;
    const weekG = document.getElementById('week-badge-g');
    if (weekG) {
        weekG.innerHTML = `
            <rect x="30" y="20" width="220" height="44" rx="14" fill="rgba(255,255,255,0.92)"
                  stroke="#C9B889" stroke-width="1.5" filter="url(#softShadow)"/>
            <text x="140" y="48" text-anchor="middle" font-size="18" font-weight="700" fill="#1C2633"
                  font-family="-apple-system,BlinkMacSystemFont,sans-serif"></text>`;
        weekG.querySelector('text').textContent = weekLabel(openWeek || round, APP.totalRounds);
    }
}

function infoCard(role, view, order, pos, active) {
    const fo = document.createElementNS(SVG_NS, 'foreignObject');
    fo.setAttribute('x', pos.x);
    fo.setAttribute('y', pos.y);
    fo.setAttribute('width', pos.w);
    fo.setAttribute('height', pos.h);
    fo.setAttribute('opacity', active ? '1' : '0.7');
    const div = document.createElementNS(XHTML_NS, 'div');
    div.setAttribute('xmlns', XHTML_NS);
    div.className = 'info-card';
    const rows = seatFields(role).filter(([key]) => CARD_FIELDS.includes(key)).map(([key, label]) => {
        const warn = key === 'backlog' && view.backlog > 0 ? 1 : 0;
        return `<div class="row${key === 'cost_so_far' ? ' cost' : ''}${key === 'backlog' ? ' bl' : ''}"><span class="label">${label}</span><span class="val" data-warn="${warn}">${seatValue(key, view)}</span></div>`;
    }).join('');
    div.innerHTML = `<div class="role ${role}">${role}</div>${rows}<div class="divider"></div>
        <div class="row"><span class="label">Order</span><span class="val order-val">${order == null ? '\u2014' : order}</span></div>`;
    fo.appendChild(div);
    return fo;
}

// Trucks on the roads, from the latest weekly records. During play a teammate's row
// carries only its trucks, without loads; the customer truck appears only for the
// Retailer, who is the only player who may see what customers receive.
function animateBoardTrucks(roleData) {
    const last = role => { const rows = roleData[role] || []; return rows[rows.length - 1] || null; };
    _cachedTruckData = {
        segments: SEG_ROLE_MAP.map(seg => {
            const d = last(seg.role);
            return { pathId: seg.pathId, pipelineDetail: d && d.pipeline_detail ? d.pipeline_detail : [] };
        }),
        customerShipped: last('Retailer') && last('Retailer').shipped != null ? last('Retailer').shipped : null,
    };
    animateTrucksIn();
}

// AI mode: the agent's reasoning of the week in a short bubble over its building.
function showReasoningBubble(roleData, round) {
    const role = APP.activeRole;
    const rows = roleData[role] || [];
    const last = rows[rows.length - 1];
    if (!round || !last || last.controller !== 'ai' || !last.reasoning) return;
    const bp = BUILDING_POS[role];
    const boardEl = document.getElementById('gameBoard');
    if (!bp || !boardEl) return;
    const bubble = document.createElement('div');
    bubble.className = 'speech-bubble';
    bubble.style.left = (bp.x / 1800 * 100) + '%';
    bubble.style.bottom = (100 - bp.y / 1000 * 100 + 5) + '%';
    bubble.textContent = last.reasoning.length > 120 ? last.reasoning.substring(0, 120) + '...' : last.reasoning;
    boardEl.querySelectorAll('.speech-bubble').forEach(b => b.remove());
    boardEl.appendChild(bubble);
    setTimeout(() => bubble.remove(), 4000);
}
