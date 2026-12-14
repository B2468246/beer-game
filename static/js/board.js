// The animated supply-chain game board.
// Classic script: functions are global so inline onclick handlers can call them.

// ═══ GAME BOARD — Full SVG simulation ═══

function toggleFullscreen() {
    const b = document.getElementById('gameBoard');
    b.classList.toggle('fullscreen');
    const isFs = b.classList.contains('fullscreen');
    b.querySelector('.fullscreen-btn').textContent = isFs ? '✕ Exit Fullscreen (ESC)' : '⛶ Fullscreen';
    document.body.style.overflow = isFs ? 'hidden' : '';
}

// ESC key exits fullscreen
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        const b = document.getElementById('gameBoard');
        if (b && b.classList.contains('fullscreen')) toggleFullscreen();
    }
});

// ═══ Z3f GAME BOARD — update static SVG elements dynamically ═══

const SVG_NS = 'http://www.w3.org/2000/svg';
const XHTML_NS = 'http://www.w3.org/1999/xhtml';
const TRUCK_W = 84;
const TRUCK_H = 52;

// Building positions in SVG coordinates (matching the static SVG)
const BUILDING_POS = {
    Retailer:     { x: 380,  y: 280 },
    Wholesaler:   { x: 1420, y: 280 },
    Distributor:  { x: 380,  y: 780 },
    Manufacturer: { x: 1420, y: 780 },
    Customer:     { x: 170,  y: 420 },
};

// Info card positions: two layouts
// SOLO layout (all 4 roles): 2x2 grid in the center of the board
const CARD_POS_SOLO = {
    Retailer:     { x: 520,  y: 80,  w: 210, h: 200 },
    Wholesaler:   { x: 1080, y: 80,  w: 210, h: 200 },
    Distributor:  { x: 520,  y: 500, w: 210, h: 200 },
    Manufacturer: { x: 1080, y: 500, w: 210, h: 200 },
};
// SINGLE role layout: one card prominently placed near the player's building
const CARD_POS_SINGLE = {
    Retailer:     { x: 500,  y: 100, w: 240, h: 230 },
    Wholesaler:   { x: 1080, y: 100, w: 240, h: 230 },
    Distributor:  { x: 500,  y: 500, w: 240, h: 230 },
    Manufacturer: { x: 1080, y: 500, w: 240, h: 230 },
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

function _renderTrucksAtProgress(progress) {
    if (!_cachedTruckData) return;
    const { segments, customerShipped, role } = _cachedTruckData;

    const trucksG = document.getElementById('trucks');
    const labelsG = document.getElementById('truck-labels');
    if (!trucksG || !labelsG) return;
    trucksG.textContent = '';
    labelsG.textContent = '';

    // Render trucks on segments 0-2
    segments.forEach(seg => {
        const path = document.getElementById(seg.pathId);
        if (!path) return;
        const pathLen = path.getTotalLength();
        const pipeArr = seg.pipelineDetail || [];
        const slotCount = pipeArr.length;
        if (slotCount === 0) return;

        pipeArr.forEach((units, slotIdx) => {
            const frac = (slotIdx + progress) / slotCount;
            const clamped = Math.max(0.001, Math.min(0.999, frac));

            const pt = path.getPointAtLength(pathLen * clamped);
            const aheadLen = Math.min(pathLen, pathLen * clamped + 0.6);
            const pt2 = path.getPointAtLength(aheadLen);
            let angle = Math.atan2(pt2.y - pt.y, pt2.x - pt.x) * 180 / Math.PI;

            // Keep trucks right-side up with horizontal flip for leftward movement
            let displayAngle = angle;
            let flipX = 1;
            if (angle > 90 || angle < -90) {
                displayAngle = angle + 180;
                if (displayAngle > 180) displayAngle -= 360;
                flipX = -1;
            }

            // Truck element
            const g = document.createElementNS(SVG_NS, 'g');
            g.setAttribute('transform',
                `translate(${pt.x.toFixed(2)},${pt.y.toFixed(2)}) rotate(${displayAngle.toFixed(2)}) scale(${flipX},1)`);
            g.setAttribute('filter', 'url(#truckShadow)');
            const use = document.createElementNS(SVG_NS, 'use');
            use.setAttribute('href', '#truck');
            use.setAttribute('x', -TRUCK_W / 2);
            use.setAttribute('y', -TRUCK_H / 2);
            use.setAttribute('width', TRUCK_W);
            use.setAttribute('height', TRUCK_H);
            g.appendChild(use);
            trucksG.appendChild(g);

            // Label in screen-space (always upright)
            const lblG = document.createElementNS(SVG_NS, 'g');
            lblG.setAttribute('transform', `translate(${pt.x.toFixed(2)},${(pt.y - 38).toFixed(2)})`);
            const bg = document.createElementNS(SVG_NS, 'rect');
            bg.setAttribute('x', '-15'); bg.setAttribute('y', '-11');
            bg.setAttribute('width', '30'); bg.setAttribute('height', '17');
            bg.setAttribute('rx', '4');
            bg.setAttribute('class', 'truck-label-bg');
            lblG.appendChild(bg);
            const txt = document.createElementNS(SVG_NS, 'text');
            txt.setAttribute('x', '0'); txt.setAttribute('y', '2');
            txt.setAttribute('class', 'truck-label');
            txt.textContent = units;
            lblG.appendChild(txt);
            labelsG.appendChild(lblG);
        });
    });

    // Seg 3: Customer exit - single truck with Retailer's shipped amount
    if (customerShipped != null) {
        const path = document.getElementById('segPath-3');
        if (path) {
            const pathLen = path.getTotalLength();
            const clamped = Math.max(0.001, Math.min(0.999, progress * 0.8 + 0.1));
            const pt = path.getPointAtLength(pathLen * clamped);
            const aheadLen = Math.min(pathLen, pathLen * clamped + 0.6);
            const pt2 = path.getPointAtLength(aheadLen);
            let angle = Math.atan2(pt2.y - pt.y, pt2.x - pt.x) * 180 / Math.PI;
            let displayAngle = angle;
            let flipX = 1;
            if (angle > 90 || angle < -90) {
                displayAngle = angle + 180;
                if (displayAngle > 180) displayAngle -= 360;
                flipX = -1;
            }

            const g = document.createElementNS(SVG_NS, 'g');
            g.setAttribute('transform',
                `translate(${pt.x.toFixed(2)},${pt.y.toFixed(2)}) rotate(${displayAngle.toFixed(2)}) scale(${flipX},1)`);
            g.setAttribute('filter', 'url(#truckShadow)');
            const use = document.createElementNS(SVG_NS, 'use');
            use.setAttribute('href', '#truck');
            use.setAttribute('x', -TRUCK_W / 2);
            use.setAttribute('y', -TRUCK_H / 2);
            use.setAttribute('width', TRUCK_W);
            use.setAttribute('height', TRUCK_H);
            g.appendChild(use);
            trucksG.appendChild(g);

            const lblG = document.createElementNS(SVG_NS, 'g');
            lblG.setAttribute('transform', `translate(${pt.x.toFixed(2)},${(pt.y - 38).toFixed(2)})`);
            const bg = document.createElementNS(SVG_NS, 'rect');
            bg.setAttribute('x', '-15'); bg.setAttribute('y', '-11');
            bg.setAttribute('width', '30'); bg.setAttribute('height', '17');
            bg.setAttribute('rx', '4');
            bg.setAttribute('class', 'truck-label-bg');
            lblG.appendChild(bg);
            const txt = document.createElementNS(SVG_NS, 'text');
            txt.setAttribute('x', '0'); txt.setAttribute('y', '2');
            txt.setAttribute('class', 'truck-label');
            txt.textContent = customerShipped;
            lblG.appendChild(txt);
            labelsG.appendChild(lblG);
        }
    }
}

// Main render function — updates the static Z3f SVG with live game data
function renderGameBoard(roleData, round, totalRounds, teamsSummary) {
    const role = APP.activeRole;
    const svg = document.getElementById('gameSvg');
    if (!svg) return;

    const myTeam = teamsSummary ? teamsSummary.find(t => t.id === APP.teamId) : null;
    const playerNames = {};
    if (myTeam) for (const r of myTeam.roles) playerNames[r.role] = r.player_name;

    const stages = ['Manufacturer', 'Distributor', 'Wholesaler', 'Retailer'];
    const stageData = {};
    for (const s of stages) {
        const rds = roleData[s] || [];
        stageData[s] = { last: rds[rds.length - 1] || null };
    }

    // ── Update building opacity and station labels ──
    stages.forEach(s => {
        const buildingG = document.getElementById(`building-${s}`);
        if (buildingG) {
            const isMe = s === role;
            buildingG.setAttribute('opacity', isMe ? '1' : '0.45');
        }
        // Update station label with player name
        const labelEl = document.getElementById(`label-${s}`);
        if (labelEl) {
            const displayName = s === 'Manufacturer' ? 'Factory' : s;
            const pName = playerNames[s] || '';
            labelEl.textContent = pName ? `${displayName} ` : displayName;
            if (pName) {
                const tspan = document.createElementNS(SVG_NS, 'tspan');
                tspan.setAttribute('class', 'player');
                tspan.textContent = `\u00B7 ${pName}`;
                labelEl.appendChild(tspan);
            }
        }
    });

    // Customer building opacity
    const custG = document.getElementById('building-Customer');
    if (custG) {
        custG.setAttribute('opacity', role === 'Retailer' ? '1' : '0.45');
    }

    // ── Update info cards (only show for player's own roles) ──
    const cardsG = document.getElementById('info-cards');
    if (cardsG) {
        cardsG.textContent = '';
        // Determine which roles this player controls
        const myRoles = APP.roles || [];
        const isSolo = myRoles.length === 4; // player controls all 4 roles

        // Pick the right card layout
        const cardLayout = isSolo ? CARD_POS_SOLO : CARD_POS_SINGLE;

        stages.forEach(s => {
            const cp = cardLayout[s];
            if (!cp) return;
            const isMe = s === role;

            // Only show info card for player's own roles
            // If solo (all 4 agents), show all; otherwise only the active role
            if (!isSolo && !myRoles.includes(s)) return;

            const d = stageData[s].last;

            const fo = document.createElementNS(SVG_NS, 'foreignObject');
            fo.setAttribute('x', cp.x);
            fo.setAttribute('y', cp.y);
            fo.setAttribute('width', cp.w);
            fo.setAttribute('height', cp.h);
            // If solo, dim non-active cards slightly
            fo.setAttribute('opacity', (!isSolo || isMe) ? '1' : '0.7');

            const div = document.createElementNS(XHTML_NS, 'div');
            div.setAttribute('xmlns', XHTML_NS);
            div.className = 'info-card';

            const displayRole = s === 'Manufacturer' ? 'Factory' : s;
            const roleClass = s === 'Manufacturer' ? 'Manufacturer' : s;
            const stock = d ? d.inventory : 12;
            const backlog = d ? d.backlog : 0;
            const pipeline = d ? d.pipeline : 0;
            const demand = d ? d.demand : '-';
            const shipped = d ? (d.shipped != null ? d.shipped : d.outgoing || '-') : '-';
            const cost = d ? d.cumulative_cost.toFixed(2) : '0.00';
            const order = d ? d.order : '-';

            // For Retailer show Demand, for others show Outgoing/Shipped
            const demandLabel = s === 'Retailer' ? 'Demand' : 'Outgoing';
            const demandVal = s === 'Retailer' ? demand : shipped;

            div.innerHTML = `
                <div class="role ${roleClass}">${displayRole}</div>
                <div class="row"><span class="label">Stock</span><span class="val">${stock}</span></div>
                <div class="row bl"><span class="label">Backlog</span><span class="val" data-warn="${backlog > 0 ? 1 : 0}">${backlog}</span></div>
                <div class="row"><span class="label">Pipeline</span><span class="val">${s === 'Manufacturer' ? '\u2014' : pipeline}</span></div>
                <div class="divider"></div>
                <div class="row"><span class="label">${demandLabel}</span><span class="val">${demandVal}</span></div>
                <div class="row cost"><span class="label">Cost</span><span class="val">${cost}</span></div>
                <div class="row"><span class="label">Order</span><span class="val" style="font-weight:800;color:#E67E22">${order}</span></div>
            `;
            fo.appendChild(div);
            cardsG.appendChild(fo);
        });
    }

    // ── Week badge inside SVG ──
    const weekG = document.getElementById('week-badge-g');
    if (weekG) {
        weekG.innerHTML = `
            <rect x="30" y="20" width="180" height="44" rx="14" fill="rgba(255,255,255,0.92)"
                  stroke="#C9B889" stroke-width="1.5" filter="url(#softShadow)"/>
            <text x="120" y="48" text-anchor="middle" font-size="15" font-weight="700" fill="#1C2633"
                  font-family="-apple-system,BlinkMacSystemFont,sans-serif">
                Week <tspan font-size="22" font-weight="800" fill="#C8651A">${round}</tspan> / ${totalRounds}
            </text>
        `;
    }

    // ── Prepare truck data and animate ──
    const truckSegments = SEG_ROLE_MAP.map(seg => {
        const d = stageData[seg.role] ? stageData[seg.role].last : null;
        return {
            pathId: seg.pathId,
            pipelineDetail: d && d.pipeline_detail ? d.pipeline_detail : [],
        };
    });

    // Customer exit truck: Retailer's shipped amount
    const retailerLast = stageData.Retailer ? stageData.Retailer.last : null;
    const customerShipped = retailerLast ? (retailerLast.shipped != null ? retailerLast.shipped : null) : null;

    _cachedTruckData = {
        segments: truckSegments,
        customerShipped: customerShipped,
        role: role,
    };

    // Animate trucks from 0 to 1
    animateTrucksIn();

    // ── Speech bubble for AI reasoning ──
    if (round > 0 && stageData[role] && stageData[role].last && stageData[role].last.reasoning) {
        const reasoning = stageData[role].last.reasoning;
        const short = reasoning.length > 120 ? reasoning.substring(0, 120) + '...' : reasoning;
        const bubble = document.createElement('div');
        bubble.className = 'speech-bubble';
        const bp = BUILDING_POS[role];
        if (bp) {
            const boardEl = document.getElementById('gameBoard');
            bubble.style.left = (bp.x / 1800 * 100) + '%';
            bubble.style.bottom = (100 - bp.y / 1000 * 100 + 5) + '%';
            bubble.textContent = short;
            boardEl.querySelectorAll('.speech-bubble').forEach(b => b.remove());
            boardEl.appendChild(bubble);
            setTimeout(() => bubble.remove(), 4000);
        }
    }
}
