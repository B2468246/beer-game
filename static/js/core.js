// Shared app state, screen switching, the students' guide, API helpers and HTML escaping.
// Classic script: functions are global so inline onclick handlers can call them.
//
// Every string that comes from a user, the server or an AI agent goes into the page
// through textContent or escapeHtml(), never as raw HTML.

// ── State ──────────────────────────────────────────────
const APP = {
    isStudent: false,
    playerId: null,
    playerName: '',
    playerSecret: null,   // student: proves who they are; kept per session in localStorage
    sessionId: null,
    ws: null,
    roles: [],
    activeRole: null,
    teamId: null,
    teamName: '',         // student: name of the own team, shown while playing
    playMode: 'ai',
    totalRounds: null,    // the number of weeks; null for students when it is not shown
    openWeek: null,       // student: the week whose order form is open
    openViews: {},
    submittedOrders: {},  // student: the orders placed in the open week, by role        // student: {role: seat view} of the open week's order forms
    config: null,         // GET /api/config: sign-in needs, AI availability, limits
    accessCode: null,     // instructor: kept in sessionStorage for this tab only
    uiKey: null,          // instructor's own API key (self-hosting only): page memory only
    ai: null,             // AI availability of the open session (instructor)
    aiUsage: null,        // instructor: the last AI usage figures from the server
    sessionName: '',      // instructor: name of the open session, shown in the session bar
    paused: false,        // the running game is paused
    lockedIn: null,       // design phase: {locked, total} players who locked in
    guide: null,          // the students' guide for the session's settings (state.guide)
    socketRefusal: null,  // why the server refused the WebSocket, if it did
};

// ── Credentials kept in the browser ───────────────────
// Instructor: one owner token per session created in this browser.
function ownerTokens() {
    try { return JSON.parse(localStorage.getItem('beer_owner_tokens') || '{}'); }
    catch (e) { return {}; }
}
function saveOwnerTokens(tokens) {
    try { localStorage.setItem('beer_owner_tokens', JSON.stringify(tokens)); } catch (e) {}
}
function saveOwnerToken(sid, token) { saveOwnerTokens({ ...ownerTokens(), [sid]: token }); }
// The owner tokens for the requests without a session: the sessions list, sign-in and
// New session. With a valid one the server counts wrong access codes for this
// instructor, so guesses from a shared classroom address cannot block them. The server
// reads at most limits.max_owner_tokens of them, so the newest go first and no more are
// sent. Returns [session id, token] pairs.
function ownerTokensToSend() {
    const limits = (APP.config && APP.config.limits) || {};
    return Object.entries(ownerTokens()).reverse().slice(0, limits.max_owner_tokens || Infinity);
}
function ownerTokensHeader(entries = ownerTokensToSend()) {
    const tokens = entries.map(([, token]) => token).join(',');
    return tokens ? { 'X-Owner-Tokens': tokens } : {};
}
function forgetOwnerToken(sid) {
    const tokens = ownerTokens();
    delete tokens[sid];
    saveOwnerTokens(tokens);
}

// Student: {player_id, name, secret} per session.
function loadPlayerIdentity(sid) {
    try { return JSON.parse(localStorage.getItem(`beer_player:${sid}`) || 'null'); }
    catch (e) { return null; }
}
function usePlayerIdentity(sid, identity) {
    APP.playerId = identity ? identity.player_id : null;
    APP.playerName = identity ? identity.name : '';
    APP.playerSecret = identity ? identity.secret : null;
    try {
        if (identity) localStorage.setItem(`beer_player:${sid}`, JSON.stringify(identity));
        else localStorage.removeItem(`beer_player:${sid}`);
    } catch (e) {}
}

// ── Screens ────────────────────────────────────────────
// Instructor screens of an open session; they show the session bar with a way back.
const SESSION_SCREENS = new Set(['screen-lobby', 'screen-prof-designing', 'screen-prof-playing',
                                 'screen-prof-results', 'screen-prof-overview']);

// A new screen opens at its top; showing the same screen again keeps the scroll position.
function showScreen(id) {
    const changed = activeScreenId() !== id;
    document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
    const el = document.getElementById(id);
    if (el) el.classList.add('active');
    if (changed) window.scrollTo(0, 0);

    const bar = document.getElementById('sessionBar');
    if (bar) {
        const show = !APP.isStudent && SESSION_SCREENS.has(id);
        bar.style.display = show ? '' : 'none';
        document.getElementById('sessionBarName').textContent = show ? APP.sessionName : '';
    }
    if (id !== 'screen-student-playing') exitFullscreen();
}

// One colored badge per role, e.g. for a player who plays two stages.
function roleBadges(roles) {
    return roles.map(role => `<span class="role-badge ${role}">${role}</span>`).join('');
}

function activeScreenId() {
    const el = document.querySelector('.screen.active');
    return el ? el.id : null;
}

// Disclosure buttons (aria-expanded) that show and hide the element they control.
function toggleDisclosure(button) {
    const open = button.getAttribute('aria-expanded') !== 'true';
    button.setAttribute('aria-expanded', String(open));
    const body = document.getElementById(button.getAttribute('aria-controls'));
    if (body) body.hidden = !open;
    return open;
}

// A button that shows and hides the element right after it. Returns true when opened.
function toggleNext(button) {
    const open = button.getAttribute('aria-expanded') !== 'true';
    button.setAttribute('aria-expanded', String(open));
    button.nextElementSibling.hidden = !open;
    return open;
}

// ── The students' guide ───────────────────────────────
// The server writes the guide from the session's settings (state.guide). A student sees
// it once per session and play mode before their first design or play screen, and again
// on request; the instructor can preview it from the lobby.
let guideReturnScreen = null;   // the screen to show when the guide is closed

function guideStorageKey() {
    return `beer_guide_seen:${APP.sessionId}:${APP.playMode}`;
}
function guideSeen() {
    try { return sessionStorage.getItem(guideStorageKey()) === '1'; } catch (e) { return false; }
}
function markGuideSeen() {
    try { sessionStorage.setItem(guideStorageKey(), '1'); } catch (e) {}
}

function textElement(tag, text) {
    const el = document.createElement(tag);
    el.textContent = text;
    return el;
}

// The figures of the order form, with the labels used everywhere: [label, explanation].
// A figure that the Retailer or the Factory sees under another name says so.
function guideFigures() {
    const variants = { Retailer: seatFields('Retailer'), Factory: seatFields('Factory') };
    return seatFields('Wholesaler').map(([, label, help], i) => {
        let text = `${help}.`;
        for (const [role, fields] of Object.entries(variants)) {
            const [, otherLabel, otherHelp] = fields[i];
            if (otherLabel !== label || otherHelp !== help) {
                text += ` At the ${role}: ${otherLabel}, ${otherHelp.toLowerCase()}.`;
            }
        }
        return [label, text];
    });
}

function figureList() {
    const list = document.createElement('dl');
    list.className = 'figure-list';
    for (const [label, text] of guideFigures()) {
        list.appendChild(textElement('dt', label));
        list.appendChild(textElement('dd', text));
    }
    return list;
}

function renderGuide(container, guide) {
    container.textContent = '';
    container.appendChild(textElement('h2', guide.title));
    for (const section of guide.sections) {
        const el = document.createElement('section');
        el.appendChild(textElement('h3', section.heading));
        section.paragraphs.forEach((text, i) => {
            el.appendChild(textElement('p', text));
            if (i === 0 && section.figures) el.appendChild(figureList());
        });
        if (section.items.length) {
            const steps = document.createElement('ol');
            section.items.forEach(text => steps.appendChild(textElement('li', text)));
            el.appendChild(steps);
        }
        container.appendChild(el);
    }
}

// Students: the guide in place of the screen `returnTo` until they continue.
function openGuide(returnTo) {
    if (!APP.guide) { showScreen(returnTo); return; }
    guideReturnScreen = returnTo;
    renderGuide(document.getElementById('guideBody'), APP.guide);
    showScreen('screen-student-guide');
    window.scrollTo(0, 0);
}

function guideOpen() {
    return guideReturnScreen !== null;
}

function reopenGuide() {
    openGuide(activeScreenId() || 'screen-student-playing');
}

// Back to the screen behind the guide, filled again from the server (charts drawn while
// a screen is hidden have no size).
function dismissGuide() {
    markGuideSeen();
    const back = guideReturnScreen;
    guideReturnScreen = null;
    if (back) showScreen(back);
    resyncStudent();
}

// ── API helpers ────────────────────────────────────────
function urlWithSession(path, sid = APP.sessionId) {
    const sep = path.includes('?') ? '&' : '?';
    return sid ? `${path}${sep}session_id=${encodeURIComponent(sid)}` : path;
}

// What proves who we are: the player secret, or the access code and owner token.
function authHeaders(sid) {
    if (APP.isStudent) return APP.playerSecret ? { 'X-Player-Secret': APP.playerSecret } : {};
    const headers = {};
    if (APP.accessCode) headers['X-Access-Code'] = APP.accessCode;
    const token = sid && ownerTokens()[sid];
    if (token) headers['X-Owner-Token'] = token;
    return headers;
}

// JSON from the server. A failed request returns {error, status}; status 0 means the
// server could not be reached. opts: method, headers, noSession, sessionId.
async function api(path, body, opts = {}) {
    const sid = opts.sessionId || APP.sessionId;
    const url = opts.noSession ? path : urlWithSession(path, sid);
    const headers = { ...authHeaders(sid), ...(opts.headers || {}) };
    if (body) headers['Content-Type'] = 'application/json';
    let resp;
    try {
        resp = await fetch(url, {
            method: opts.method || (body ? 'POST' : 'GET'),
            headers,
            body: body ? JSON.stringify(body) : undefined,
        });
    } catch (e) {
        return { error: 'The server cannot be reached. Please try again.', status: 0 };
    }
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
        data.status = resp.status;
        data.error = data.error || `The request failed (${resp.status}).`;
    }
    return data;
}

// The session as this browser may see it: everything for its instructor, only their
// own part for a student.
async function fetchState() {
    return api('/api/state');
}

function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

// ── One vocabulary for the game ────────────────────────
const ROLES = ['Retailer', 'Wholesaler', 'Distributor', 'Factory'];

// 'the Retailer', 'the Retailer and the Factory', 'the Retailer, the Wholesaler and the Factory'.
function theRoles(roles) {
    const named = roles.map(role => `the ${role}`);
    return named.length > 1 ? `${named.slice(0, -1).join(', ')} and ${named[named.length - 1]}` : named.join('');
}

function money(amount) {
    return `$${Number(amount).toFixed(2)}`;
}

// "Week 5", or "Week 5 of 36" when the number of weeks is shown to players.
function weekLabel(week, total) {
    return total ? `Week ${week} of ${total}` : `Week ${week}`;
}

// Ranks of costs sorted from lowest: equal costs share a rank ([10, 10, 12] -> [1, 1, 3]).
function rankNumbers(sortedCosts) {
    return sortedCosts.map((cost, i) => sortedCosts.indexOf(cost) + 1);
}

// A team cost against the average team of the same games (1 is average), as the
// standings show it: 0.88 -> "12% below average", 1.05 -> "5% above average".
function relativeCostText(relative) {
    const percent = Math.round((relative - 1) * 100);
    if (percent === 0) return 'average';
    return `${Math.abs(percent)}% ${percent < 0 ? 'below' : 'above'} average`;
}

// The figures a seat decides on, in the order form, on the board card and in the
// history table: [key, label, explanation]. Keys are those of the server's seat view.
function seatFields(role) {
    return [
        role === 'Factory'
            ? ['incoming_shipment', 'Shipment received', 'Units that arrived from your own production this week']
            : ['incoming_shipment', 'Shipment received', 'Units that arrived from your supplier this week'],
        role === 'Retailer'
            ? ['incoming_order', 'Customer demand', 'What your customers asked for this week']
            : ['incoming_order', 'Incoming order', 'The order your customer placed with you'],
        ['on_hand', 'On hand', 'Units in stock after this week\'s shipping'],
        ['backlog', 'Backlog', 'Units you owe your customer'],
        ['in_transit', 'In transit', 'Units on their way to you'],
        role === 'Factory'
            ? ['in_production', 'In production', 'Units you are brewing; they then take the shipping delay to arrive']
            : ['on_order', 'On order', 'Ordered from your supplier but not yet shipped'],
        ['inventory_position', 'Inventory position', 'On hand + in transit + in production + on order - backlog'],
        ['cost_so_far', 'Cost so far', 'Holding and backlog cost up to and including this week'],
    ];
}

function seatValue(key, view) {
    return key === 'cost_so_far' ? money(view[key]) : view[key];
}

// A weekly record (server field names) as the seat view it was decided on.
function recordView(r) {
    return {
        week: r.round, incoming_order: r.demand, incoming_shipment: r.incoming_shipment,
        on_hand: r.inventory, backlog: r.backlog, in_transit: r.pipeline,
        in_production: r.in_production, on_order: r.outstanding,
        inventory_position: r.inventory_position, cost_so_far: r.cumulative_cost,
    };
}
