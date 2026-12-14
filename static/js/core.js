// Shared app state, screen switching, the guide overlay, API helpers and HTML escaping.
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
    playMode: 'ai',
    totalRounds: null,    // the number of weeks; null for students when it is not shown
    openWeek: null,       // student: the week whose order form is open
    openViews: {},        // student: {role: seat view} of the open week's order forms
    config: null,         // GET /api/config: sign-in needs, AI availability, limits
    accessCode: null,     // instructor: kept in sessionStorage for this tab only
    uiKey: null,          // instructor's own API key (self-hosting only): page memory only
    ai: null,             // AI availability of the open session (instructor)
    sessionName: '',      // instructor: name of the open session, shown in the session bar
    paused: false,        // the running game is paused
    lockedIn: null,       // design phase: {locked, total} players who locked in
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

function showScreen(id) {
    document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
    const el = document.getElementById(id);
    if (el) el.classList.add('active');

    const bar = document.getElementById('sessionBar');
    if (bar) {
        const show = !APP.isStudent && SESSION_SCREENS.has(id);
        bar.style.display = show ? '' : 'none';
        document.getElementById('sessionBarName').textContent = show ? APP.sessionName : '';
    }

    // Animated gear backdrop ONLY on the API-key screen (prof) and the
    // name-entry screen (student). Everywhere else the original puzzle
    // background stays.
    const gearScreens = new Set(['screen-setup', 'screen-join']);
    document.body.classList.toggle('gear-bg-active', gearScreens.has(id));

    // Exit fullscreen game board if leaving the playing screen
    if (id !== 'screen-student-playing' && id !== 'screen-prof-playing') {
        const b = document.getElementById('gameBoard');
        if (b && b.classList.contains('fullscreen')) {
            b.classList.remove('fullscreen');
            const btn = b.querySelector('.fullscreen-btn');
            if (btn) btn.textContent = '⛶ Fullscreen';
        }
        document.body.style.overflow = '';
    }
}

// ── Guide Screen ──────────────────────────────────────
// Track whether guide was already shown this session (per mode)
const guideShown = { human: false, ai: false };
let guidePendingScreen = null;   // screen to show after guide dismissed
let guidePendingSetup = null;    // callback to run after guide dismissed

function showGuide(mode, nextScreen, setupFn) {
    const key = mode === 'human' ? 'human' : 'ai';
    if (guideShown[key]) {
        // Already shown — skip guide
        if (setupFn) setupFn();
        showScreen(nextScreen);
        return;
    }
    guideShown[key] = true;
    guidePendingScreen = nextScreen;
    guidePendingSetup = setupFn || null;
    const src = mode === 'human' ? '/static/guide-human.html' : '/static/guide-ai.html';
    document.getElementById('guideIframe').src = src;
    showScreen('screen-student-guide');
}

function dismissGuide() {
    document.getElementById('guideIframe').src = '';
    const setup = guidePendingSetup;
    if (guidePendingScreen) showScreen(guidePendingScreen);
    guidePendingScreen = null;
    guidePendingSetup = null;
    if (setup) setup();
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

// The figures a seat decides on, in the order form, on the board card and in the
// history table: [key, label, explanation]. Keys are those of the server's seat view.
function seatFields(role) {
    return [
        ['incoming_shipment', 'Shipment received', 'Units that arrived from your supplier this week'],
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
