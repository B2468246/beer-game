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
    openWeek: null,       // student: the week whose order form is open
    config: null,         // GET /api/config: sign-in needs, AI availability, limits
    accessCode: null,     // instructor: kept in sessionStorage for this tab only
    uiKey: null,          // instructor's own API key (self-hosting only): page memory only
    ai: null,             // AI availability of the open session (instructor)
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
function showScreen(id) {
    document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
    const el = document.getElementById(id);
    if (el) el.classList.add('active');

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
    if (guidePendingSetup) guidePendingSetup();
    if (guidePendingScreen) showScreen(guidePendingScreen);
    guidePendingScreen = null;
    guidePendingSetup = null;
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
