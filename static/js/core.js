// Shared app state, screen switching, the guide overlay, API helpers and HTML escaping.
// Classic script: functions are global so inline onclick handlers can call them.

// ── State ──────────────────────────────────────────────
const APP = {
    isStudent: false,
    playerId: null,
    playerName: '',
    sessionId: null,
    ws: null,
    roles: [],
    activeRole: null,
    teamId: null,
    playMode: 'ai',
};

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
function urlWithSession(path, extra) {
    const sep = path.includes('?') ? '&' : '?';
    let q = APP.sessionId ? `${sep}session_id=${encodeURIComponent(APP.sessionId)}` : '';
    if (extra) q += (q ? '&' : sep) + extra;
    return path + q;
}

async function api(path, body, opts = {}) {
    const url = opts.noSession ? path : urlWithSession(path);
    const init = {
        method: opts.method || (body ? 'POST' : 'GET'),
        headers: body ? {'Content-Type': 'application/json'} : {},
        body: body ? JSON.stringify(body) : undefined,
    };
    const resp = await fetch(url, init);
    return resp.json();
}

async function fetchState() {
    // Students append their player_id so the server only returns
    // their OWN team's rounds_data (privacy between groups).
    let path = '/api/state';
    if (APP.isStudent && APP.playerId) {
        path += `?player_id=${encodeURIComponent(APP.playerId)}`;
    }
    const resp = await fetch(urlWithSession(path));
    return resp.json();
}

function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
