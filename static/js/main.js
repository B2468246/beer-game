// Boot: decide between instructor and student view once the page has loaded.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Init ───────────────────────────────────────────────
function hideBootOverlay() {
    const o = document.getElementById('bootOverlay');
    if (o) o.classList.add('hidden');
}

// The free server sleeps when idle; keep asking until it answers.
async function fetchConfigWithRetry(maxMs = 90000) {
    const start = Date.now();
    let attempt = 0;
    while (Date.now() - start < maxMs) {
        const config = await api('/api/config', null, { noSession: true });
        if (config.status !== 0) return config;
        attempt++;
        const msg = document.querySelector('#bootOverlay .boot-card p');
        if (msg) msg.textContent = `Still waking up (attempt ${attempt})`;
        await new Promise(r => setTimeout(r, 2000));
    }
    throw new Error('Server not reachable');
}

document.addEventListener('DOMContentLoaded', async () => {
    const params = new URLSearchParams(location.search);
    APP.isStudent = params.has('join');

    // Students get the session id from the join link (?s=), or from the last link opened.
    APP.sessionId = params.get('s') || null;
    if (APP.isStudent && APP.sessionId) {
        try { localStorage.setItem('beer_student_session', APP.sessionId); } catch (e) {}
    } else if (APP.isStudent) {
        APP.sessionId = localStorage.getItem('beer_student_session') || null;
    }

    APP.config = await fetchConfigWithRetry();
    hideBootOverlay();
    applyLimits(APP.config.limits);
    if (APP.isStudent) await bootStudent();
    else bootInstructor();
});

// Input bounds the server enforces, shown in the forms as well.
function applyLimits(limits) {
    const setMax = (id, max) => { const el = document.getElementById(id); if (el) el.max = max; };
    setMax('set-rounds', limits.max_rounds);
    setMax('set-total_games', limits.max_games_per_session);
    const name = document.getElementById('playerNameInput');
    if (name) name.maxLength = limits.max_name_chars;
    const instructions = document.getElementById('set-ai_instructions');
    if (instructions) instructions.maxLength = limits.max_prompt_chars;
}

// A student who joined before (same browser) gets their seat back with their secret.
async function bootStudent() {
    if (!APP.sessionId) { showScreen('screen-join'); return; }
    const info = await api('/api/join-info');
    if (info.status === 404) { handleSessionGone(); return; }
    updateJoinInfo(info);
    const known = loadPlayerIdentity(APP.sessionId);
    if (!known) { showScreen('screen-join'); return; }
    usePlayerIdentity(APP.sessionId, known);
    const s = await fetchState();
    if (s.error) {
        usePlayerIdentity(APP.sessionId, null);
        showScreen('screen-join');
        return;
    }
    handleReconnect(s);
    connectWS();
}

// The server no longer has the session (deleted, or lost in a restart without a
// persistent disk): a screen that says so instead of an empty page.
function handleSessionGone() {
    disconnectWS();
    const msg = document.getElementById('sessionGoneMsg');
    if (msg) {
        msg.textContent = APP.isStudent
            ? 'This session no longer exists. Ask your instructor for a new join link.'
            : 'This session was deleted or is no longer available. Going back to the sessions list.';
    }
    // Drop any stale session id so the next action re-binds cleanly.
    if (APP.isStudent) {
        try { localStorage.removeItem('beer_student_session'); } catch (e) {}
    } else if (APP.sessionId) {
        forgetOwnerToken(APP.sessionId);
        rememberOpenSession(null);
    }
    APP.sessionId = null;
    showScreen('screen-session-gone');
}

function leaveGoneScreen() {
    if (APP.isStudent) {
        showScreen('screen-join');
    } else {
        showSessionsScreen();
    }
}

// ── Instructor sign-in ─────────────────────────────────
// The sign-in screen asks for the access code (when the server needs one) and, on
// self-hosted servers that allow it, for the instructor's own API key.
function bootInstructor() {
    try { APP.accessCode = sessionStorage.getItem('beer_access_code'); } catch (e) {}
    const c = APP.config;
    if ((c.access_code_required && !APP.accessCode) || c.ui_key_allowed) showSignIn();
    else showStartScreen();
}

// After sign-in or a reload: the session this tab had open, or the sessions list.
async function showStartScreen() {
    const sid = rememberedOpenSession();
    if (sid && ownerTokens()[sid]) await openSession(sid);
    else await showSessionsScreen();
}

function showSignIn(message) {
    const c = APP.config;
    document.getElementById('accessCodeGroup').style.display = c.access_code_required ? '' : 'none';
    document.getElementById('apiKeyGroup').style.display = c.ui_key_allowed ? '' : 'none';
    document.getElementById('signInAiNote').textContent = c.ai.available
        ? 'AI agents are available on this server.' : c.ai.reason;
    document.getElementById('signInError').textContent = message || '';
    showScreen('screen-setup');
    const first = document.getElementById(c.access_code_required ? 'accessCodeInput' : 'apiKeyInput');
    if (first) first.focus();
}

async function submitSignIn() {
    const codeInput = document.getElementById('accessCodeInput');
    const keyInput = document.getElementById('apiKeyInput');
    const error = document.getElementById('signInError');
    if (APP.config.access_code_required) {
        const code = codeInput.value.trim();
        if (!code) { error.textContent = 'Please enter the access code.'; return; }
        APP.accessCode = code;
        const r = await api('/api/login', {}, { noSession: true, headers: ownerTokensHeader() });
        if (r.error) { APP.accessCode = null; error.textContent = r.error; return; }
        try { sessionStorage.setItem('beer_access_code', code); } catch (e) {}
        codeInput.value = '';
    }
    if (APP.config.ui_key_allowed) {
        APP.uiKey = keyInput.value.trim() || null;
        keyInput.value = '';
    }
    error.textContent = '';
    await showStartScreen();
}

// True if the server refused the access code: a wrong code signs out; too many wrong
// codes from this network (429) only says so, because the stored code may be right.
function refusedAccess(response) {
    if (response.status === 401) { signOut(response.error); return true; }
    if (response.status === 429) { alert(response.error); return true; }
    return false;
}

// The access code was refused (changed on the server, or too many attempts).
function signOut(message) {
    APP.accessCode = null;
    try { sessionStorage.removeItem('beer_access_code'); } catch (e) {}
    disconnectWS();
    showSignIn(message);
}
