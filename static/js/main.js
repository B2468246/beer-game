// Boot: decide between instructor and student view once the page has loaded.
// Classic script: functions are global so inline onclick handlers can call them.

// ── Init ───────────────────────────────────────────────
function hideBootOverlay() {
    const o = document.getElementById('bootOverlay');
    if (o) o.classList.add('hidden');
}

async function fetchStateWithRetry(maxMs = 90000) {
    const start = Date.now();
    let attempt = 0;
    while (Date.now() - start < maxMs) {
        try {
            const s = await fetchState();
            return s;
        } catch (e) {
            attempt++;
            const msg = document.querySelector('#bootOverlay .boot-card p');
            if (msg) msg.textContent = `Still waking up… (attempt ${attempt})`;
            await new Promise(r => setTimeout(r, 2000));
        }
    }
    throw new Error('Server not reachable');
}

document.addEventListener('DOMContentLoaded', () => {
    const params = new URLSearchParams(location.search);
    APP.isStudent = params.has('join');
    APP.playerId = localStorage.getItem('beer_player_id');
    APP.playerName = localStorage.getItem('beer_player_name');

    // Session id can come from ?s= (student join link) or ?session=
    // (professor refresh) or localStorage (last opened by professor).
    APP.sessionId = params.get('s') || params.get('session') || null;
    if (APP.isStudent && APP.sessionId) {
        try { localStorage.setItem('beer_student_session', APP.sessionId); } catch (e) {}
    } else if (APP.isStudent) {
        APP.sessionId = localStorage.getItem('beer_student_session') || null;
    }
    if (!APP.isStudent && !APP.sessionId) {
        APP.sessionId = localStorage.getItem('beer_prof_session') || null;
    }

    if (APP.isStudent) {
        if (!APP.sessionId) {
            hideBootOverlay();
            showScreen('screen-join'); // will alert when they try to join
            return;
        }
        if (APP.playerId && APP.playerName) {
            fetchStateWithRetry().then(s => {
                hideBootOverlay();
                if (!s || s.error === 'unknown_session' || !s.phase) {
                    handleSessionGone();
                    return;
                }
                if (s.players && s.players[APP.playerId]) {
                    handleReconnect(s);
                } else {
                    showScreen('screen-join');
                }
                connectWS();
            }).catch(() => { hideBootOverlay(); showScreen('screen-join'); connectWS(); });
        } else {
            hideBootOverlay();
            showScreen('screen-join');
            connectWS();
        }
    } else {
        // Professor: always start at API-key screen unless we already have a key
        // and a previously-opened session id we can resume.
        bootProfessor();
    }
});

// Called when the backend says the current session doesn't exist anymore
// (deleted by the prof, container restart, etc.). Bounces to a friendly
// screen so both prof and student aren't stuck on an empty screen.
function handleSessionGone() {
    try { if (APP.ws) APP.ws.close(); } catch (e) {}
    APP.ws = null;
    const msg = document.getElementById('sessionGoneMsg');
    if (msg) {
        msg.textContent = APP.isStudent
            ? 'This session no longer exists. Ask your professor for a new join link.'
            : 'This session was deleted or is no longer available. Going back to the sessions list.';
    }
    // Drop any stale session id so the next action re-binds cleanly.
    if (APP.isStudent) {
        try { localStorage.removeItem('beer_student_session'); } catch (e) {}
    } else {
        try { localStorage.removeItem('beer_prof_session'); } catch (e) {}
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

async function bootProfessor() {
    hideBootOverlay();
    // Always show API-key screen first so each professor can enter their own key
    showScreen('screen-setup');
}
