// WebSocket connection and dispatch of server messages.
// Classic script: functions are global so inline onclick handlers can call them.
//
// Every (re)connection ends with the server's "ready" message, after which the browser
// loads the whole state again (resync), so nothing sent while it was away is missed.

// ── WebSocket ──────────────────────────────────────────
// A browser cannot send headers on a WebSocket, so the first message says who we are.
function socketHello() {
    if (APP.isStudent) return { player_secret: APP.playerSecret };
    return { owner_token: ownerTokens()[APP.sessionId], access_code: APP.accessCode };
}

const RECONNECT_FIRST_MS = 2000;
const RECONNECT_MAX_MS = 15000;
let reconnectDelay = RECONNECT_FIRST_MS;
let reconnectTimer = null;

function showReconnectBanner(show) {
    const banner = document.getElementById('wsReconnectBanner');
    if (banner) banner.style.display = show ? '' : 'none';
}

// Close the socket on purpose: no reconnect, no banner.
function disconnectWS() {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
    const ws = APP.ws;
    APP.ws = null;
    if (ws) {
        ws.onopen = ws.onmessage = ws.onclose = null;
        try { ws.close(); } catch (e) {}
    }
    showReconnectBanner(false);
}

function connectWS() {
    disconnectWS();
    if (!APP.sessionId) return; // not bound to a session yet
    if (APP.isStudent && !APP.playerSecret) return; // joins first
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws?session_id=${encodeURIComponent(APP.sessionId)}`);
    APP.ws = ws;
    APP.socketRefusal = null;
    ws.onopen = () => ws.send(JSON.stringify(socketHello()));
    ws.onmessage = (e) => handleWSMessage(JSON.parse(e.data));
    ws.onclose = (ev) => handleSocketClosed(ws, ev);
}

async function handleSocketClosed(ws, ev) {
    if (APP.ws !== ws) return; // replaced or closed on purpose
    // 1008: unknown session. 4401: our credentials were refused.
    if (ev && ev.code === 1008) { handleSessionGone(); return; }
    if (ev && ev.code === 4401) { handleSocketRefused(); return; }
    showReconnectBanner(true);
    const info = await api('/api/join-info');
    if (APP.ws !== ws) return;
    if (info.status === 404) { handleSessionGone(); return; }
    reconnectTimer = setTimeout(() => { if (APP.ws === ws) connectWS(); }, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, RECONNECT_MAX_MS);
}

// Subscribed: hide the banner and load the full state again.
function handleSocketReady() {
    reconnectDelay = RECONNECT_FIRST_MS;
    showReconnectBanner(false);
    if (APP.isStudent) resyncStudent();
    else resyncInstructor();
}

function handleSocketRefused() {
    disconnectWS();
    if (APP.isStudent) {
        usePlayerIdentity(APP.sessionId, null);
        alert('Your place in this session was not found. Please join again.');
        showScreen('screen-join');
    } else {
        const reason = APP.socketRefusal && APP.socketRefusal !== 'unauthorized'
            ? APP.socketRefusal : 'Please sign in again.';
        signOut(reason);
    }
}

function handleWSMessage(msg) {
    switch(msg.type) {
        case 'ready':
            handleSocketReady();
            break;
        case 'error':
            if (msg.message === 'unknown_session') handleSessionGone();
            else APP.socketRefusal = msg.message;   // read when the socket closes (4401)
            break;
        case 'game_paused':
            renderPause(APP.isStudent ? true : msg.pause);
            break;
        case 'game_resumed':
            renderPause(null);
            break;
        case 'live_status':
            renderLivePanel(msg.live);
            break;
        case 'player_joined':
            updatePlayerList(msg.players, msg.player_count);
            if (msg.team_plan) renderTeamPlan(msg.team_plan);
            break;
        case 'game_started':
        case 'game_restarted':
            if (msg.play_mode) APP.playMode = msg.play_mode;
            if (APP.isStudent) resyncStudent();
            else resyncInstructor();
            break;
        case 'player_locked_in':
            updateLockInProgress(msg.locked_count, msg.total_count);
            break;
        case 'player_ready':
            updateReadyProgress(msg.ready_count, msg.total_count);
            break;
        case 'game_begin':
            if (msg.play_mode) APP.playMode = msg.play_mode;
            APP.totalRounds = msg.total_rounds || null;  // students get it only when shown
            if (APP.isStudent) handleStudentGameBegin();
            else handleProfGameBegin();
            break;
        case 'order_request':
            if (APP.isStudent) handleOrderRequest(msg);
            break;
        case 'order_submitted':
            handleOrderSubmitted(msg);
            break;
        case 'round_processing':
            showWeekInProgress(msg);
            break;
        case 'round_complete':
            { const n = document.getElementById('roundProcessingNote'); if (n) n.style.display = 'none'; }
            closeOrderForms();
            handleRoundComplete(msg);
            break;
        case 'game_finished':
            handleGameFinished(msg);
            break;
        case 'new_game':
            if (APP.isStudent) resyncStudent();
            else resyncInstructor();
            break;
        case 'settings_updated':
            applySettings(msg.settings);
            renderTeamPlan(msg.team_plan);
            break;
        case 'kicked_all':
            if (APP.isStudent) {
                // Wipe local identity and bounce back to join screen
                disconnectWS();
                usePlayerIdentity(APP.sessionId, null);
                alert('Your instructor has reset the session. Please join again.');
                showScreen('screen-join');
            } else {
                resyncInstructor();
            }
            break;
    }
}

// Students: a note while a week is being played. In warm-up weeks every order is fixed.
function showWeekInProgress(msg) {
    const note = document.getElementById('roundProcessingNote');
    if (!note) return;
    const title = document.getElementById('roundProcessingTitle');
    const text = document.getElementById('roundProcessingText');
    title.textContent = `${weekLabel(msg.round, APP.totalRounds)} in progress`;
    text.textContent = msg.warm_up_order != null
        ? `Warm-up week: every order is fixed at ${msg.warm_up_order} units.`
        : APP.playMode === 'ai' ? 'The AI agents are deciding. Your history and the board update when the week is over.'
        : 'Your history and the board update when the week is over.';
    note.style.display = '';
}
