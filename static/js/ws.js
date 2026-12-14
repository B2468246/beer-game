// WebSocket connection and dispatch of server messages.
// Classic script: functions are global so inline onclick handlers can call them.

// ── WebSocket ──────────────────────────────────────────
// A browser cannot send headers on a WebSocket, so the first message says who we are.
function socketHello() {
    if (APP.isStudent) return { player_secret: APP.playerSecret };
    return { owner_token: ownerTokens()[APP.sessionId], access_code: APP.accessCode };
}

function connectWS() {
    if (!APP.sessionId) return; // not bound to a session yet
    if (APP.isStudent && !APP.playerSecret) return; // joins first
    try { if (APP.ws) APP.ws.close(); } catch (e) {}
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws?session_id=${encodeURIComponent(APP.sessionId)}`);
    APP.ws = ws;
    ws.onopen = () => {
        ws.send(JSON.stringify(socketHello()));
        const banner = document.getElementById('wsReconnectBanner');
        if (banner) banner.style.display = 'none';
    };
    ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        handleWSMessage(msg);
    };
    ws.onclose = async (ev) => {
        if (APP.ws !== ws) return; // replaced by a newer socket
        // 1008: unknown session. 4401: our credentials were refused.
        if (ev && ev.code === 1008) { handleSessionGone(); return; }
        if (ev && ev.code === 4401) { handleSocketRefused(); return; }
        if (APP.sessionId) {
            const info = await api('/api/join-info');
            if (info.status === 404) { handleSessionGone(); return; }
        }
        // Show reconnection banner
        const banner = document.getElementById('wsReconnectBanner');
        if (banner) banner.style.display = '';
        setTimeout(() => { if (APP.ws === ws) connectWS(); }, 2000);
    };
}

function handleSocketRefused() {
    APP.ws = null;
    if (APP.isStudent) {
        usePlayerIdentity(APP.sessionId, null);
        alert('Your place in this session was not found. Please join again.');
        showScreen('screen-join');
    } else {
        signOut('Please sign in again.');
    }
}

function handleWSMessage(msg) {
    switch(msg.type) {
        case 'error':
            if (msg.message === 'unknown_session') {
                handleSessionGone();
            } else if (msg.message === 'game_crashed' && !APP.isStudent) {
                alert(msg.detail);
                openSession(APP.sessionId);
            }
            return;
        case 'game_paused':
            renderPause(msg.pause);
            break;
        case 'game_resumed':
            renderPause(null);
            break;
        case 'player_joined':
            updatePlayerList(msg.players, msg.player_count);
            break;
        case 'game_started':
            if (msg.play_mode) APP.playMode = msg.play_mode;
            if (APP.isStudent) handleStudentGameStarted(msg);
            else handleProfGameStarted(msg);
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
            if (APP.isStudent) {
                if (APP.playMode === 'human') {
                    showGuide('human', 'screen-student-playing');
                } else {
                    showScreen('screen-student-playing');
                }
            }
            else showScreen('screen-prof-playing');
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
        case 'player_unlocked':
            // No-op for other clients; the unlocking student already navigates locally.
            break;
        case 'game_finished':
            handleGameFinished(msg);
            break;
        case 'game_restarted':
            if (APP.isStudent) handleStudentGameStarted({teams: msg.teams});
            else handleProfGameStarted({teams: msg.teams});
            break;
        case 'new_game':
            if (APP.isStudent) {
                showScreen('screen-student-waiting');
                document.getElementById('waitingPlayerCount').textContent = msg.player_count;
            } else {
                fetchState().then(s => { initLobbyFromState(s); showScreen('screen-lobby'); });
            }
            break;
        case 'settings_updated':
            applySettings(msg.settings);
            break;
        case 'kicked_all':
            if (APP.isStudent) {
                // Wipe local identity and bounce back to join screen
                APP.ws = null;
                usePlayerIdentity(APP.sessionId, null);
                alert('Your instructor has reset the session. Please join again.');
                showScreen('screen-join');
            } else {
                fetchState().then(s => { initLobbyFromState(s); showScreen('screen-lobby'); });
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
        : APP.playMode === 'human' ? 'Your history and the board update when the week is over.'
        : 'The AI agents are deciding. Your history and the board update when the week is over.';
    note.style.display = '';
}
