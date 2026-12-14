// WebSocket connection and dispatch of server messages.
// Classic script: functions are global so inline onclick handlers can call them.

// ── WebSocket ──────────────────────────────────────────
function connectWS() {
    if (!APP.sessionId) return; // not bound to a session yet
    try { if (APP.ws) APP.ws.close(); } catch (e) {}
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    APP.ws = new WebSocket(`${proto}://${location.host}/ws?session_id=${encodeURIComponent(APP.sessionId)}`);
    APP.ws.onopen = () => {
        const banner = document.getElementById('wsReconnectBanner');
        if (banner) banner.style.display = 'none';
    };
    APP.ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        handleWSMessage(msg);
    };
    APP.ws.onclose = async (ev) => {
        // Close code 1008 == policy violation (unknown_session from server)
        // Close code 1000 + absence from session list == probably deleted.
        if (ev && ev.code === 1008) { handleSessionGone(); return; }
        if (APP.sessionId) {
            try {
                const r = await fetch(`/api/state?session_id=${encodeURIComponent(APP.sessionId)}`);
                if (r.status === 404) { handleSessionGone(); return; }
            } catch (e) {}
        }
        // Show reconnection banner
        const banner = document.getElementById('wsReconnectBanner');
        if (banner) banner.style.display = '';
        setTimeout(connectWS, 2000);
    };
}

function handleWSMessage(msg) {
    switch(msg.type) {
        case 'error':
            if (msg.message === 'unknown_session') {
                handleSessionGone();
            } else if (msg.message === 'no_api_key' && !APP.isStudent) {
                alert(msg.detail);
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
            { const n = document.getElementById('roundProcessingNote'); if (n) n.style.display = ''; }
            break;
        case 'round_complete':
            { const n = document.getElementById('roundProcessingNote'); if (n) n.style.display = 'none'; }
            { const m = document.getElementById('humanOrderPanel'); if (m) m.style.display = 'none'; }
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
            // Update settings inputs
            for (const [k, v] of Object.entries(msg.settings)) {
                const el = document.getElementById(`set-${k}`);
                if (el) el.value = v;
            }
            if (msg.settings.play_mode) setPlayMode(msg.settings.play_mode, true);
            break;
        case 'kicked_all':
            if (APP.isStudent) {
                // Wipe local identity and bounce back to join screen
                APP.playerId = null;
                APP.playerName = null;
                try { localStorage.removeItem('beer_player_id'); } catch (e) {}
                try { localStorage.removeItem('beer_player_name'); } catch (e) {}
                alert('The professor has reset the session. Please rejoin.');
                showScreen('screen-join');
            } else {
                fetchState().then(s => { initLobbyFromState(s); showScreen('screen-lobby'); });
            }
            break;
    }
}
