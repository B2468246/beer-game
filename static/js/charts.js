// Canvas line and bar charts (no library).
// Classic script: functions are global so inline onclick handlers can call them.

// ═══ CHART DRAWING (pure Canvas, no library) ═══

function drawLineChart(canvasId, datasets, maxRounds) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);
    const W = rect.width, H = rect.height;
    const pad = { top: 10, right: 15, bottom: 25, left: 40 };
    const cw = W - pad.left - pad.right, ch = H - pad.top - pad.bottom;

    // Find y range
    let yMin = 0, yMax = 1;
    datasets.forEach(ds => ds.data.forEach(v => { if (v > yMax) yMax = v; if (v < yMin) yMin = v; }));
    yMax = Math.ceil(yMax * 1.15);
    if (yMin < 0) yMin = Math.floor(yMin * 1.15);

    const xScale = (i) => pad.left + (i / Math.max(maxRounds - 1, 1)) * cw;
    const yScale = (v) => pad.top + ch - ((v - yMin) / (yMax - yMin || 1)) * ch;

    // Clear
    ctx.clearRect(0, 0, W, H);

    // Grid lines
    ctx.strokeStyle = '#EEEEEE';
    ctx.lineWidth = 1;
    const ySteps = 4;
    for (let i = 0; i <= ySteps; i++) {
        const yVal = yMin + (yMax - yMin) * i / ySteps;
        const y = yScale(yVal);
        ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(W - pad.right, y); ctx.stroke();
        ctx.fillStyle = '#AAA'; ctx.font = '10px Arial'; ctx.textAlign = 'right';
        ctx.fillText(Math.round(yVal), pad.left - 6, y + 3);
    }

    // X axis labels
    ctx.fillStyle = '#AAA'; ctx.font = '10px Arial'; ctx.textAlign = 'center';
    const maxLabels = Math.min(maxRounds, 20);
    const step = Math.ceil(maxRounds / maxLabels);
    for (let i = 0; i < maxRounds; i += step) {
        ctx.fillText(i + 1, xScale(i), H - 4);
    }

    // Draw each dataset
    datasets.forEach(ds => {
        if (ds.data.length < 1) return;
        ctx.strokeStyle = ds.color;
        ctx.lineWidth = 2.5;
        ctx.lineJoin = 'round';
        ctx.beginPath();
        ds.data.forEach((v, i) => {
            const x = xScale(i), y = yScale(v);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // Fill area if specified
        if (ds.fill) {
            ctx.globalAlpha = 0.15;
            ctx.fillStyle = ds.color;
            ctx.lineTo(xScale(ds.data.length - 1), yScale(0));
            ctx.lineTo(xScale(0), yScale(0));
            ctx.closePath();
            ctx.fill();
            ctx.globalAlpha = 1;
        }

        // Dots
        ds.data.forEach((v, i) => {
            ctx.fillStyle = ds.color;
            ctx.beginPath(); ctx.arc(xScale(i), yScale(v), 3, 0, Math.PI * 2); ctx.fill();
        });
    });
}

// The active role's own charts during play. Only the Retailer's incoming orders are
// customer demand; the x axis grows with the weeks played unless the total is shown.
function renderCharts(roleData, role) {
    const rounds = roleData[role] || [];
    if (rounds.length === 0) return;
    const weeks = Math.max(APP.totalRounds || 0, rounds.length);

    const label = document.getElementById('chartOrdersDemandLabel');
    if (label) label.textContent = role === 'Retailer' ? 'Customer demand' : 'Incoming order';
    drawLineChart('chartOrdersDemand', [
        { data: rounds.map(r => r.order), color: '#E67E22' },
        { data: rounds.map(r => r.demand), color: '#7F8C8D' },
    ], weeks);
    drawLineChart('chartInventory', [
        { data: rounds.map(r => r.inventory), color: '#27AE60', fill: true },
        { data: rounds.map(r => -r.backlog), color: '#E74C3C', fill: true },
    ], weeks);
    drawLineChart('chartCost', [
        { data: rounds.map(r => r.cumulative_cost), color: '#E74C3C', fill: true },
    ], weeks);
}

// Bars of the bullwhip ratio per stage ({role: value or null}); null is labelled n/a.
function drawBullwhipChart(canvasId, ratios, colors) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);
    const W = rect.width, H = rect.height;
    const pad = { top: 14, right: 20, bottom: 30, left: 44 };
    const cw = W - pad.left - pad.right, ch = H - pad.top - pad.bottom;

    const values = ROLES.map(r => ratios[r]);
    // A multiple of 2, so the four gridlines fall on multiples of 0.5 (1.0 among them).
    const yMax = 2 * Math.ceil(Math.max(1.6, ...values.filter(v => v != null).map(v => v * 1.2)) / 2);
    ctx.clearRect(0, 0, W, H);

    // y axis
    ctx.strokeStyle = '#EEE'; ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
        const yVal = (yMax * i) / 4;
        const y = pad.top + ch - (yVal / yMax) * ch;
        ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(W - pad.right, y); ctx.stroke();
        ctx.fillStyle = '#888'; ctx.font = '11px Arial'; ctx.textAlign = 'right';
        ctx.fillText(yVal.toFixed(1), pad.left - 6, y + 4);
    }
    // reference line at 1.0 (orders vary as much as customer demand)
    const yOne = pad.top + ch - (1 / yMax) * ch;
    ctx.strokeStyle = '#7F8C8D'; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(pad.left, yOne); ctx.lineTo(W - pad.right, yOne); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#7F8C8D'; ctx.font = '10px Arial'; ctx.textAlign = 'left';
    ctx.fillText('1.0 (no amplification)', pad.left + 6, yOne - 3);

    const slot = cw / ROLES.length;
    const barW = slot * 0.55;
    ROLES.forEach((role, i) => {
        const v = values[i];
        const x = pad.left + slot * i + (slot - barW) / 2;
        const h = v == null ? 0 : (v / yMax) * ch;
        const y = pad.top + ch - h;
        ctx.fillStyle = colors[role];
        ctx.fillRect(x, y, barW, h);
        ctx.fillStyle = '#2C3E50'; ctx.font = 'bold 12px Arial'; ctx.textAlign = 'center';
        ctx.fillText(v == null ? 'n/a' : v.toFixed(2), x + barW / 2, y - 4);
        ctx.fillStyle = '#7F8C8D'; ctx.font = '11px Arial';
        ctx.fillText(role, x + barW / 2, H - 10);
    });
}
