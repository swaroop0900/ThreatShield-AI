// dashboard.js
// 2026-03-27 — Auto-refresh dashboard + Chart.js graphs via API endpoints.
// Charts update in-place (no destroy/recreate) for seamless refresh.
// Pauses when browser tab is hidden (Page Visibility API).

(function () {
    "use strict";

    var REFRESH_INTERVAL = 15000;
    var timer = null;
    var countdownTimer = null;
    var secondsLeft = 15;

    // Chart instances — created once, updated in-place
    var charts = {};

    var CHART_FONT = { family: "-apple-system, BlinkMacSystemFont, sans-serif", size: 10 };
    var GRID_COLOR = "rgba(226,232,240,0.6)";

    function fmtNum(n) { return Number(n).toLocaleString(); }
    function setText(id, text) { var el = document.getElementById(id); if (el) el.textContent = text; }

    function setStatus(status) {
        var el = document.getElementById("detector-status");
        if (!el) return;
        el.className = "status-badge";
        if (status === "active") { el.textContent = "Running"; el.classList.add("status-running"); }
        else if (status === "inactive" || status === "failed") { el.textContent = status.charAt(0).toUpperCase() + status.slice(1); el.classList.add("status-stopped"); }
        else { el.textContent = status || "Unknown"; el.classList.add("status-unknown"); }
    }

    function renderDetections(detections) {
        var tbody = document.getElementById("detections-body");
        if (!tbody) return;
        while (tbody.firstChild) tbody.removeChild(tbody.firstChild);

        if (!detections || detections.length === 0) {
            var emptyRow = document.createElement("tr");
            var emptyCell = document.createElement("td");
            emptyCell.setAttribute("colspan", "7");
            emptyCell.className = "dash-table-empty";
            emptyCell.textContent = "No suspicious or attack traffic detected";
            emptyRow.appendChild(emptyCell);
            tbody.appendChild(emptyRow);
            return;
        }

        for (var i = 0; i < detections.length; i++) {
            var d = detections[i];
            var tr = document.createElement("tr");
            if (d.classification === "ATTACK") tr.className = "row-attack";
            else if (d.classification === "SUSPICIOUS") tr.className = "row-suspicious";
            else tr.className = "row-normal";
            var fields = [d.time, d.src_ip, d.dst_ip, d.dst_port, d.protocol + "/" + d.flags, d.score, d.classification];
            for (var j = 0; j < fields.length; j++) {
                var td = document.createElement("td");
                if (j === 5) { td.className = "score-cell"; td.textContent = fields[j]; }
                else if (j === 6) {
                    var badge = document.createElement("span");
                    badge.className = "class-badge class-" + d.classification.toLowerCase();
                    badge.textContent = fields[j];
                    td.appendChild(badge);
                } else { td.textContent = fields[j]; }
                tr.appendChild(td);
            }
            tbody.appendChild(tr);
        }
    }

    // ============================================================
    // 2026-03-27 — Chart creation (once) and update (on refresh)
    // Uses Chart.js .update() for seamless data swap — no flicker.
    // ============================================================

    function scoreColor(s) {
        if (s >= 0.7) return "rgba(190,18,60,0.7)";     // attack — salmon/rose (#be123c)
        if (s >= 0.5) return "rgba(194,65,12,0.7)";      // suspicious — orange (#c2410c)
        return "rgba(72,187,120,0.7)";                     // normal — green
    }

    function binColors(bins) {
        var shades = [
            "rgba(255,200,190,0.8)",   // 0.0-0.1  lightest salmon
            "rgba(255,175,160,0.8)",   // 0.1-0.2
            "rgba(252,150,135,0.8)",   // 0.2-0.3
            "rgba(248,125,110,0.8)",   // 0.3-0.4
            "rgba(242,105,90,0.8)",    // 0.4-0.5
            "rgba(235,85,70,0.8)",     // 0.5-0.6
            "rgba(225,65,55,0.8)",     // 0.6-0.7
            "rgba(210,50,40,0.8)",     // 0.7-0.8
            "rgba(190,35,30,0.8)",     // 0.8-0.9
            "rgba(165,20,20,0.8)"      // 0.9-1.0  deepest coral red
        ];
        return bins.map(function (_, i) { return shades[i]; });
    }

    // 2026-03-27 — Create or update Anomaly Score Distribution
    function updateScoreDist(bins, labels) {
        var ctx = document.getElementById("chart-score-dist");
        if (!ctx) return;

        if (!charts.scoreDist) {
            charts.scoreDist = new Chart(ctx, {
                type: "bar",
                data: { labels: labels, datasets: [{ data: bins, backgroundColor: binColors(bins), borderRadius: 3 }] },
                options: {
                    animation: false, responsive: true, maintainAspectRatio: true,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { ticks: { font: CHART_FONT, maxRotation: 45 }, grid: { display: false } },
                        y: { ticks: { font: CHART_FONT }, grid: { color: GRID_COLOR } }
                    }
                }
            });
        } else {
            charts.scoreDist.data.datasets[0].data = bins;
            charts.scoreDist.data.datasets[0].backgroundColor = binColors(bins);
            charts.scoreDist.update("none");
        }
    }

    // 2026-03-27 — Create or update Score Over Time
    function updateScoreTime(points) {
        var ctx = document.getElementById("chart-score-time");
        if (!ctx) return;

        var timeLabels = points.map(function (p) { return p.time; });
        var scatterData = points.map(function (p, i) { return { x: i, y: p.score }; });
        var colors = points.map(function (p) { return scoreColor(p.score); });

        if (!charts.scoreTime) {
            charts.scoreTime = new Chart(ctx, {
                type: "scatter",
                data: { datasets: [{ data: scatterData, backgroundColor: colors, pointRadius: 3, pointHoverRadius: 5 }] },
                options: {
                    animation: false, responsive: true, maintainAspectRatio: true,
                    plugins: { legend: { display: false }, tooltip: {
                        callbacks: { label: function (c) { return timeLabels[c.dataIndex] + " — " + c.parsed.y.toFixed(3); } }
                    }},
                    scales: {
                        x: { display: false },
                        y: { min: 0, max: 1, ticks: { font: CHART_FONT, stepSize: 0.2 }, grid: { color: GRID_COLOR } }
                    }
                }
            });
            charts.scoreTime._timeLabels = timeLabels;
        } else {
            charts.scoreTime.data.datasets[0].data = scatterData;
            charts.scoreTime.data.datasets[0].backgroundColor = colors;
            charts.scoreTime._timeLabels = timeLabels;
            charts.scoreTime.update("none");
        }
    }

    // 2026-03-27 — Create or update Top Anomalous IPs
    function updateTopIPs(ips) {
        var ctx = document.getElementById("chart-top-ips");
        if (!ctx) return;

        var labels = ips.map(function (d) { return d.ip; });
        var data = ips.map(function (d) { return d.avg_score; });
        var colors = data.map(function (s) { return scoreColor(s); });

        if (!charts.topIPs) {
            charts.topIPs = new Chart(ctx, {
                type: "bar",
                data: { labels: labels, datasets: [{ data: data, backgroundColor: colors, borderRadius: 3 }] },
                options: {
                    animation: false, indexAxis: "y", responsive: true, maintainAspectRatio: true,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { min: 0, max: 1, ticks: { font: CHART_FONT, stepSize: 0.2 }, grid: { color: GRID_COLOR } },
                        y: { ticks: { font: { size: 9, family: "monospace" } }, grid: { display: false } }
                    }
                }
            });
        } else {
            charts.topIPs.data.labels = labels;
            charts.topIPs.data.datasets[0].data = data;
            charts.topIPs.data.datasets[0].backgroundColor = colors;
            charts.topIPs.update("none");
        }
    }

    // 2026-03-27 — Create or update Protocol Distribution
    function updateProtocols(protocols) {
        var ctx = document.getElementById("chart-protocols");
        if (!ctx) return;

        var labels = Object.keys(protocols);
        var data = Object.values(protocols);
        var palette = ["#2c5282", "#4299e1", "#90cdf4", "#bee3f8", "#ebf8ff", "#718096", "#a0aec0"];

        if (!charts.protocols) {
            charts.protocols = new Chart(ctx, {
                type: "doughnut",
                data: { labels: labels, datasets: [{ data: data, backgroundColor: palette.slice(0, labels.length), borderWidth: 1, borderColor: "#fff" }] },
                options: {
                    animation: false, responsive: true, maintainAspectRatio: true,
                    plugins: { legend: { position: "bottom", labels: { font: CHART_FONT, padding: 8, boxWidth: 10 } } },
                    cutout: "55%"
                }
            });
        } else {
            charts.protocols.data.labels = labels;
            charts.protocols.data.datasets[0].data = data;
            charts.protocols.data.datasets[0].backgroundColor = palette.slice(0, labels.length);
            charts.protocols.update("none");
        }
    }

    // 2026-03-27 — Create or update Detections Per Hour
    function updateHourly(hourly) {
        var ctx = document.getElementById("chart-hourly");
        if (!ctx) return;

        var labels = Object.keys(hourly);
        var data = Object.values(hourly);

        if (!charts.hourly) {
            charts.hourly = new Chart(ctx, {
                type: "bar",
                data: { labels: labels, datasets: [{ data: data, backgroundColor: "rgba(44,82,130,0.6)", borderRadius: 3 }] },
                options: {
                    animation: false, responsive: true, maintainAspectRatio: true,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { ticks: { font: CHART_FONT, maxRotation: 45 }, grid: { display: false } },
                        y: { ticks: { font: CHART_FONT }, grid: { color: GRID_COLOR } }
                    }
                }
            });
        } else {
            charts.hourly.data.labels = labels;
            charts.hourly.data.datasets[0].data = data;
            charts.hourly.update("none");
        }
    }

    // ============================================================
    // 2026-03-27 — Data fetch and refresh
    // ============================================================

    function refreshDashboard() {
        fetch("/api/dashboard", { credentials: "same-origin" })
            .then(function (res) {
                if (res.redirected) { window.location.href = "/login"; return null; }
                return res.json();
            })
            .then(function (data) {
                if (!data) return;
                setStatus(data.detector_status);
                setText("uptime", data.uptime || "--");
                setText("model-age", data.model_age || "--");
                setText("model-date", data.model_trained || "");
                setText("blocked-count", String(data.blocked_count));
                renderDetections(data.recent_detections);
                secondsLeft = 15;
                setText("refresh-indicator", "Auto-refresh: 15s");
            })
            .catch(function () { setText("refresh-indicator", "Refresh failed — retrying..."); });
    }

    function refreshGraphs() {
        fetch("/api/graphs", { credentials: "same-origin" })
            .then(function (res) { return res.json(); })
            .then(function (data) {
                if (!data) return;
                updateScoreDist(data.score_bins, data.bin_labels);
                updateScoreTime(data.score_times);
                updateTopIPs(data.top_ips);
                updateProtocols(data.protocols);
                updateHourly(data.hourly);
            })
            .catch(function () {});
    }

    function refresh() {
        refreshDashboard();
        refreshGraphs();
    }

    function startCountdown() {
        if (countdownTimer) clearInterval(countdownTimer);
        secondsLeft = 15;
        countdownTimer = setInterval(function () {
            secondsLeft--;
            if (secondsLeft < 0) secondsLeft = 15;
            setText("refresh-indicator", "Auto-refresh: " + secondsLeft + "s");
        }, 1000);
    }

    function stopCountdown() {
        if (countdownTimer) { clearInterval(countdownTimer); countdownTimer = null; }
    }

    function startRefresh() {
        if (timer) clearInterval(timer);
        refresh();
        startCountdown();
        timer = setInterval(refresh, REFRESH_INTERVAL);
    }

    function stopRefresh() {
        if (timer) { clearInterval(timer); timer = null; }
        stopCountdown();
    }

    function manualRefresh() {
        if (timer) clearInterval(timer);
        stopCountdown();
        refresh();
        startCountdown();
        timer = setInterval(refresh, REFRESH_INTERVAL);
    }

    window.__dashRefresh = manualRefresh;

    document.addEventListener("visibilitychange", function () {
        if (document.hidden) stopRefresh(); else startRefresh();
    });

    startRefresh();
})();
