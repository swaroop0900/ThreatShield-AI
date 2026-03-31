// system_resources.js
// 2026-03-27 — Auto-refresh system resources via /api/system-resources every 10 seconds.

(function () {
    "use strict";

    var REFRESH_INTERVAL = 10000;
    var timer = null;
    var countdownTimer = null;
    var secondsLeft = 10;

    function setText(id, text) {
        var el = document.getElementById(id);
        if (el) el.textContent = text;
    }

    function refresh() {
        fetch("/api/system-resources", { credentials: "same-origin" })
            .then(function (res) {
                if (res.redirected) { window.location.href = "/login"; return null; }
                return res.json();
            })
            .then(function (data) {
                if (!data) return;

                // CPU
                setText("load-1m", data.load_1m);
                setText("load-5m", data.load_5m);
                setText("load-15m", data.load_15m);
                setText("cpu-cores", String(data.cpu_cores));

                // Memory
                setText("mem-used", data.mem_used + " MB");
                setText("mem-available", data.mem_available + " MB");
                setText("mem-total", data.mem_total + " MB");
                setText("mem-pct-text", data.mem_pct + "% used");
                setText("swap-used", data.swap_used + " MB");
                setText("swap-detail", data.swap_total > 0 ? data.swap_pct + "% of " + data.swap_total + " MB" : "No swap");

                // Memory bar
                var memBar = document.getElementById("mem-bar");
                var memBarPct = document.getElementById("mem-bar-pct");
                if (memBar) {
                    memBar.style.width = data.mem_pct + "%";
                    memBar.className = "sys-bar-fill";
                    if (data.mem_pct >= 90) memBar.classList.add("bar-critical");
                    else if (data.mem_pct >= 70) memBar.classList.add("bar-warning");
                    else memBar.classList.add("bar-normal");
                }
                if (memBarPct) memBarPct.textContent = data.mem_pct + "%";

                // Disk table
                var tbody = document.getElementById("disk-body");
                if (tbody && data.disks) {
                    while (tbody.firstChild) tbody.removeChild(tbody.firstChild);

                    for (var i = 0; i < data.disks.length; i++) {
                        var d = data.disks[i];
                        var tr = document.createElement("tr");

                        var fields = [d.filesystem, d.size, d.used, d.available];
                        for (var j = 0; j < fields.length; j++) {
                            var td = document.createElement("td");
                            td.textContent = fields[j];
                            tr.appendChild(td);
                        }

                        // Usage bar cell
                        var tdBar = document.createElement("td");
                        var barWrap = document.createElement("div");
                        barWrap.className = "sys-bar-inline";
                        var bar = document.createElement("div");
                        bar.className = "sys-bar-fill-inline";
                        if (d.pct >= 90) bar.classList.add("bar-critical");
                        else if (d.pct >= 70) bar.classList.add("bar-warning");
                        else bar.classList.add("bar-normal");
                        bar.style.width = d.pct + "%";
                        barWrap.appendChild(bar);
                        var pctSpan = document.createElement("span");
                        pctSpan.className = "sys-bar-pct-inline";
                        pctSpan.textContent = d.pct + "%";
                        tdBar.appendChild(barWrap);
                        tdBar.appendChild(pctSpan);
                        tr.appendChild(tdBar);

                        var tdMount = document.createElement("td");
                        tdMount.textContent = d.mount;
                        tr.appendChild(tdMount);

                        tbody.appendChild(tr);
                    }
                }

                secondsLeft = 10;
                setText("refresh-indicator", "Auto-refresh: 10s");
            })
            .catch(function () {
                setText("refresh-indicator", "Refresh failed — retrying...");
            });
    }

    function startCountdown() {
        if (countdownTimer) clearInterval(countdownTimer);
        secondsLeft = 10;
        countdownTimer = setInterval(function () {
            secondsLeft--;
            if (secondsLeft < 0) secondsLeft = 10;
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

    window.__sysRefresh = manualRefresh;

    document.addEventListener("visibilitychange", function () {
        if (document.hidden) stopRefresh(); else startRefresh();
    });

    startRefresh();
})();
