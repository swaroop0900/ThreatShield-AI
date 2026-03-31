#!/usr/bin/env python3
"""
ThreatDetector Web UI - Flask Application
2026-03-25 - Web interface for Isolation Forest Threat Detection system.
Authenticates against system PAM for root user login.
"""

import os
import re
import sys
import json
import time
import secrets
import logging
import subprocess
import crypt
import spwd
from datetime import datetime, timedelta
from functools import wraps
from logging.handlers import RotatingFileHandler

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, jsonify
)

# ============================================================
# 2026-03-25 - Load webapp config from config.json
# ============================================================
def load_webapp_config():
    """Load webapp configuration from webapp/config.json."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    if not os.path.exists(config_path):
        print(f"\033[91m[ERROR] Webapp config not found: {config_path}\033[0m")
        sys.exit(1)
    with open(config_path, "r") as f:
        return json.load(f)

config = load_webapp_config()

# ============================================================
# 2026-03-25 - Flask app initialization
# ============================================================
app = Flask(__name__)

# Generate or load persistent secret key
secret_key_path = os.path.join(config["paths"]["project_root"], config["app"]["secret_key_file"])
if os.path.exists(secret_key_path):
    with open(secret_key_path, "r") as f:
        app.secret_key = f.read().strip()
else:
    app.secret_key = secrets.token_hex(32)
    os.makedirs(os.path.dirname(secret_key_path), exist_ok=True)
    with open(secret_key_path, "w") as f:
        f.write(app.secret_key)
    os.chmod(secret_key_path, 0o600)

app.permanent_session_lifetime = timedelta(minutes=config["auth"]["session_timeout_minutes"])

# ============================================================
# 2026-03-25 - Logging setup for webapp
# ============================================================
def setup_webapp_logging():
    """Configure rotating file logger for the webapp."""
    project_root = config["paths"]["project_root"]
    log_file = os.path.join(project_root, config["paths"]["log_file"])
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger("webapp")
    logger.setLevel(logging.INFO)

    handler = RotatingFileHandler(log_file, maxBytes=5*1024*1024, backupCount=3)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)
    return logger

logger = setup_webapp_logging()

# ============================================================
# 2026-03-25 - Track failed login attempts per IP
# ============================================================
login_attempts = {}

# ============================================================
# 2026-03-25 - PAM/system authentication for allowed users
# ============================================================
def authenticate_system_user(username, password):
    """Authenticate against the system shadow password database.
    Only users listed in config auth.allowed_users are permitted.
    Returns True if credentials are valid, False otherwise."""
    if username not in config["auth"]["allowed_users"]:
        return False
    try:
        # Read the shadow entry for the user
        shadow_entry = spwd.getspnam(username)
        stored_hash = shadow_entry.sp_pwdp
        # Locked or disabled accounts
        if stored_hash in ("!", "*", "!!", ""):
            return False
        # Verify password against stored hash
        return crypt.crypt(password, stored_hash) == stored_hash
    except (KeyError, PermissionError):
        return False

# ============================================================
# 2026-03-25 - Login required decorator
# ============================================================
def login_required(f):
    """Decorator to protect routes that require authentication."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# ============================================================
# 2026-03-25 - Check if IP is locked out from login attempts
# ============================================================
def is_locked_out(client_ip):
    """Check if a client IP has exceeded max login attempts."""
    if client_ip not in login_attempts:
        return False
    attempts, last_attempt = login_attempts[client_ip]
    lockout_seconds = config["auth"]["lockout_duration_minutes"] * 60
    if attempts >= config["auth"]["max_login_attempts"]:
        if time.time() - last_attempt < lockout_seconds:
            return True
        # Lockout expired, reset
        del login_attempts[client_ip]
    return False

def record_failed_attempt(client_ip):
    """Record a failed login attempt for rate limiting."""
    if client_ip in login_attempts:
        attempts, _ = login_attempts[client_ip]
        login_attempts[client_ip] = (attempts + 1, time.time())
    else:
        login_attempts[client_ip] = (1, time.time())

def clear_attempts(client_ip):
    """Clear failed login attempts after successful login."""
    login_attempts.pop(client_ip, None)

# ============================================================
# Routes
# ============================================================

# 2026-03-25 - Login page route
@app.route("/login", methods=["GET", "POST"])
def login():
    """Handle user login with system PAM authentication."""
    if session.get("logged_in"):
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        client_ip = request.remote_addr
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if is_locked_out(client_ip):
            lockout_min = config["auth"]["lockout_duration_minutes"]
            flash(f"Too many failed attempts. Try again in {lockout_min} minutes.", "error")
            logger.warning(f"Locked out login attempt from {client_ip} for user '{username}'")
            return render_template("login.html", config=config)

        if authenticate_system_user(username, password):
            session.permanent = True
            session["logged_in"] = True
            session["username"] = username
            clear_attempts(client_ip)
            logger.info(f"Successful login: user='{username}' from {client_ip}")
            return redirect(url_for("dashboard"))
        else:
            record_failed_attempt(client_ip)
            flash("Invalid username or password.", "error")
            logger.warning(f"Failed login: user='{username}' from {client_ip}")

    return render_template("login.html", config=config)

# 2026-03-25 - Logout route
@app.route("/logout")
def logout():
    """Clear session and redirect to login."""
    username = session.get("username", "unknown")
    session.clear()
    logger.info(f"User '{username}' logged out")
    return redirect(url_for("login"))

# 2026-03-25 - Dashboard page
@app.route("/")
@app.route("/dashboard")
@login_required
def dashboard():
    """Main dashboard page."""
    return render_template("dashboard.html", config=config, active_page="dashboard")

# 2026-03-25 - Settings page
@app.route("/settings")
@login_required
def settings():
    """Settings page."""
    return render_template("settings.html", config=config, active_page="settings")

# 2026-03-25 - Monitoring page
@app.route("/monitoring")
@login_required
def monitoring():
    """Monitoring page."""
    return render_template("monitoring.html", config=config, active_page="monitoring")

# 2026-03-27 - System Resources page
@app.route("/monitoring/system-resources")
@login_required
def system_resources():
    """System resources page showing CPU, Memory, and Disk stats."""
    return render_template("system_resources.html", config=config, active_page="system_resources")

# 2026-03-27 - System Resources API endpoint for auto-refresh
@app.route("/api/system-resources")
@login_required
def api_system_resources():
    """JSON endpoint returning system resource metrics."""
    data = {}

    # Load average
    try:
        with open("/proc/loadavg", "r") as f:
            parts = f.read().split()
            data["load_1m"] = parts[0]
            data["load_5m"] = parts[1]
            data["load_15m"] = parts[2]
    except Exception:
        data["load_1m"] = data["load_5m"] = data["load_15m"] = "--"

    # CPU count
    try:
        with open("/proc/cpuinfo", "r") as f:
            data["cpu_cores"] = sum(1 for line in f if line.startswith("processor"))
    except Exception:
        data["cpu_cores"] = "--"

    # Memory
    mem_output = _run_cmd(["free", "-m"])
    data["mem_total"] = 0
    data["mem_used"] = 0
    data["mem_free"] = 0
    data["mem_available"] = 0
    data["mem_buffers"] = 0
    data["mem_cached"] = 0
    data["mem_pct"] = 0
    data["swap_total"] = 0
    data["swap_used"] = 0
    data["swap_pct"] = 0
    if mem_output:
        for line in mem_output.splitlines():
            parts = line.split()
            if line.startswith("Mem:"):
                data["mem_total"] = int(parts[1])
                data["mem_used"] = int(parts[2])
                data["mem_free"] = int(parts[3])
                data["mem_buffers"] = int(parts[4]) if len(parts) > 4 else 0
                data["mem_cached"] = int(parts[5]) if len(parts) > 5 else 0
                data["mem_available"] = int(parts[6]) if len(parts) > 6 else 0
                if data["mem_total"] > 0:
                    data["mem_pct"] = int(data["mem_used"] / data["mem_total"] * 100)
            elif line.startswith("Swap:"):
                data["swap_total"] = int(parts[1])
                data["swap_used"] = int(parts[2])
                if data["swap_total"] > 0:
                    data["swap_pct"] = int(data["swap_used"] / data["swap_total"] * 100)

    # Disk
    disk_output = _run_cmd(["df", "-h"])
    data["disks"] = []
    if disk_output:
        lines = disk_output.splitlines()
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 6 and parts[0].startswith("/"):
                data["disks"].append({
                    "filesystem": parts[0],
                    "size": parts[1],
                    "used": parts[2],
                    "available": parts[3],
                    "pct": int(parts[4].replace("%", "")),
                    "mount": parts[5],
                })

    # Uptime
    data["uptime"] = _run_cmd(["uptime", "-p"]).replace("up ", "")

    return jsonify(data)

# 2026-03-25 - About page
@app.route("/about")
@login_required
def about():
    """About page."""
    return render_template("about.html", config=config, active_page="about")

# 2026-03-25 - Help page
@app.route("/help")
@login_required
def help_page():
    """Help page."""
    return render_template("help.html", config=config, active_page="help")

# ============================================================
# 2026-03-27 - Security section routes
# ============================================================

# 2026-03-27 - Firewall page — displays live nftables ruleset from server
@app.route("/security/firewall")
@login_required
def firewall():
    """Firewall page showing nftables rules, sets, and counters."""
    nft_data = {"ruleset": "", "tables": [], "sets": {}, "error": None}
    try:
        result = subprocess.run(
            ["nft", "-a", "list", "ruleset"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            nft_data["ruleset"] = result.stdout
            # Parse table names
            for line in result.stdout.splitlines():
                line = line.strip()
                if line.startswith("table "):
                    parts = line.split()
                    if len(parts) >= 3:
                        nft_data["tables"].append({"family": parts[1], "name": parts[2]})
            # Fetch named sets
            for table in nft_data["tables"]:
                set_result = subprocess.run(
                    ["nft", "list", "sets", table["family"], table["name"]],
                    capture_output=True, text=True, timeout=5
                )
                if set_result.returncode == 0:
                    nft_data["sets"][table["name"]] = set_result.stdout
        else:
            nft_data["error"] = result.stderr
    except subprocess.TimeoutExpired:
        nft_data["error"] = "nft command timed out"
    except Exception as e:
        nft_data["error"] = str(e)

    return render_template("firewall.html", config=config, active_page="firewall", nft=nft_data)

# ============================================================
# 2026-03-27 - Dashboard data collection helpers
# ============================================================

# 2026-03-27 - Regex to parse detection log lines
_DETECTION_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - \w+ - "
    r"(NORMAL|SUSPICIOUS|ATTACK) \| Score: ([\d.]+) \| (\w+) \| "
    r"([^(]+)\([^)]*\):(\S+) -> ([^(]+)\([^)]*\):(\S+) \| "
    r"(\w+)/(\S+) \| Size: (\d+) \| Rate: ([\d.]+)/s"
)

# 2026-03-27 - Regex to parse session summary lines
_SUMMARY_RE = re.compile(
    r"Session summary - Duration: ([\d.]+)s, Total: (\d+), Normal: (\d+), "
    r"Suspicious: (\d+), Attack: (\d+), Blocked: (\d+), "
    r"Trainer-Exempt: (\d+), Transit-Skipped: (\d+), Config-Reloads: (\d+)"
)


# 2026-03-27 - Run a shell command and return stdout, handling errors gracefully
def _run_cmd(cmd, timeout=5):
    """Run a command and return its stdout. Returns empty string on failure."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return result.stdout.strip() if result.returncode == 0 else ""
    except (subprocess.TimeoutExpired, Exception):
        return ""


# 2026-03-27 - Collect all dashboard metrics from system and log files
def get_dashboard_data():
    """Collect detector status, session stats, recent detections, and system health.
    All data is read from real system sources — no mock data."""
    project_root = config["paths"]["project_root"]
    data = {}

    # --- Detector status ---
    status = _run_cmd(["systemctl", "is-active", "threatdetector.service"])
    data["detector_status"] = status if status else "unknown"

    # --- Server uptime ---
    data["uptime"] = _run_cmd(["uptime", "-p"]).replace("up ", "")

    # --- Model age ---
    model_path = os.path.join(project_root, "models", "isolation_forest.pkl")
    if os.path.exists(model_path):
        mtime = os.path.getmtime(model_path)
        data["model_trained"] = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
        age_seconds = time.time() - mtime
        if age_seconds < 3600:
            data["model_age"] = f"{int(age_seconds / 60)}m ago"
        elif age_seconds < 86400:
            data["model_age"] = f"{int(age_seconds / 3600)}h ago"
        else:
            data["model_age"] = f"{int(age_seconds / 86400)}d ago"
    else:
        data["model_trained"] = "Not trained"
        data["model_age"] = "N/A"

    # --- Blocked IPs count from nftables ---
    nft_output = _run_cmd(["nft", "list", "set", "inet", "isolation_filter", "blocked_ips"])
    blocked_count = nft_output.count("expires")
    data["blocked_count"] = blocked_count

    # --- Session stats from last summary line in log ---
    log_file = os.path.join(project_root, "logs", "threat_detector.log")
    data["session"] = {
        "duration": "0", "total": 0, "normal": 0, "suspicious": 0,
        "attack": 0, "blocked": 0, "trainer_exempt": 0,
        "transit_skipped": 0, "throughput": "0.0"
    }

    # --- Recent detections (last 25 SUSPICIOUS/ATTACK) ---
    detections = []

    if os.path.exists(log_file):
        # Read last 2000 lines for summary + detections
        tail_output = _run_cmd(["tail", "-n", "2000", log_file], timeout=3)
        if tail_output:
            lines = tail_output.splitlines()

            # Find last session summary
            for line in reversed(lines):
                m = _SUMMARY_RE.search(line)
                if m:
                    duration = float(m.group(1))
                    total = int(m.group(2))
                    data["session"] = {
                        "duration": f"{duration:.0f}",
                        "total": total,
                        "normal": int(m.group(3)),
                        "suspicious": int(m.group(4)),
                        "attack": int(m.group(5)),
                        "blocked": int(m.group(6)),
                        "trainer_exempt": int(m.group(7)),
                        "transit_skipped": int(m.group(8)),
                        "throughput": f"{total / duration:.1f}" if duration > 0 else "0.0"
                    }
                    break

            # Parse recent detections (scan from end)
            for line in reversed(lines):
                if len(detections) >= 25:
                    break
                m = _DETECTION_RE.match(line)
                if m:
                    detections.append({
                        "time": m.group(1).split(" ")[1],
                        "classification": m.group(2),
                        "score": m.group(3),
                        "direction": m.group(4),
                        "src_ip": m.group(5),
                        "src_port": m.group(6),
                        "dst_ip": m.group(7),
                        "dst_port": m.group(8),
                        "protocol": m.group(9),
                        "flags": m.group(10),
                        "size": m.group(11),
                        "rate": m.group(12),
                    })

            detections.reverse()

    data["recent_detections"] = detections

    # --- System health ---
    # Load average
    loadavg = ""
    try:
        with open("/proc/loadavg", "r") as f:
            parts = f.read().split()
            loadavg = f"{parts[0]}, {parts[1]}, {parts[2]}"
    except Exception:
        pass
    data["load"] = loadavg

    # Memory
    mem_output = _run_cmd(["free", "-m"])
    data["memory_used"] = 0
    data["memory_total"] = 0
    data["memory_pct"] = 0
    if mem_output:
        for line in mem_output.splitlines():
            if line.startswith("Mem:"):
                parts = line.split()
                data["memory_total"] = int(parts[1])
                data["memory_used"] = int(parts[2])
                if data["memory_total"] > 0:
                    data["memory_pct"] = int(data["memory_used"] / data["memory_total"] * 100)
                break

    # Disk
    disk_output = _run_cmd(["df", "-h", "/"])
    data["disk_used"] = ""
    data["disk_total"] = ""
    data["disk_pct"] = 0
    if disk_output:
        lines = disk_output.splitlines()
        if len(lines) >= 2:
            parts = lines[1].split()
            data["disk_total"] = parts[1]
            data["disk_used"] = parts[2]
            data["disk_pct"] = int(parts[4].replace("%", ""))

    return data


# 2026-03-27 - Dashboard API endpoint for AJAX auto-refresh
@app.route("/api/dashboard")
@login_required
def api_dashboard():
    """JSON endpoint returning all dashboard metrics for auto-refresh."""
    return jsonify(get_dashboard_data())


# 2026-03-27 - Regex to parse all detection log lines (NORMAL, SUSPICIOUS, ATTACK)
_ALL_DETECTION_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}),\d+ - \w+ - "
    r"(NORMAL|SUSPICIOUS|ATTACK) \| Score: ([\d.]+) \| \w+ \| "
    r"([^(]+)\([^)]*\):\S+ -> [^(]+\([^)]*\):(\S+) \| "
    r"(\w+)/\S+"
)


# 2026-03-27 - Collect graph data from detection logs for dashboard charts.
# Parses all SUSPICIOUS/ATTACK entries for score distribution, temporal patterns,
# top source IPs, protocol breakdown, and hourly detection rates.
def get_graph_data():
    """Parse detection logs and return data for dashboard graphs."""
    project_root = config["paths"]["project_root"]
    log_file = os.path.join(project_root, "logs", "threat_detector.log")

    scores = []
    score_times = []
    ip_scores = {}
    protocol_counts = {}
    hourly_counts = {}

    if not os.path.exists(log_file):
        return {"scores": [], "score_times": [], "top_ips": [],
                "protocols": {}, "hourly": {}}

    tail_output = _run_cmd(["tail", "-n", "5000", log_file], timeout=5)
    if not tail_output:
        return {"scores": [], "score_times": [], "top_ips": [],
                "protocols": {}, "hourly": {}}

    for line in tail_output.splitlines():
        m = _ALL_DETECTION_RE.match(line)
        if not m:
            # Also try the existing SUSPICIOUS/ATTACK regex
            m2 = _DETECTION_RE.match(line)
            if m2:
                score = float(m2.group(3))
                time_str = m2.group(1).split(" ")[1][:5]
                src_ip = m2.group(5)
                protocol = m2.group(9)
                hour = m2.group(1).split(" ")[1][:2] + ":00"

                scores.append(score)
                score_times.append({"time": time_str, "score": score})

                if src_ip not in ip_scores:
                    ip_scores[src_ip] = {"total": 0.0, "count": 0}
                ip_scores[src_ip]["total"] += score
                ip_scores[src_ip]["count"] += 1

                protocol_counts[protocol] = protocol_counts.get(protocol, 0) + 1
                hourly_counts[hour] = hourly_counts.get(hour, 0) + 1
            continue

        score = float(m.group(4))
        time_str = m.group(2)[:5]
        src_ip = m.group(5)
        protocol = m.group(7)
        hour = m.group(2)[:2] + ":00"

        scores.append(score)
        score_times.append({"time": time_str, "score": score})

        if src_ip not in ip_scores:
            ip_scores[src_ip] = {"total": 0.0, "count": 0}
        ip_scores[src_ip]["total"] += score
        ip_scores[src_ip]["count"] += 1

        protocol_counts[protocol] = protocol_counts.get(protocol, 0) + 1
        hourly_counts[hour] = hourly_counts.get(hour, 0) + 1

    # Score distribution bins (0.0-0.1, 0.1-0.2, ..., 0.9-1.0)
    bins = [0] * 10
    for s in scores:
        idx = min(int(s * 10), 9)
        bins[idx] += 1

    # Top 8 IPs by average score
    top_ips = []
    for ip, data in ip_scores.items():
        avg = data["total"] / data["count"]
        top_ips.append({"ip": ip, "avg_score": round(avg, 3), "count": data["count"]})
    top_ips.sort(key=lambda x: x["avg_score"], reverse=True)
    top_ips = top_ips[:8]

    # Limit score_times to last 100 points for scatter plot
    score_times = score_times[-100:]

    # Sort hourly counts
    hourly_sorted = dict(sorted(hourly_counts.items()))

    return {
        "score_bins": bins,
        "bin_labels": ["0.0-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5",
                       "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-1.0"],
        "score_times": score_times,
        "top_ips": top_ips,
        "protocols": protocol_counts,
        "hourly": hourly_sorted,
        "total_scores": len(scores),
    }


# 2026-03-27 - Graph data API endpoint for dashboard charts
@app.route("/api/graphs")
@login_required
def api_graphs():
    """JSON endpoint returning parsed log data for dashboard charts."""
    return jsonify(get_graph_data())


# ============================================================
# 2026-03-25 - Main entry point
# ============================================================
if __name__ == "__main__":
    logger.info(f"ThreatDetector WebUI starting on {config['app']['host']}:{config['app']['port']}")
    app.run(
        host=config["app"]["host"],
        port=config["app"]["port"],
        debug=config["app"]["debug"]
    )
