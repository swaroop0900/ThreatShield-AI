#!/usr/bin/env python3
"""
Isolation Forest Network Threat Detection - V3 (Trainer Group Exemption)

Created: 2026-02-19
Purpose: Extends v2 threat_detector_v2.py with trainer group awareness.
         Hosts in the trainer_group run a traffic_generator script that
         produces genuine HTTP/HTTPS traffic (ports 80/443) to train the
         Isolation Forest model. During detection, traffic from trainer
         group hosts is detected and scored but NEVER added to the
         nftables block list. v1 and v2 remain untouched.
"""

import os
import re
import sys
import json
import time
import signal
import logging
import tarfile
import subprocess
import threading
import argparse
import ipaddress
from datetime import datetime
from logging.handlers import RotatingFileHandler

# 2026-02-20 - Regex to strip ANSI escape codes from colored console output
# before writing to the log file. Console uses ANSI colors for readability;
# log file stores clean text for parsing and analysis.
_ANSI_RE = re.compile(r'\033\[[0-9;]*m')

# 2026-03-27 - Regex to match successful SSH authentication lines in /var/log/auth.log.
# Matches both publickey and password authentication methods, extracts the source IP.
_SSH_ACCEPTED_RE = re.compile(r'Accepted\s+\S+\s+for\s+\S+\s+from\s+([\d.]+)\s+port')

# ============================================================
# Ensure project root is on sys.path so core.threat_detector is importable
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.base import (
    load_config, setup_logging, Colors, print_banner,
    TrafficTracker, PROTOCOL_MAP, is_noise_packet, extract_features,
    train_model, save_model, load_model,
    calculate_anomaly_score, classify_threat, ThreatDetector
)
from scapy.all import sniff, IP, TCP, UDP, conf


# ============================================================
# 0. V3 Config Loader - Loads config.json with trainer_group support
# ============================================================

# 2026-02-19 - Load config.json for v3, adds trainer_group precompilation
def load_config_v3():
    """Load configuration from config/config.json relative to project root.
    V3 uses its own config file separate from v1 and v2.
    Precompiles trainer_group IPs/networks for fast lookup."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(project_root, "config", "config.json")

    if not os.path.exists(config_path):
        print(f"\033[91m[ERROR] V3 config not found: {config_path}\033[0m")
        sys.exit(1)

    with open(config_path, "r") as f:
        config = json.load(f)

    # Store project root in config for path resolution
    config["project_root"] = project_root

    # Create required directories
    for dir_key in ["tmp_dir", "models_dir", "logs_dir"]:
        dir_path = os.path.join(project_root, config["paths"][dir_key])
        os.makedirs(dir_path, exist_ok=True)

    # Precompile whitelisted CIDR networks into ip_network objects for fast lookup
    if config["whitelisted"]["enabled"]:
        compiled_nets = []
        for cidr in config["whitelisted"]["networks"]:
            compiled_nets.append(ipaddress.ip_network(cidr, strict=False))
        config["whitelisted"]["_compiled_networks"] = compiled_nets
        config["whitelisted"]["_ip_set"] = set(config["whitelisted"]["ips"])
    else:
        config["whitelisted"]["_compiled_networks"] = []
        config["whitelisted"]["_ip_set"] = set()

    # Precompile SSH whitelist IPs and CIDR networks for fast lookup
    ssh_wl = config["nftables"].get("ssh_whitelist", {})
    if ssh_wl.get("enabled", False):
        ssh_ip_set = set(ssh_wl.get("ips", []))
        ssh_compiled_nets = []
        for cidr in ssh_wl.get("networks", []):
            ssh_compiled_nets.append(ipaddress.ip_network(cidr, strict=False))
        config["nftables"]["ssh_whitelist"]["_ip_set"] = ssh_ip_set
        config["nftables"]["ssh_whitelist"]["_compiled_networks"] = ssh_compiled_nets
    else:
        config["nftables"]["ssh_whitelist"] = {
            "enabled": False, "_ip_set": set(), "_compiled_networks": []
        }

    # 2026-02-19 - Precompile trainer_group IPs and CIDR networks for fast is_trainer_group lookup
    trainer = config.get("trainer_group", {})
    if trainer.get("enabled", False):
        trainer_ip_set = set(trainer.get("ips", []))
        trainer_compiled_nets = []
        for cidr in trainer.get("networks", []):
            trainer_compiled_nets.append(ipaddress.ip_network(cidr, strict=False))
        trainer_ports_set = set(trainer.get("ports", []))
        config["trainer_group"]["_ip_set"] = trainer_ip_set
        config["trainer_group"]["_compiled_networks"] = trainer_compiled_nets
        config["trainer_group"]["_ports_set"] = trainer_ports_set
    else:
        config["trainer_group"] = {
            "enabled": False,
            "_ip_set": set(),
            "_compiled_networks": [],
            "_ports_set": set(),
            "ips": [],
            "networks": [],
            "ports": []
        }

    return config


# ============================================================
# 0b. Archiving Log Rotation - Archives oldest log to .tar.gz before rollover
# ============================================================

# 2026-02-20 - Custom RotatingFileHandler that archives the oldest rotated log file
# to a .tar.gz archive before standard rollover overwrites it. Ensures no log data
# is lost when rotation pushes past backup_count.
class ArchivingRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that archives the oldest log to .tar.gz before it gets overwritten.

    Standard RotatingFileHandler rotates: .log -> .log.1 -> .log.2 -> .log.3
    When .log.3 would be overwritten, this handler first archives it to
    logs/archive/threat_detector_YYYYMMDD_HHMMSS.tar.gz before proceeding
    with normal rotation."""

    def __init__(self, filename, archive_dir, **kwargs):
        self.archive_dir = archive_dir
        os.makedirs(archive_dir, exist_ok=True)
        super().__init__(filename, **kwargs)

    def doRollover(self):
        # Archive the oldest rotated file (.backupCount) before standard rotation overwrites it
        oldest = self.baseFilename + "." + str(self.backupCount)
        if os.path.exists(oldest):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base = os.path.basename(self.baseFilename)
            archive_path = os.path.join(self.archive_dir, f"{base}_{timestamp}.tar.gz")
            try:
                with tarfile.open(archive_path, "w:gz") as tar:
                    tar.add(oldest, arcname=os.path.basename(oldest))
                # Log to stderr since the file handler is mid-rollover
                sys.stderr.write(f"[LOG-ARCHIVE] Archived {oldest} -> {archive_path}\n")
            except Exception as e:
                sys.stderr.write(f"[LOG-ARCHIVE] Failed to archive {oldest}: {e}\n")
        super().doRollover()


# 2026-02-20 - V3 logging setup using ArchivingRotatingFileHandler for log rotation with archiving.
# Replaces v1 setup_logging() to use the custom handler that preserves old logs as .tar.gz archives.
def setup_logging_v3(config):
    """Configure logging with archiving rotation for v3.
    Uses ArchivingRotatingFileHandler that archives the oldest log to .tar.gz
    before it gets overwritten during rotation.

    Args:
        config: The full config dictionary from load_config_v3()

    Returns:
        logging.Logger: Configured logger instance with archiving rotation handler.
    """
    project_root = config["project_root"]
    log_file = os.path.join(project_root, config["logging"]["log_file"])
    log_level = getattr(logging, config["logging"]["log_level"].upper(), logging.INFO)
    max_bytes = config["logging"]["max_log_size_mb"] * 1024 * 1024
    backup_count = config["logging"]["backup_count"]
    archive_dir = os.path.join(project_root, config["logging"].get("archive_dir", "logs/archive/"))

    logger = logging.getLogger("threat_detector")
    logger.setLevel(log_level)

    # Remove existing handlers to avoid duplicate output on reload
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # File handler with archiving rotation
    file_handler = ArchivingRotatingFileHandler(
        log_file,
        archive_dir=archive_dir,
        maxBytes=max_bytes,
        backupCount=backup_count
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(file_handler)

    return logger


# ============================================================
# 1. Trainer Group Check - Detect but exempt from blocking
# ============================================================

# 2026-02-19 - Check if a packet originates from a trainer group host targeting trainer ports.
# Trainer group hosts run traffic_generator to produce genuine HTTP/HTTPS training traffic.
# Their traffic is processed and scored normally but NEVER added to the nftables block list.
def is_trainer_group(src_ip, dst_port, trainer_config):
    """
    Check if a packet is from a trainer group host targeting trainer ports.

    Trainer group hosts run the traffic_generator script that produces
    genuine HTTP/HTTPS traffic (ports 80/443) used to train the Isolation
    Forest model. Unlike is_noise_packet which discards traffic entirely,
    is_trainer_group allows traffic to be detected and scored but exempts
    the source IP from being added to the nftables block list.

    Args:
        src_ip: Source IP address of the packet
        dst_port: Destination port of the packet
        trainer_config: The trainer_group section from config.json
            with precompiled _ip_set, _compiled_networks, and _ports_set

    Returns:
        True if source IP is a trainer host AND dst_port is a trainer port.
        False otherwise (packet should follow normal blocking rules).
    """
    if not trainer_config.get("enabled", False):
        return False

    # Check if destination port is a trainer port (80, 443)
    if dst_port not in trainer_config["_ports_set"]:
        return False

    # Check exact IP match first (fast set lookup)
    if src_ip in trainer_config["_ip_set"]:
        return True

    # Check CIDR network ranges
    try:
        src_addr = ipaddress.ip_address(src_ip)
        for network in trainer_config["_compiled_networks"]:
            if src_addr in network:
                return True
    except ValueError:
        pass

    return False


# ============================================================
# 2. NFTablesManager - Reused from v2 (firewall rule management)
# ============================================================

# 2026-02-18 - Manage nftables rules for blocking attacker IPs detected by the Isolation Forest model
class NFTablesManager:
    """Manage nftables firewall rules for blocking attacker IPs."""

    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.nft_config = config["nftables"]
        self.table_name = self.nft_config["table_name"]
        self.chain_name = self.nft_config["chain_name"]
        self.set_name = self.nft_config["set_name"]
        self.block_duration = self.nft_config["block_duration_minutes"]
        self.log_blocked = self.nft_config["log_blocked"]
        # SSH whitelist: precompiled sets for fast lookup
        self.ssh_whitelist_ips = self.nft_config["ssh_whitelist"].get("_ip_set", set())
        self.ssh_whitelist_nets = self.nft_config["ssh_whitelist"].get("_compiled_networks", [])
        self.ssh_whitelist_enabled = self.nft_config["ssh_whitelist"].get("enabled", False)
        # Internal tracking dict: {ip_str: block_timestamp}
        self.blocked_ips = {}
        self.lock = threading.Lock()

    # 2026-02-20 - Print to console with ANSI colors AND log to file with clean text.
    # Ensures every operational message appears in both journal and the log file.
    def _lp(self, msg, level="info"):
        """Log-and-print: outputs to console (with colors) and log file (stripped)."""
        print(msg)
        clean = _ANSI_RE.sub('', msg).strip()
        if clean:
            getattr(self.logger, level)(clean)

    # 2026-02-18 - Execute an nftables command via subprocess with error handling
    def _run_nft(self, cmd_args):
        """Execute an nft command. cmd_args is a list of arguments after 'nft'."""
        full_cmd = ["sudo", "nft"] + cmd_args
        try:
            result = subprocess.run(
                full_cmd,
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode != 0:
                stderr = result.stderr.strip()
                self.logger.error("nft command failed: %s | stderr: %s", " ".join(full_cmd), stderr)
                return False, stderr
            return True, result.stdout.strip()
        except subprocess.TimeoutExpired:
            self.logger.error("nft command timed out: %s", " ".join(full_cmd))
            return False, "timeout"
        except Exception as e:
            self.logger.error("nft command exception: %s | %s", " ".join(full_cmd), str(e))
            return False, str(e)

    # 2026-02-19 - Verify persistent nftables rules are loaded (managed by nftables.service)
    def verify_nftables_ready(self):
        """Verify that the persistent nftables table and blocked_ips set exist.
        Base rules are managed by nftables.service via /etc/nftables.conf.
        V3 only adds/reads IPs from the existing blocked_ips set."""
        table = self.table_name
        set_name = self.set_name

        self._lp(f"\n{Colors.CYAN}{Colors.BOLD}{'='*60}")
        self._lp(f"  NFTABLES: Verifying Persistent Firewall Rules")
        self._lp(f"{'='*60}{Colors.RESET}")

        # Check if the table exists
        ok, output = self._run_nft(["list", "table", "inet", table])
        if not ok:
            self._lp(f"  {Colors.RED}[ERROR] Table 'inet {table}' not found.{Colors.RESET}", "error")
            self._lp(f"  {Colors.RED}  Ensure nftables.service is running:{Colors.RESET}", "error")
            self._lp(f"  {Colors.RED}    sudo systemctl start nftables.service{Colors.RESET}", "error")
            return False
        self._lp(f"  {Colors.GREEN}[OK]{Colors.RESET} Table inet {table} exists")

        # Check if the whitelisted_ips set exists
        ok, wl_output = self._run_nft(["list", "set", "inet", table, "whitelisted_ips"])
        if not ok:
            self._lp(f"  {Colors.RED}[ERROR] Set 'whitelisted_ips' not found in table '{table}'.{Colors.RESET}", "error")
            self._lp(f"  {Colors.RED}  Check /etc/nftables.conf configuration.{Colors.RESET}", "error")
            return False
        self._lp(f"  {Colors.GREEN}[OK]{Colors.RESET} Set whitelisted_ips exists")

        # Check if the blocked_ips set exists
        ok, output = self._run_nft(["list", "set", "inet", table, set_name])
        if not ok:
            self._lp(f"  {Colors.RED}[ERROR] Set '{set_name}' not found in table '{table}'.{Colors.RESET}", "error")
            self._lp(f"  {Colors.RED}  Check /etc/nftables.conf configuration.{Colors.RESET}", "error")
            return False

        # Count currently blocked IPs in the set (count "expires" which only appears per element)
        blocked_count = output.count("expires")
        self._lp(f"  {Colors.GREEN}[OK]{Colors.RESET} Set {set_name} exists ({blocked_count} IPs currently blocked)")

        self._lp(f"\n  {Colors.GREEN}{Colors.BOLD}[NFTABLES] Persistent rules verified!{Colors.RESET}")
        return True

    # 2026-02-19 - Check if an IP is in the SSH whitelist (should never be blocked)
    def is_ssh_whitelisted(self, ip):
        """Check if an IP is in the SSH whitelist. These IPs are never blocked."""
        if not self.ssh_whitelist_enabled:
            return False
        # Check exact IP match first (fast set lookup)
        if ip in self.ssh_whitelist_ips:
            return True
        # Check CIDR network ranges
        try:
            addr = ipaddress.ip_address(ip)
            for network in self.ssh_whitelist_nets:
                if addr in network:
                    return True
        except ValueError:
            pass
        return False

    # 2026-02-18 - Block an attacker IP by adding it to the nftables blocked set with timeout
    def block_ip(self, ip):
        """Add an IP to the nftables blocked set with configured timeout."""
        with self.lock:
            # Skip if already blocked
            if ip in self.blocked_ips:
                return True

            # 2026-02-19 - Skip blocking SSH-whitelisted IPs (defense in depth)
            if self.is_ssh_whitelisted(ip):
                self.logger.info("Skipped blocking SSH-whitelisted IP: %s", ip)
                return False

            timeout_str = f"{self.block_duration}m"
            ok, _ = self._run_nft([
                "add", "element", "inet", self.table_name, self.set_name,
                "{", ip, "timeout", timeout_str, "}"
            ])

            if ok:
                self.blocked_ips[ip] = time.time()
                if self.log_blocked:
                    self.logger.warning("BLOCKED IP: %s for %s minutes", ip, self.block_duration)
                return True
            else:
                self.logger.error("Failed to block IP: %s", ip)
                return False

    # 2026-02-18 - Manually unblock a specific IP from the nftables blocked set
    def unblock_ip(self, ip):
        """Remove an IP from the nftables blocked set."""
        with self.lock:
            ok, _ = self._run_nft([
                "delete", "element", "inet", self.table_name, self.set_name,
                "{", ip, "}"
            ])
            if ok:
                self.blocked_ips.pop(ip, None)
                self.logger.info("UNBLOCKED IP: %s", ip)
                return True
            else:
                self.logger.error("Failed to unblock IP: %s", ip)
                return False

    # 2026-02-18 - Check if an IP is currently tracked as blocked
    def is_blocked(self, ip):
        """Check if an IP is in the internal blocked dict."""
        with self.lock:
            return ip in self.blocked_ips

    # 2026-02-18 - Return count of currently blocked IPs
    def get_blocked_count(self):
        """Return count of currently blocked IPs."""
        with self.lock:
            return len(self.blocked_ips)

    # 2026-02-18 - List all blocked IPs with remaining block time
    def list_blocked(self):
        """Return list of blocked IPs with remaining time in seconds."""
        with self.lock:
            now = time.time()
            duration_secs = self.block_duration * 60
            result = []
            for ip, block_time in self.blocked_ips.items():
                elapsed = now - block_time
                remaining = max(0, duration_secs - elapsed)
                result.append((ip, remaining))
            return result

    # 2026-02-18 - Remove expired IPs from internal tracking dict (nftables handles actual timeout)
    def cleanup_expired(self):
        """Remove IPs past their block_duration from internal tracking dict.
        nftables handles actual firewall timeout via the timeout flag."""
        with self.lock:
            now = time.time()
            duration_secs = self.block_duration * 60
            expired = [ip for ip, ts in self.blocked_ips.items()
                       if now - ts >= duration_secs]
            for ip in expired:
                del self.blocked_ips[ip]
                self.logger.info("Expired block removed from tracking: %s", ip)
            return len(expired)

    # 2026-02-19 - Query currently blocked IPs directly from the nftables set
    def get_nft_blocked_count(self):
        """Query the actual nftables set for the count of blocked IPs."""
        ok, output = self._run_nft(["list", "set", "inet", self.table_name, self.set_name])
        if ok:
            # Count "expires" which only appears per blocked element, not in set definition
            return output.count("expires")
        return 0

    # 2026-02-20 - Thread-safe update of runtime nftables attributes during config hot-reload.
    # Called by ThreatDetectorV3._reload_config() when the nftables section changes in config.json.
    def update_config(self, nft_config):
        """Update runtime nftables attributes from a reloaded config.
        Thread-safe: acquires self.lock before modifying attributes.

        Args:
            nft_config: The nftables section from the reloaded config.json
        """
        with self.lock:
            self.block_duration = nft_config["block_duration_minutes"]
            self.log_blocked = nft_config["log_blocked"]
            # Update SSH whitelist precompiled sets
            ssh_wl = nft_config.get("ssh_whitelist", {})
            self.ssh_whitelist_enabled = ssh_wl.get("enabled", False)
            self.ssh_whitelist_ips = ssh_wl.get("_ip_set", set())
            self.ssh_whitelist_nets = ssh_wl.get("_compiled_networks", [])
            self.nft_config = nft_config


# ============================================================
# 3. ThreatDetectorV3 - Extends v1 with blocking + trainer group exemption
# ============================================================

# 2026-02-19 - Extended threat detector that adds trainer group awareness on top of v2 blocking.
# Trainer group hosts generate genuine training traffic and are exempt from the block list.
class ThreatDetectorV3(ThreatDetector):
    """Extends ThreatDetector with nftables blocking and trainer group exemption.
    Trainer group hosts run traffic_generator to produce genuine HTTP/HTTPS
    training traffic. Their packets are detected and scored but never blocked."""

    def __init__(self):
        super().__init__()
        # 2026-02-19 - Override config with v3-specific config.json
        self.config = load_config_v3()
        # 2026-02-20 - Use v3 logging with archiving rotation handler
        self.logger = setup_logging_v3(self.config)
        # Re-initialize config-dependent attributes with v3 config
        self.traffic_filter = self.config["traffic_filter"]
        self.host_ip = self.config["network"]["host_ip"]
        self.whitelisted = self.config["whitelisted"]
        self.service_map = self.config["service_map"]
        self.flags_map = self.config["tcp_flags_map"]
        self.trainer_config = self.config["trainer_group"]
        self.blocking_enabled = True
        self.nft_manager = None
        self.cleanup_thread = None
        self._config_watcher_thread = None
        self.stats["blocked"] = 0
        self.stats["trainer_exempt"] = 0
        self.stats["transit_skipped"] = 0
        self.stats["config_reloads"] = 0
        # 2026-02-20 - Threading lock for atomic config swaps during hot-reload
        self._reload_lock = threading.Lock()
        # 2026-02-20 - Store config file path for mtime polling and reload
        self._config_path = os.path.join(
            self.config["project_root"], "config", "config.json"
        )
        # 2026-02-20 - Register SIGHUP handler for systemctl reload support
        signal.signal(signal.SIGHUP, self._sighup_handler)

    # 2026-02-20 - Print to console with ANSI colors AND log to file with clean text.
    # Ensures every operational message appears in both journal and the log file.
    def _lp(self, msg, level="info"):
        """Log-and-print: outputs to console (with colors) and log file (stripped)."""
        print(msg)
        clean = _ANSI_RE.sub('', msg).strip()
        if clean:
            getattr(self.logger, level)(clean)

    # 2026-02-18 - Background thread to periodically clean up expired IP blocks from internal tracking
    def _cleanup_loop(self):
        """Background thread: periodically clean up expired blocks from internal tracking."""
        interval = self.config["nftables"]["cleanup_interval_seconds"]
        while self.running:
            time.sleep(interval)
            if not self.running:
                break
            expired = self.nft_manager.cleanup_expired()
            if expired > 0:
                self.logger.info("Cleanup thread removed %d expired blocks", expired)

    # 2026-02-20 - SIGHUP signal handler enabling config hot-reload via systemctl reload.
    # When the service receives SIGHUP (from ExecReload=/bin/kill -HUP $MAINPID),
    # this handler triggers _reload_config() to re-read config.json without restart.
    def _sighup_handler(self, signum, frame):
        """Handle SIGHUP signal for config hot-reload via systemctl reload.
        Delegates to _reload_config() for the actual reload logic."""
        self.logger.info("SIGHUP received — triggering config reload")
        self._reload_config()

    # 2026-03-27 - Background thread to monitor /var/log/auth.log for successful SSH
    # authentications. When a valid login is detected (Accepted publickey/password),
    # the source IP is added to the runtime whitelist so that traffic from authenticated
    # SSH sessions is excluded from threat detection and scoring. Only genuinely
    # authenticated sessions are whitelisted — failed/brute-force attempts are ignored.
    def _auth_log_watcher(self):
        """Tail /var/log/auth.log and whitelist IPs with successful SSH sessions."""
        auth_log_path = self.config.get("auth_log", {}).get("path", "/var/log/auth.log")
        self._ssh_authenticated_ips = set()

        try:
            with open(auth_log_path, "r") as f:
                # Seek to end — only watch new entries
                f.seek(0, 2)
                self._lp(f"{Colors.CYAN}[AUTH] Watching {auth_log_path} for authenticated SSH sessions{Colors.RESET}")

                while self.running:
                    line = f.readline()
                    if not line:
                        time.sleep(1)
                        continue

                    m = _SSH_ACCEPTED_RE.search(line)
                    if m:
                        ip = m.group(1)
                        if ip not in self._ssh_authenticated_ips:
                            self._ssh_authenticated_ips.add(ip)
                            # Add to runtime whitelist so is_noise_packet skips this IP
                            with self._reload_lock:
                                self.whitelisted["_ip_set"].add(ip)
                            self._lp(f"{Colors.GREEN}[AUTH] Whitelisted authenticated SSH session: {ip}{Colors.RESET}")
                            self.logger.info("SSH authenticated IP auto-whitelisted: %s", ip)

        except FileNotFoundError:
            self._lp(f"{Colors.YELLOW}[AUTH] {auth_log_path} not found — SSH whitelist watcher disabled{Colors.RESET}", "warning")
        except PermissionError:
            self._lp(f"{Colors.YELLOW}[AUTH] Cannot read {auth_log_path} — SSH whitelist watcher disabled{Colors.RESET}", "warning")
        except Exception as e:
            self.logger.error("Auth log watcher error: %s", str(e))

    # 2026-02-20 - Core config hot-reload logic. Reads config.json, compares each reloadable
    # section to current config, and atomically swaps changed attributes. Non-reloadable sections
    # (network, model, training, logging, paths) are logged as warnings requiring restart.
    def _reload_config(self):
        """Re-read config.json and apply reloadable sections without restart.

        Reloadable sections (applied on the fly):
            - whitelisted (IPs, networks, domains + precompiled sets)
            - trainer_group (IPs, networks, ports + precompiled sets)
            - traffic_filter (skip_transit, skip_outbound, skip_broadcast, etc.)
            - detection thresholds (suspicious_threshold, attack_threshold)
            - nftables subset (block_duration, protected_ports, log_blocked, ssh_whitelist)
            - service_map, tcp_flags_map

        Non-reloadable sections (logged as warning):
            - network (interface, host_ip, bpf_filter — bound at sniff() time)
            - model (requires retrain)
            - training (only used in Phase 1)
            - logging, paths
        """
        with self._reload_lock:
            try:
                with open(self._config_path, "r") as f:
                    new_config = json.load(f)
            except json.JSONDecodeError as e:
                self.logger.error("Config reload failed — invalid JSON: %s", e)
                self._lp(f"  {Colors.RED}[CONFIG-RELOAD] Failed — invalid JSON: {e}{Colors.RESET}", "error")
                return
            except OSError as e:
                self.logger.error("Config reload failed — cannot read file: %s", e)
                return

            changed_sections = []
            non_reloadable_changed = []

            # Define which sections are reloadable vs non-reloadable
            reloadable_keys = [
                "whitelisted", "trainer_group", "traffic_filter",
                "detection", "nftables", "service_map", "tcp_flags_map"
            ]
            non_reloadable_keys = ["network", "model", "training", "logging", "paths"]

            # Helper to strip precompiled runtime keys (prefixed with _) for JSON comparison.
            # The old config contains _compiled_networks (IPv4Network), _ip_set (set), _ports_set
            # which are not JSON serializable. New config from file won't have these keys.
            def _strip_runtime_keys(section):
                """Remove precompiled runtime keys (prefixed with _) from a config section
                so it can be safely serialized to JSON for comparison."""
                if isinstance(section, dict):
                    return {k: _strip_runtime_keys(v) for k, v in section.items()
                            if not k.startswith("_")}
                return section

            # Compare each reloadable section using JSON string comparison
            for key in reloadable_keys:
                if key in new_config:
                    old_val = json.dumps(_strip_runtime_keys(self.config.get(key, {})), sort_keys=True)
                    new_val = json.dumps(_strip_runtime_keys(new_config.get(key, {})), sort_keys=True)
                    if old_val != new_val:
                        changed_sections.append(key)

            # Check non-reloadable sections for changes (warn only)
            for key in non_reloadable_keys:
                if key in new_config:
                    old_val = json.dumps(_strip_runtime_keys(self.config.get(key, {})), sort_keys=True)
                    new_val = json.dumps(_strip_runtime_keys(new_config.get(key, {})), sort_keys=True)
                    if old_val != new_val:
                        non_reloadable_changed.append(key)

            if not changed_sections and not non_reloadable_changed:
                self.logger.info("Config reload — no changes detected")
                return

            # Precompile whitelisted networks and IP sets for the new config
            if "whitelisted" in changed_sections:
                wl = new_config["whitelisted"]
                if wl.get("enabled", True):
                    compiled_nets = []
                    for cidr in wl.get("networks", []):
                        compiled_nets.append(ipaddress.ip_network(cidr, strict=False))
                    wl["_compiled_networks"] = compiled_nets
                    wl["_ip_set"] = set(wl.get("ips", []))
                else:
                    wl["_compiled_networks"] = []
                    wl["_ip_set"] = set()

            # Precompile trainer_group networks, IPs, and ports
            if "trainer_group" in changed_sections:
                trainer = new_config.get("trainer_group", {})
                if trainer.get("enabled", False):
                    trainer["_ip_set"] = set(trainer.get("ips", []))
                    trainer_nets = []
                    for cidr in trainer.get("networks", []):
                        trainer_nets.append(ipaddress.ip_network(cidr, strict=False))
                    trainer["_compiled_networks"] = trainer_nets
                    trainer["_ports_set"] = set(trainer.get("ports", []))
                else:
                    trainer["_ip_set"] = set()
                    trainer["_compiled_networks"] = []
                    trainer["_ports_set"] = set()

            # Precompile SSH whitelist networks for nftables section
            if "nftables" in changed_sections:
                ssh_wl = new_config["nftables"].get("ssh_whitelist", {})
                if ssh_wl.get("enabled", False):
                    ssh_wl["_ip_set"] = set(ssh_wl.get("ips", []))
                    ssh_nets = []
                    for cidr in ssh_wl.get("networks", []):
                        ssh_nets.append(ipaddress.ip_network(cidr, strict=False))
                    ssh_wl["_compiled_networks"] = ssh_nets
                else:
                    ssh_wl["_ip_set"] = set()
                    ssh_wl["_compiled_networks"] = []
                new_config["nftables"]["ssh_whitelist"] = ssh_wl

            # Atomically swap changed attributes (GIL-safe for sniff callback reads)
            if "whitelisted" in changed_sections:
                self.config["whitelisted"] = new_config["whitelisted"]
                self.whitelisted = new_config["whitelisted"]

            if "trainer_group" in changed_sections:
                self.config["trainer_group"] = new_config["trainer_group"]
                self.trainer_config = new_config["trainer_group"]

            if "traffic_filter" in changed_sections:
                self.config["traffic_filter"] = new_config["traffic_filter"]
                self.traffic_filter = new_config["traffic_filter"]

            if "detection" in changed_sections:
                self.config["detection"] = new_config["detection"]

            if "nftables" in changed_sections:
                self.config["nftables"] = new_config["nftables"]
                if self.nft_manager:
                    self.nft_manager.update_config(new_config["nftables"])

            if "service_map" in changed_sections:
                self.config["service_map"] = new_config["service_map"]
                self.service_map = new_config["service_map"]

            if "tcp_flags_map" in changed_sections:
                self.config["tcp_flags_map"] = new_config["tcp_flags_map"]
                self.flags_map = new_config["tcp_flags_map"]

            # Log results
            self.stats["config_reloads"] += 1
            self.logger.info(
                "CONFIG RELOAD #%d — changed sections: %s",
                self.stats["config_reloads"], ", ".join(changed_sections)
            )
            self._lp(f"  {Colors.CYAN}{Colors.BOLD}[CONFIG-RELOAD]{Colors.RESET} "
                     f"Applied: {', '.join(changed_sections)} "
                     f"(reload #{self.stats['config_reloads']})")

            # Warn about non-reloadable changes that require restart
            if non_reloadable_changed:
                self.logger.warning(
                    "Config sections changed but require restart to apply: %s",
                    ", ".join(non_reloadable_changed)
                )
                self._lp(f"  {Colors.YELLOW}[CONFIG-RELOAD] Requires restart: "
                         f"{', '.join(non_reloadable_changed)}{Colors.RESET}", "warning")

    # 2026-02-20 - Background daemon thread that polls config.json file modification time.
    # When mtime changes, calls _reload_config() to apply reloadable sections without restart.
    # Catches all exceptions to prevent thread crash from killing the watcher.
    def _config_watch_loop(self):
        """Background daemon thread polling os.path.getmtime() on config.json.
        When file modification time changes, triggers _reload_config().
        Runs every poll_interval_seconds from config_reload section."""
        interval = self.config.get("config_reload", {}).get("poll_interval_seconds", 10)
        last_mtime = 0.0
        try:
            last_mtime = os.path.getmtime(self._config_path)
        except OSError:
            pass

        self.logger.info("Config watcher started (interval=%ds, path=%s)",
                         interval, self._config_path)

        while self.running:
            time.sleep(interval)
            if not self.running:
                break
            try:
                current_mtime = os.path.getmtime(self._config_path)
                if current_mtime != last_mtime:
                    last_mtime = current_mtime
                    self.logger.info("Config file changed (mtime=%.0f), reloading...",
                                     current_mtime)
                    self._reload_config()
            except Exception as e:
                self.logger.error("Config watcher error: %s", e)

    # 2026-02-19 - Display trainer group configuration during startup
    def _show_trainer_group_info(self):
        """Display trainer group configuration at startup for operator awareness."""
        trainer = self.trainer_config
        if not trainer.get("enabled", False):
            self._lp(f"  {Colors.YELLOW}Trainer group : DISABLED{Colors.RESET}")
            return

        ip_count = len(trainer.get("ips", []))
        net_count = len(trainer.get("networks", []))
        ports = sorted(trainer.get("_ports_set", set()))
        port_names = [self.service_map.get(str(p), str(p)) for p in ports]

        self._lp(f"  {Colors.CYAN}Trainer group : ENABLED{Colors.RESET}")
        self._lp(f"    IPs        : {ip_count} hosts, {net_count} networks")
        if trainer.get("ips"):
            for ip in trainer["ips"]:
                desc = trainer.get("description", {}).get(ip, "trainer host")
                self._lp(f"      {ip} — {desc}")
        if trainer.get("networks"):
            for net in trainer["networks"]:
                desc = trainer.get("description", {}).get(net, "trainer network")
                self._lp(f"      {net} — {desc}")
        self._lp(f"    Ports      : {ports} ({', '.join(port_names)})")
        self._lp(f"    Behavior   : Detect + Score, NEVER block")

    # 2026-02-20 - Override training phase to add transit packet filtering before feature extraction.
    # v1 training_phase has no transit check; v3 adds skip_transit to discard packets where
    # neither src nor dst matches host_ip, preventing transit noise from polluting the model.
    def training_phase(self):
        """Phase 1: Capture normal traffic and train the model.
        V3 override adds transit packet filtering before extract_features."""
        duration = self.config["training"]["duration_seconds"]
        min_samples = self.config["training"]["min_samples"]
        progress_interval = self.config["training"]["progress_interval"]
        interface = self.config["network"]["interface"]

        self._lp(f"\n{Colors.CYAN}{Colors.BOLD}{'='*60}")
        self._lp(f"  PHASE 1: TRAINING - Capturing Normal Traffic Baseline")
        self._lp(f"{'='*60}{Colors.RESET}")
        self._lp(f"  Interface  : {interface}")
        self._lp(f"  Duration   : {duration} seconds")
        self._lp(f"  Min samples: {min_samples}")
        if self.traffic_filter.get("skip_transit", False):
            self._lp(f"  Transit    : SKIP (only inbound/outbound to {self.host_ip})")
        self._lp(f"  Action     : Browse the web normally during this phase\n")

        start_time = time.time()
        last_progress = start_time
        samples_at_last_progress = 0
        # 2026-02-20 - Capture metadata alongside features for CSV export analysis
        training_meta = []

        def training_callback(packet):
            """Process each packet during training with transit filtering."""
            nonlocal last_progress, samples_at_last_progress

            if not self.running:
                return

            # 2026-02-20 - Skip transit packets (neither src nor dst is our host_ip)
            if self.traffic_filter.get("skip_transit", False) and packet.haslayer(IP):
                if packet[IP].src != self.host_ip and packet[IP].dst != self.host_ip:
                    self.stats["transit_skipped"] += 1
                    return

            features, src_ip, dst_ip = extract_features(
                packet, self.tracker, self.traffic_filter,
                self.host_ip, self.whitelisted
            )
            if features is None:
                return

            self.training_data.append(features)
            # 2026-02-20 - Capture timestamp, src_ip, dst_ip for CSV export
            training_meta.append((datetime.now().strftime("%Y-%m-%d %H:%M:%S"), src_ip, dst_ip))
            elapsed = time.time() - start_time

            # Progress update at configured intervals
            if time.time() - last_progress >= progress_interval:
                remaining = max(0, duration - elapsed)
                rate = len(self.training_data) / max(elapsed, 1)
                new_samples = len(self.training_data) - samples_at_last_progress
                self._lp(f"  {Colors.CYAN}[TRAINING]{Colors.RESET} "
                         f"Samples: {len(self.training_data):>6} | "
                         f"Rate: {rate:.1f}/sec | "
                         f"+{new_samples} new | "
                         f"Remaining: {remaining:.0f}s | "
                         f"Transit skipped: {self.stats['transit_skipped']}")
                last_progress = time.time()
                samples_at_last_progress = len(self.training_data)

            # Stop when duration is reached
            if elapsed >= duration:
                self.running = False

        # Capture packets for the training duration
        try:
            sniff(
                iface=interface,
                filter=self.config["network"]["bpf_filter"],
                prn=training_callback,
                stop_filter=lambda _: not self.running,
                store=False,
                timeout=duration + 5
            )
        except PermissionError:
            self._lp(f"\n{Colors.RED}[ERROR] Permission denied. Run with sudo:{Colors.RESET}", "error")
            self._lp(f"  sudo {sys.executable} {os.path.abspath(__file__)}", "error")
            sys.exit(1)
        except OSError as e:
            self._lp(f"\n{Colors.RED}[ERROR] Network error: {e}{Colors.RESET}", "error")
            self._lp(f"  Check interface name in config/config.json", "error")
            sys.exit(1)

        self.running = True  # Reset for detection phase

        # Check minimum samples
        if len(self.training_data) < min_samples:
            self._lp(f"\n{Colors.RED}[WARNING] Only {len(self.training_data)} samples collected "
                     f"(minimum: {min_samples}). Model may be inaccurate.{Colors.RESET}", "warning")
            if len(self.training_data) < 50:
                self._lp(f"{Colors.RED}[ERROR] Too few samples to train. "
                         f"Ensure network traffic is present.{Colors.RESET}", "error")
                sys.exit(1)

        # Train the model
        self.model, self.scaler = train_model(self.training_data, self.config)
        save_model(self.model, self.scaler, self.config)
        self.logger.info("Model trained with %d samples (transit_skipped=%d)",
                         len(self.training_data), self.stats["transit_skipped"])

        # 2026-02-20 - Export training samples with metadata to CSV for analysis
        csv_path = os.path.join(
            self.config["project_root"],
            self.config["paths"]["tmp_dir"],
            self.config["paths"].get("training_samples_csv", "training_samples.csv")
        )
        feature_names = self.config["features"]["names"]
        try:
            with open(csv_path, "w") as f:
                # Header: timestamp, src_ip, dst_ip, then 12 feature columns
                f.write("timestamp,src_ip,dst_ip," + ",".join(feature_names) + "\n")
                for i, features in enumerate(self.training_data):
                    ts, src, dst = training_meta[i]
                    f.write(f"{ts},{src},{dst}," + ",".join(f"{v:.4f}" for v in features) + "\n")
            self._lp(f"  {Colors.GREEN}[EXPORT] Training samples saved: {csv_path} "
                     f"({len(self.training_data)} rows){Colors.RESET}")
        except OSError as e:
            self._lp(f"  {Colors.RED}[EXPORT] Failed to write training CSV: {e}{Colors.RESET}", "error")

        self._lp(f"\n{Colors.GREEN}[COMPLETE] Training finished with "
                 f"{len(self.training_data)} samples "
                 f"(transit skipped: {self.stats['transit_skipped']}){Colors.RESET}\n")

    # 2026-02-19 - Override detection phase to add trainer group exemption on top of v2 blocking logic
    def detection_phase(self):
        """Phase 2: Real-time anomaly detection with active IP blocking
        and trainer group exemption. Trainer group hosts are detected and
        scored but never added to the nftables block list."""
        interface = self.config["network"]["interface"]
        protected_ports = set(self.config["nftables"]["protected_ports"])

        self._lp(f"{Colors.CYAN}{Colors.BOLD}{'='*60}")
        self._lp(f"  PHASE 2: DETECTION - Monitoring Live Traffic")
        if self.blocking_enabled:
            self._lp(f"  MODE: ACTIVE BLOCKING (nftables) + TRAINER EXEMPTION")
        else:
            self._lp(f"  MODE: DETECTION ONLY (--no-block)")
        self._lp(f"{'='*60}{Colors.RESET}")
        self._lp(f"  Interface      : {interface}")
        self._lp(f"  Thresholds     : NORMAL < {self.config['detection']['suspicious_threshold']} < "
                 f"SUSPICIOUS < {self.config['detection']['attack_threshold']} < ATTACK")
        if self.blocking_enabled:
            self._lp(f"  Protected ports: {sorted(protected_ports)}")
            self._lp(f"  Block duration : {self.config['nftables']['block_duration_minutes']} minutes")
        if self.traffic_filter.get("skip_transit", False):
            self._lp(f"  Transit filter : SKIP (only process traffic to/from {self.host_ip})")
        self._show_trainer_group_info()
        # 2026-02-20 - Show service-aware stop/reload hint
        if sys.stdin.isatty():
            self._lp(f"  Press Ctrl+C to stop\n")
        else:
            self._lp(f"  Running as service. Reload: systemctl reload threat-detector-v3\n")

        self.logger.info("Detection phase started on interface %s (blocking=%s, trainer_group=%s)",
                         interface, self.blocking_enabled, self.trainer_config.get("enabled", False))
        self.stats["start_time"] = time.time()

        def detection_callback(packet):
            """Process each packet during detection with blocking and trainer exemption."""
            if not self.running:
                return

            # 2026-02-20 - Skip transit packets (neither src nor dst is our host_ip)
            if self.traffic_filter.get("skip_transit", False) and packet.haslayer(IP):
                if packet[IP].src != self.host_ip and packet[IP].dst != self.host_ip:
                    self.stats["transit_skipped"] += 1
                    return

            # Pre-resolve source IP into dns_cache so domain filter can match
            if self.resolve_enabled and packet.haslayer(IP):
                self._resolve_hostname(packet[IP].src)

            # Pass dns_cache for domain-based whitelist matching (active with --resolve)
            cache = self.dns_cache if self.resolve_enabled else None
            features, src_ip, dst_ip = extract_features(
                packet, self.tracker, self.traffic_filter,
                self.host_ip, self.whitelisted, cache
            )
            if features is None:
                return

            self.stats["total_packets"] += 1

            # Calculate anomaly score
            score = calculate_anomaly_score(self.model, self.scaler, features)
            level, color = classify_threat(score, self.config)

            # Update statistics
            if level == "NORMAL":
                self.stats["normal"] += 1
            elif level == "SUSPICIOUS":
                self.stats["suspicious"] += 1
            else:
                self.stats["attack"] += 1

            # Display alert for non-normal traffic, show normal periodically
            timestamp = datetime.now().strftime("%H:%M:%S")

            # Resolve readable names for display
            proto = {1: "TCP", 2: "UDP", 3: "ICMP"}.get(int(features[3]), "OTHER")
            src_port = int(features[1])
            dst_port = int(features[2])
            src_service = self._resolve_service(src_port)
            dst_service = self._resolve_service(dst_port)
            flags_name = self._resolve_flags(features[5]) if proto == "TCP" else "-"
            direction = self._resolve_direction(src_ip, dst_ip)
            arrow = "->" if direction == "INBOUND" else "<-"

            # Resolve hostnames if --resolve flag is active
            src_display = self._resolve_hostname(src_ip) if self.resolve_enabled else src_ip
            dst_display = self._resolve_hostname(dst_ip) if self.resolve_enabled else dst_ip

            # Build source and destination labels
            src_label = f"{src_display}:{src_service}"
            dst_label = f"{dst_display}:{dst_service}"

            # 2026-02-19 - Check if source is a trainer group host on a trainer port
            trainer_exempt = is_trainer_group(src_ip, dst_port, self.trainer_config)

            # Active blocking: block ATTACK-level traffic targeting protected ports
            # EXCEPT trainer group hosts which are never blocked
            blocked_this_packet = False
            if (self.blocking_enabled and level == "ATTACK"
                    and dst_port in protected_ports
                    and not self.nft_manager.is_blocked(src_ip)):
                if trainer_exempt:
                    # 2026-02-19 - Trainer group host: detect and score but skip blocking
                    self.stats["trainer_exempt"] += 1
                    self.logger.info(
                        "TRAINER-EXEMPT | %s | Score: %.3f | %s:%s -> port %d | "
                        "Trainer host detected as ATTACK but NOT blocked",
                        src_ip, score, src_display, src_service, dst_port
                    )
                else:
                    success = self.nft_manager.block_ip(src_ip)
                    if success:
                        blocked_this_packet = True
                        self.stats["blocked"] += 1

            # 2026-03-27 - Log all traffic levels to file. SUSPICIOUS/ATTACK at WARNING,
            # NORMAL at INFO. Console: non-normal always printed, normal every 100 as heartbeat.
            log_msg = (
                "%s | Score: %.3f | %s | %s(%s):%s %s %s(%s):%s | %s/%s | Size: %d | Rate: %.1f/s%s%s"
            )
            log_args = (
                level, score, direction, src_display, src_ip, src_service,
                arrow, dst_display, dst_ip, dst_service, proto, flags_name,
                int(features[0]), features[6],
                " | BLOCKED" if blocked_this_packet else "",
                " | TRAINER-EXEMPT" if trainer_exempt else ""
            )

            if level != "NORMAL":
                # Build trainer tag for display when applicable
                trainer_tag = ""
                if trainer_exempt and level == "ATTACK":
                    trainer_tag = f" {Colors.CYAN}[TRAINER-EXEMPT]{Colors.RESET}"

                # Print detection line
                print(f"  {color}{Colors.BOLD}[{level:10s}]{Colors.RESET} "
                      f"{timestamp} | Score: {score:.3f} | {direction:<8s} | "
                      f"{src_label} {arrow} {dst_label} | "
                      f"{proto}/{flags_name} | "
                      f"{int(features[0])}B | "
                      f"{features[6]:.1f}pkt/s{trainer_tag}")

                # Print block notification if IP was blocked this packet
                if blocked_this_packet:
                    self._lp(f"  {Colors.RED}{Colors.BOLD}[BLOCKED   ]{Colors.RESET} "
                             f"{timestamp} | {src_ip} blocked for "
                             f"{self.config['nftables']['block_duration_minutes']}m | "
                             f"Target: port {dst_port} | "
                             f"Total blocked: {self.stats['blocked']}")

                self.logger.warning(log_msg, *log_args)
            else:
                # Log every NORMAL packet to file at INFO level
                self.logger.info(log_msg, *log_args)
                # Console heartbeat every 100 packets to avoid flooding terminal
                if self.stats["total_packets"] % 100 == 0:
                    blocked_count = self.nft_manager.get_blocked_count() if self.blocking_enabled else 0
                    self._lp(f"  {Colors.GREEN}[NORMAL    ]{Colors.RESET} "
                             f"{timestamp} | Score: {score:.3f} | {direction:<8s} | "
                             f"{src_label} {arrow} {dst_label} | "
                             f"{proto} | Packets: {self.stats['total_packets']} | "
                             f"Blocked: {blocked_count}")

        # Start live capture
        try:
            sniff(
                iface=interface,
                filter=self.config["network"]["bpf_filter"],
                prn=detection_callback,
                stop_filter=lambda _: not self.running,
                store=False
            )
        except PermissionError:
            self._lp(f"\n{Colors.RED}[ERROR] Permission denied. Run with sudo.{Colors.RESET}", "error")
            sys.exit(1)

    # 2026-02-19 - Display detection summary with blocked IPs and trainer exemption count
    def print_summary(self):
        """Display detection statistics including blocked IPs and trainer exemptions."""
        if self.stats["start_time"] is None:
            return

        elapsed = time.time() - self.stats["start_time"]
        total = self.stats["total_packets"]

        self._lp(f"\n{Colors.CYAN}{Colors.BOLD}{'='*60}")
        self._lp(f"  DETECTION SUMMARY (V3 - Trainer Group Exemption)")
        self._lp(f"{'='*60}{Colors.RESET}")
        self._lp(f"  Duration       : {elapsed:.1f} seconds")
        self._lp(f"  Total packets  : {total}")
        self._lp(f"  {Colors.GREEN}Normal       : {self.stats['normal']}"
                 f" ({(self.stats['normal']/max(total,1)*100):.1f}%){Colors.RESET}")
        self._lp(f"  {Colors.YELLOW}Suspicious   : {self.stats['suspicious']}"
                 f" ({(self.stats['suspicious']/max(total,1)*100):.1f}%){Colors.RESET}")
        self._lp(f"  {Colors.RED}Attack       : {self.stats['attack']}"
                 f" ({(self.stats['attack']/max(total,1)*100):.1f}%){Colors.RESET}")

        if self.stats["transit_skipped"] > 0:
            self._lp(f"  Transit skip   : {self.stats['transit_skipped']}")
        if self.blocking_enabled:
            self._lp(f"  {Colors.RED}{Colors.BOLD}IPs blocked  : {self.stats['blocked']}{Colors.RESET}")
            self._lp(f"  {Colors.CYAN}Trainer exempt: {self.stats['trainer_exempt']}{Colors.RESET}")
            # List currently blocked IPs
            blocked_list = self.nft_manager.list_blocked()
            if blocked_list:
                self._lp(f"\n  Currently blocked IPs:")
                for ip, remaining in blocked_list:
                    mins = int(remaining // 60)
                    secs = int(remaining % 60)
                    self._lp(f"    {Colors.RED}{ip}{Colors.RESET} — {mins}m {secs}s remaining")

        # 2026-02-20 - Display config reload count if any reloads occurred during session
        if self.stats["config_reloads"] > 0:
            self._lp(f"  {Colors.CYAN}Config reloads: {self.stats['config_reloads']}{Colors.RESET}")

        if elapsed > 0:
            self._lp(f"  Throughput     : {total/elapsed:.1f} packets/sec")
        self._lp(f"{'='*60}\n")

        self.logger.info(
            "Session summary - Duration: %.1fs, Total: %d, Normal: %d, "
            "Suspicious: %d, Attack: %d, Blocked: %d, Trainer-Exempt: %d, "
            "Transit-Skipped: %d, Config-Reloads: %d",
            elapsed, total, self.stats["normal"],
            self.stats["suspicious"], self.stats["attack"],
            self.stats["blocked"], self.stats["trainer_exempt"],
            self.stats["transit_skipped"], self.stats["config_reloads"]
        )

    # 2026-02-19 - Main entry point: verify nftables, show trainer group info, run training/detection
    def run(self):
        """Main entry point - orchestrate training and detection.
        Base nftables rules are persistent via nftables.service.
        Trainer group hosts are detected but exempt from blocking.
        Blocked IPs persist after v3 exits — no teardown."""
        print_banner()
        self._lp(f"{Colors.MAGENTA}{Colors.BOLD}  >>> V3: Trainer Group Exemption Mode <<<{Colors.RESET}\n")

        # Show active runtime flags
        if self.resolve_enabled:
            self._lp(f"{Colors.CYAN}[FLAG] --resolve  : DNS hostname resolution enabled{Colors.RESET}")
        if self.retrain:
            self._lp(f"{Colors.CYAN}[FLAG] --retrain  : Forcing model retraining{Colors.RESET}")
        if not self.blocking_enabled:
            self._lp(f"{Colors.YELLOW}[FLAG] --no-block : Blocking disabled (detection only){Colors.RESET}")

        # Verify persistent nftables rules are loaded (managed by nftables.service)
        if self.blocking_enabled:
            self.nft_manager = NFTablesManager(self.config, self.logger)
            ready = self.nft_manager.verify_nftables_ready()
            if not ready:
                self._lp(f"\n{Colors.RED}[ERROR] Persistent nftables rules not found. "
                         f"Ensure nftables.service is running:{Colors.RESET}", "error")
                self._lp(f"  sudo systemctl start nftables.service", "error")
                sys.exit(1)

            # Start cleanup thread for internal tracking dict
            self.cleanup_thread = threading.Thread(
                target=self._cleanup_loop, daemon=True, name="nft-cleanup"
            )
            self.cleanup_thread.start()
            self._lp(f"{Colors.CYAN}[NFT] Cleanup thread started (interval="
                     f"{self.config['nftables']['cleanup_interval_seconds']}s){Colors.RESET}")

        # 2026-03-27 - Start auth log watcher thread to auto-whitelist authenticated SSH sessions
        if self.config.get("auth_log", {}).get("enabled", True):
            self._auth_watcher_thread = threading.Thread(
                target=self._auth_log_watcher, daemon=True, name="auth-watcher"
            )
            self._auth_watcher_thread.start()

        # 2026-02-20 - Start config watcher thread for hot-reload if enabled in config_reload section
        if self.config.get("config_reload", {}).get("enabled", True):
            self._config_watcher_thread = threading.Thread(
                target=self._config_watch_loop, daemon=True, name="config-watcher"
            )
            self._config_watcher_thread.start()
            poll_sec = self.config.get("config_reload", {}).get("poll_interval_seconds", 10)
            self._lp(f"{Colors.CYAN}[CONFIG] Hot-reload enabled (poll every {poll_sec}s){Colors.RESET}")
            self._lp(f"{Colors.CYAN}[CONFIG] Reload via: systemctl reload threat-detector-v3{Colors.RESET}")

        try:
            # Try loading existing model (skip if --retrain)
            if not self.retrain:
                self.model, self.scaler = load_model(self.config)

            if self.model is not None:
                self._lp(f"\n{Colors.GREEN}[INFO] Existing model found. "
                         f"Skipping training, going to detection.{Colors.RESET}")
            else:
                self._lp(f"\n{Colors.YELLOW}[INFO] No existing model found. "
                         f"Starting training phase...{Colors.RESET}")
                self.training_phase()

            if not self.running:
                self._lp(f"{Colors.YELLOW}[INFO] Interrupted during training.{Colors.RESET}")
                return

            # Start detection
            self.detection_phase()

        finally:
            # Show summary on exit
            self.print_summary()

            # Blocked IPs persist — no teardown, no flush
            if self.blocking_enabled and self.nft_manager:
                blocked = self.nft_manager.get_nft_blocked_count()
                self._lp(f"\n  {Colors.CYAN}[SHUTDOWN] V3 stopped. "
                         f"Firewall rules remain active. "
                         f"{blocked} IPs still blocked.{Colors.RESET}")
                self._lp(f"  {Colors.CYAN}  Rules managed by: nftables.service{Colors.RESET}")
                self._lp(f"  {Colors.CYAN}  View blocked: sudo nft list set inet {self.nft_manager.table_name} {self.nft_manager.set_name}{Colors.RESET}\n")


# ============================================================
# Entry Point
# ============================================================

# 2026-02-19 - Parse command line arguments for v3 runtime options including --no-block
def parse_args_v3():
    """Parse command line arguments for v3 runtime flags."""
    parser = argparse.ArgumentParser(
        description="Isolation Forest Network Threat Detection - V3 (Trainer Group Exemption)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
V3 adds trainer group awareness: hosts in trainer_group config are detected
and scored but NEVER added to the nftables block list. These hosts run the
traffic_generator script that produces genuine HTTP/HTTPS training traffic.

Examples:
  sudo venv/bin/python core/threat_detector_v3.py                     # Active blocking + trainer exempt
  sudo venv/bin/python core/threat_detector_v3.py --resolve           # With DNS resolution
  sudo venv/bin/python core/threat_detector_v3.py --retrain           # Force model retrain
  sudo venv/bin/python core/threat_detector_v3.py --no-block          # Detection only (no blocking)
  sudo venv/bin/python core/threat_detector_v3.py --resolve --retrain
        """
    )
    parser.add_argument(
        "--resolve",
        action="store_true",
        help="Resolve IP addresses to hostnames (FQDN) via reverse DNS"
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force model retraining by ignoring saved model"
    )
    parser.add_argument(
        "--no-block",
        action="store_true",
        help="Disable nftables blocking (detection only mode, same behavior as v1)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    # Parse args first so --help works without sudo
    args = parse_args_v3()

    # Check for root privileges (required for packet capture and nftables)
    if os.geteuid() != 0:
        print(f"{Colors.RED}[ERROR] Root privileges required for packet capture and nftables.{Colors.RESET}")
        print(f"  Usage: sudo {sys.executable} {os.path.abspath(__file__)}")
        sys.exit(1)

    detector = ThreatDetectorV3()
    detector.resolve_enabled = args.resolve
    detector.retrain = args.retrain
    detector.blocking_enabled = not args.no_block
    detector.run()
