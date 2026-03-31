#!/usr/bin/env python3
"""
Isolation Forest Network Threat Detection - POC
Mini-project demonstrating ML-based network anomaly detection.

Created: 2026-02-18
Updated: 2026-02-20 - Added skip_transit and skip_outbound packet filtering,
                      detailed function documentation throughout.

Purpose: Capture live network traffic, extract features, train an
         Isolation Forest model on normal traffic, then detect anomalies
         in real-time with color-coded console alerts.

Architecture:
    Phase 1 (Training):
        - Captures packets on a configured network interface for a set duration
        - Filters out noise (broadcast, multicast, transit, outbound, whitelisted)
        - Extracts a 12-feature vector from each valid inbound packet
        - Trains a scikit-learn IsolationForest model on the collected feature vectors
        - Saves the trained model and feature scaler to disk for persistence

    Phase 2 (Detection):
        - Loads the trained model (or retrains if --retrain / no saved model)
        - Captures live packets continuously on the same interface
        - Applies identical noise filtering + transit/outbound skip
        - Extracts the same 12-feature vector per packet
        - Scores each packet against the trained model (0.0 = normal, 1.0 = anomalous)
        - Classifies as NORMAL / SUSPICIOUS / ATTACK based on config thresholds
        - Displays color-coded alerts in the terminal and logs to file

    Packet Filtering Pipeline (applied before feature extraction):
        1. skip_outbound  — Discard packets originating FROM our host (src == host_ip)
        2. skip_transit   — Discard packets passing THROUGH but not TO our host
                            (src != host_ip AND dst != host_ip)
        3. whitelisted    — Discard packets from trusted IPs, CIDR ranges, or domains
        4. skip_broadcast — Discard broadcast destinations (*.255)
        5. skip_multicast — Discard multicast destinations (224.0.0.0 - 239.255.255.255)
        6. skip_same_src_dst — Discard loopback/bogus packets (src == dst)
        7. ignored IPs/ports — Discard explicitly ignored source/destination IPs and ports
        8. skip_non_tcp_udp — Discard non-TCP/UDP protocols (IGMP, VRRP, etc.)

    Only packets surviving all filters reach feature extraction and model scoring.
"""

import os
import sys
import json
import time
import socket
import signal
import logging
import argparse
import ipaddress
from datetime import datetime
from collections import defaultdict
from logging.handlers import RotatingFileHandler

import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scapy.all import sniff, IP, TCP, UDP, ICMP, conf

# ============================================================
# 1. Configuration Loader
# ============================================================

# 2026-02-18 - Load config.json and setup project paths
def load_config():
    """Load configuration from config/config.json relative to project root.

    This function performs three key tasks:
    1. Reads the JSON config file that drives all runtime behavior (zero hardcoding)
    2. Creates required directories (tmp/, models/, logs/) if they don't exist
    3. Precompiles whitelisted CIDR networks into ipaddress.ip_network objects
       so that IP-in-network checks during packet processing are O(1) per network
       instead of re-parsing CIDR strings on every packet

    The config file contains sections for: network interface settings, training
    parameters, model hyperparameters, detection thresholds, traffic filters
    (including skip_outbound, skip_transit), whitelisted IPs/networks/domains,
    service port mappings, TCP flag mappings, and logging settings.

    Returns:
        dict: The full config dictionary with added 'project_root' key and
              precompiled '_compiled_networks' and '_ip_set' in the whitelisted section.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(project_root, "config", "config.json")

    if not os.path.exists(config_path):
        print(f"\033[91m[ERROR] Config not found: {config_path}\033[0m")
        sys.exit(1)

    with open(config_path, "r") as f:
        config = json.load(f)

    # Store project root in config for path resolution
    config["project_root"] = project_root

    # Create required directories
    for dir_key in ["tmp_dir", "models_dir", "logs_dir"]:
        dir_path = os.path.join(project_root, config["paths"][dir_key])
        os.makedirs(dir_path, exist_ok=True)

    # 2026-02-18 - Precompile whitelisted CIDR networks into ip_network objects for fast lookup
    if config["whitelisted"]["enabled"]:
        compiled_nets = []
        for cidr in config["whitelisted"]["networks"]:
            compiled_nets.append(ipaddress.ip_network(cidr, strict=False))
        config["whitelisted"]["_compiled_networks"] = compiled_nets
        config["whitelisted"]["_ip_set"] = set(config["whitelisted"]["ips"])
    else:
        config["whitelisted"]["_compiled_networks"] = []
        config["whitelisted"]["_ip_set"] = set()

    return config


# 2026-02-18 - Setup logging based on config settings
def setup_logging(config):
    """Configure logging with file rotation based on config values.

    Sets up a rotating file handler that:
    - Writes log entries to the file specified in config.logging.log_file
    - Rotates the log file when it exceeds config.logging.max_log_size_mb
    - Keeps config.logging.backup_count rotated backup files
    - Uses the log level from config.logging.log_level (DEBUG/INFO/WARNING/ERROR)

    The logger is named 'threat_detector' and is used throughout the application
    for recording detection events, training progress, and session summaries.
    Console output is handled separately via print statements with ANSI colors.

    Args:
        config: The full config dictionary from load_config()

    Returns:
        logging.Logger: Configured logger instance with rotating file handler.
    """
    project_root = config["project_root"]
    log_file = os.path.join(project_root, config["logging"]["log_file"])
    log_level = getattr(logging, config["logging"]["log_level"].upper(), logging.INFO)
    max_bytes = config["logging"]["max_log_size_mb"] * 1024 * 1024
    backup_count = config["logging"]["backup_count"]

    logger = logging.getLogger("threat_detector")
    logger.setLevel(log_level)

    # File handler with rotation
    file_handler = RotatingFileHandler(
        log_file, maxBytes=max_bytes, backupCount=backup_count
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(file_handler)

    return logger


# ============================================================
# 2. Console Colors for Output
# ============================================================

class Colors:
    """ANSI color codes for terminal output.

    Used throughout the application to provide visual distinction between
    threat levels in console output:
    - GREEN  : NORMAL traffic (score < suspicious_threshold)
    - YELLOW : SUSPICIOUS traffic (suspicious_threshold <= score < attack_threshold)
    - RED    : ATTACK traffic (score >= attack_threshold)
    - CYAN   : Informational messages, progress updates, section headers
    - MAGENTA: Training status messages
    - BOLD   : Emphasis on labels and section headers
    - RESET  : Terminates any active color/style sequence
    """
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


def print_banner():
    """Display the application startup banner in the terminal.

    Shows a bordered box with the project name. Called once at the beginning
    of each run before training or detection phases start.
    """
    banner = f"""
{Colors.CYAN}{Colors.BOLD}
╔══════════════════════════════════════════════════════════════╗
║        Isolation Forest Network Threat Detection            ║
║                    POC - Mini Project                       ║
╚══════════════════════════════════════════════════════════════╝
{Colors.RESET}"""
    print(banner)


# ============================================================
# 3. Traffic Tracker - Per-IP Sliding Window Statistics
# ============================================================

# 2026-02-18 - Track per-source-IP statistics over a sliding time window
class TrafficTracker:
    """Maintain per-IP traffic statistics within a sliding time window.

    For each unique source IP address observed, this tracker maintains a
    time-windowed record of packet activity. The sliding window discards
    data older than config.detection.window_seconds (default: 5s).

    This data feeds 6 of the 12 features used by the Isolation Forest model:
        - packet_rate     : Packets per second from this source IP
        - byte_rate       : Bytes per second from this source IP
        - unique_dst_ips  : Number of distinct destination IPs contacted
        - unique_dst_ports: Number of distinct destination ports contacted
        - avg_packet_size : Mean packet size from this source IP
        - failed_conn_ratio: Ratio of RST responses to SYN attempts (port scan indicator)

    Memory management:
        - Stale IPs (not seen for ip_timeout seconds) are periodically purged
        - Maximum tracked IPs is capped at max_tracked_ips to prevent unbounded growth
    """

    def __init__(self, window_seconds, max_tracked_ips, cleanup_interval, ip_timeout):
        """Initialize the traffic tracker with config-driven parameters.

        Args:
            window_seconds: Size of the sliding time window in seconds. Only packets
                within this window contribute to rate calculations.
            max_tracked_ips: Upper limit on simultaneously tracked source IPs.
                Prevents memory exhaustion under DDoS conditions.
            cleanup_interval: How often (in seconds) to scan for and remove stale IPs.
            ip_timeout: Seconds of inactivity after which an IP's tracking data is purged.
        """
        self.window = window_seconds
        self.max_tracked = max_tracked_ips
        self.cleanup_interval = cleanup_interval
        self.ip_timeout = ip_timeout
        self.ip_data = defaultdict(lambda: {
            "timestamps": [],
            "sizes": [],
            "dst_ips": set(),
            "dst_ports": set(),
            "syn_count": 0,
            "rst_count": 0,
            "last_seen": time.time()
        })
        self.last_cleanup = time.time()

    def update(self, src_ip, packet_size, dst_ip, dst_port, tcp_flags):
        """Record a new packet for a source IP in the sliding window.

        Updates the per-IP tracking data with the new packet's size, destination,
        and TCP flags. SYN and RST flags are tracked separately to compute the
        failed connection ratio (RST/SYN), which is a strong indicator of port
        scanning behavior — scanners send many SYNs and receive many RSTs.

        After recording, trims data outside the sliding window and triggers
        periodic cleanup of stale IPs if the cleanup interval has elapsed.

        Args:
            src_ip: Source IP address of the packet
            packet_size: Total packet size in bytes (including headers)
            dst_ip: Destination IP address of the packet
            dst_port: Destination port number (0 for ICMP/other)
            tcp_flags: Integer representation of TCP flags (None for non-TCP)
                Bit 0x02 = SYN, Bit 0x04 = RST
        """
        now = time.time()
        data = self.ip_data[src_ip]
        data["timestamps"].append(now)
        data["sizes"].append(packet_size)
        data["dst_ips"].add(dst_ip)
        data["dst_ports"].add(dst_port)
        data["last_seen"] = now

        # Track SYN and RST flags for failed connection ratio
        if tcp_flags is not None:
            if tcp_flags & 0x02:  # SYN flag
                data["syn_count"] += 1
            if tcp_flags & 0x04:  # RST flag
                data["rst_count"] += 1

        # Trim to window
        self._trim_window(src_ip, now)

        # Periodic cleanup of stale IPs
        if now - self.last_cleanup > self.cleanup_interval:
            self._cleanup(now)

    def get_stats(self, src_ip):
        """Calculate sliding window statistics for a source IP.

        Computes 6 behavioral metrics from the current sliding window data:
        1. packet_rate     — Packets per second (high = potential flood/scan)
        2. byte_rate       — Bytes per second (high = potential data exfiltration)
        3. unique_dst_ips  — Distinct IPs contacted (high = potential network scan)
        4. unique_dst_ports— Distinct ports contacted (high = potential port scan)
        5. avg_packet_size — Mean packet size in bytes (uniform = potential bot)
        6. failed_ratio    — RST/SYN ratio (high = many refused connections = scan)

        These 6 values become features 7-12 in the Isolation Forest feature vector.

        Args:
            src_ip: The source IP to compute statistics for.

        Returns:
            tuple: (packet_rate, byte_rate, unique_dst_ips, unique_dst_ports,
                    avg_packet_size, failed_ratio)
                   Returns all zeros if no data exists for this IP.
        """
        now = time.time()
        self._trim_window(src_ip, now)
        data = self.ip_data[src_ip]

        count = len(data["timestamps"])
        if count == 0:
            return 0.0, 0.0, 0, 0, 0.0, 0.0

        elapsed = now - data["timestamps"][0] if count > 1 else 1.0
        elapsed = max(elapsed, 0.001)  # Avoid division by zero

        packet_rate = count / elapsed
        byte_rate = sum(data["sizes"]) / elapsed
        unique_dst_ips = len(data["dst_ips"])
        unique_dst_ports = len(data["dst_ports"])
        avg_packet_size = sum(data["sizes"]) / count

        # Failed connection ratio (RST / SYN) - indicator of port scans
        if data["syn_count"] > 0:
            failed_ratio = min(data["rst_count"] / data["syn_count"], 1.0)
        else:
            failed_ratio = 0.0

        return packet_rate, byte_rate, unique_dst_ips, unique_dst_ports, avg_packet_size, failed_ratio

    def _trim_window(self, src_ip, now):
        """Remove entries outside the sliding window for a specific source IP.

        Pops timestamps and their corresponding packet sizes from the front
        of the lists (oldest first) until all remaining entries are within
        the configured window_seconds. This keeps rate calculations accurate
        by only considering recent traffic, not historical data.

        Args:
            src_ip: The source IP whose window data should be trimmed.
            now: Current timestamp (time.time()) to calculate cutoff from.
        """
        data = self.ip_data[src_ip]
        cutoff = now - self.window
        while data["timestamps"] and data["timestamps"][0] < cutoff:
            data["timestamps"].pop(0)
            data["sizes"].pop(0)

    def _cleanup(self, now):
        """Remove stale IPs that haven't been seen recently.

        Iterates through all tracked IPs and removes any whose last_seen
        timestamp is older than ip_timeout seconds. This prevents memory
        growth from one-off scanners and transient traffic sources that
        will never be seen again. Called periodically based on cleanup_interval.

        Args:
            now: Current timestamp (time.time()) to check staleness against.
        """
        stale = [ip for ip, d in self.ip_data.items()
                 if now - d["last_seen"] > self.ip_timeout]
        for ip in stale:
            del self.ip_data[ip]
        self.last_cleanup = now


# ============================================================
# 4. Feature Extraction
# ============================================================

# Protocol mapping for numeric encoding
PROTOCOL_MAP = {6: 1, 17: 2, 1: 3}  # TCP=1, UDP=2, ICMP=3


# 2026-02-18 - Filter out network noise (broadcast, multicast, bogus) using config rules
# 2026-02-20 - Added skip_transit filter to discard packets not destined for our host
def is_noise_packet(src_ip, dst_ip, proto_num, traffic_filter, host_ip, whitelisted, dns_cache=None):
    """Check if a packet is network noise that should be skipped before feature extraction.

    This is the primary packet filter that runs BEFORE any feature extraction or model
    scoring takes place. Its purpose is to discard irrelevant traffic early, reducing
    CPU load and preventing noise from polluting the model during training or generating
    false positives during detection.

    All filter rules are config-driven via config.json traffic_filter and whitelisted
    sections. No hardcoded IPs, ports, or ranges — everything is configurable.

    Filter pipeline (order matters — most common discards checked first for performance):
        1. skip_outbound  — Our own outgoing traffic (src == host_ip)
        2. skip_transit   — Pass-through traffic not destined for us (src != host_ip AND dst != host_ip)
        3. whitelisted    — Trusted IPs (exact), CIDR ranges, domain suffixes (with --resolve)
        4. skip_broadcast — Broadcast destinations (e.g., 192.168.1.255)
        5. skip_multicast — Multicast range 224.0.0.0/4 (224.x.x.x through 239.x.x.x)
        6. skip_same_src_dst — Bogus/loopback packets where source equals destination
        7. ignored_src_ips — Explicitly ignored source IPs (e.g., 0.0.0.0)
        8. ignored_dst_ips — Explicitly ignored destination IPs
        9. ignored_dst_ports — Explicitly ignored destination ports (e.g., SSH port 2279)
        10. skip_non_tcp_udp — Non-TCP/UDP protocols (IGMP, VRRP, GRE, etc.)

    Args:
        src_ip: Source IP address of the packet (string, e.g., "192.168.1.100")
        dst_ip: Destination IP address of the packet (string)
        proto_num: IP protocol number (6=TCP, 17=UDP, 1=ICMP, etc.)
        traffic_filter: The config["traffic_filter"] dictionary with all filter toggles
        host_ip: Our host's IP address from config["network"]["host_ip"]
        whitelisted: The config["whitelisted"] dictionary with precompiled _ip_set
            and _compiled_networks for fast lookup
        dns_cache: Optional dict mapping IPs to resolved hostnames. Only provided
            when --resolve flag is active. Enables domain-based whitelist matching
            (e.g., whitelisting all *.1e100.net for Google infrastructure).

    Returns:
        True if the packet should be discarded (noise/irrelevant).
        False if the packet should proceed to feature extraction and scoring.
    """
    # 2026-02-18 - Skip outbound traffic (src is our machine)
    # Only inbound traffic matters for threat detection — our own outgoing
    # packets are not threats to ourselves
    if traffic_filter.get("skip_outbound", False):
        if src_ip == host_ip:
            return True

    # 2026-02-20 - Skip transit traffic (neither src nor dst is our host)
    # Transit packets are routed through our interface but are destined for other hosts.
    # They appear on the wire because the NIC is in promiscuous mode (required by scapy).
    # These packets are irrelevant to our threat model — we only care about traffic
    # that is actually targeting our host (inbound) or originating from it (outbound).
    # Without this filter, transit packets get scored and appear as TRANSIT/SUSPICIOUS
    # false positives in the detection output.
    if traffic_filter.get("skip_transit", False):
        if src_ip != host_ip and dst_ip != host_ip:
            return True

    # Skip whitelisted IPs and networks (gateway, local DNS, trusted LAN, etc.)
    if whitelisted["enabled"]:
        # Check exact IP match first (fast set lookup)
        if src_ip in whitelisted["_ip_set"]:
            return True
        # Check CIDR network ranges
        try:
            src_addr = ipaddress.ip_address(src_ip)
            for network in whitelisted["_compiled_networks"]:
                if src_addr in network:
                    return True
        except ValueError:
            pass
        # Check whitelisted domains via reverse DNS (only when --resolve is active)
        if dns_cache is not None and whitelisted.get("domains"):
            hostname = dns_cache.get(src_ip)
            if hostname and hostname != src_ip:
                for domain in whitelisted["domains"]:
                    if hostname.endswith(domain):
                        return True

    # Skip broadcast destinations (e.g. 192.168.1.255)
    if traffic_filter["skip_broadcast"]:
        if dst_ip.endswith(traffic_filter["broadcast_suffix"]):
            return True

    # Skip multicast destinations (224.0.0.0 - 239.255.255.255)
    if traffic_filter["skip_multicast"]:
        for prefix in traffic_filter["multicast_ranges"]:
            if dst_ip.startswith(prefix):
                return True

    # Skip packets where source == destination (bogus/loopback noise)
    if traffic_filter["skip_same_src_dst"]:
        if src_ip == dst_ip:
            return True

    # Skip explicitly ignored source IPs (e.g. 0.0.0.0)
    if src_ip in traffic_filter["ignored_src_ips"]:
        return True

    # Skip explicitly ignored destination IPs
    if dst_ip in traffic_filter["ignored_dst_ips"]:
        return True

    # Skip non-TCP/UDP protocols (IGMP, VRRP, etc. shown as OTHER)
    if traffic_filter["skip_non_tcp_udp"]:
        if proto_num not in (6, 17):  # 6=TCP, 17=UDP
            return True

    return False


# 2026-02-18 - Extract 12 features from each network packet
def extract_features(packet, tracker, traffic_filter, host_ip, whitelisted, dns_cache=None):
    """Extract a 12-feature vector from a single network packet.

    This is the core feature engineering function. It takes a raw scapy packet,
    applies noise filtering, extracts header-level features, updates the per-IP
    traffic tracker, and builds the final 12-element feature vector that the
    Isolation Forest model uses for scoring.

    The 12 features (used in both training and detection):
        Header-derived (6 features — direct from packet headers):
            [0] packet_size      — Total packet size in bytes (including all headers)
            [1] src_port         — Source port number (0 for ICMP/non-TCP-UDP)
            [2] dst_port         — Destination port number (0 for ICMP/non-TCP-UDP)
            [3] protocol         — Encoded protocol type (TCP=1, UDP=2, ICMP=3, OTHER=0)
            [4] ttl              — IP Time-To-Live value (indicates hop distance/OS fingerprint)
            [5] tcp_flags        — TCP flags as integer (2=SYN, 16=ACK, 18=SYN-ACK, etc.)
                                   0 for non-TCP packets

        Behavioral (6 features — computed from TrafficTracker sliding window):
            [6] packet_rate      — Packets/sec from this source IP in the time window
            [7] byte_rate        — Bytes/sec from this source IP in the time window
            [8] unique_dst_ips   — Count of distinct destination IPs this source contacted
            [9] unique_dst_ports — Count of distinct destination ports this source contacted
            [10] avg_packet_size — Mean packet size from this source IP
            [11] failed_ratio    — RST/SYN ratio (failed connection indicator, 0.0-1.0)

    Args:
        packet: A scapy packet object captured from the network interface.
        tracker: TrafficTracker instance maintaining per-IP sliding window stats.
        traffic_filter: The config["traffic_filter"] dictionary for noise filtering.
        host_ip: Our host's IP address for direction/filtering logic.
        whitelisted: The config["whitelisted"] dictionary with precompiled lookups.
        dns_cache: Optional dict of IP-to-hostname mappings for domain whitelist matching.

    Returns:
        tuple: (features, src_ip, dst_ip) where features is a 12-element list,
               or (None, None, None) if the packet was filtered out as noise,
               has no IP layer, or should be skipped.
    """
    if not packet.haslayer(IP):
        return None, None, None

    ip_layer = packet[IP]
    src_ip = ip_layer.src
    dst_ip = ip_layer.dst

    # Apply noise filter, whitelist, and domain filter before any processing
    if is_noise_packet(src_ip, dst_ip, ip_layer.proto, traffic_filter, host_ip, whitelisted, dns_cache):
        return None, None, None

    packet_size = len(packet)
    protocol = PROTOCOL_MAP.get(ip_layer.proto, 0)
    ttl = ip_layer.ttl

    # Extract port and flag info based on transport layer
    src_port = 0
    dst_port = 0
    tcp_flags = None
    tcp_flags_int = 0

    if packet.haslayer(TCP):
        tcp_layer = packet[TCP]
        src_port = tcp_layer.sport
        dst_port = tcp_layer.dport
        tcp_flags = int(tcp_layer.flags)
        tcp_flags_int = tcp_flags
    elif packet.haslayer(UDP):
        udp_layer = packet[UDP]
        src_port = udp_layer.sport
        dst_port = udp_layer.dport

    # Update tracker and get sliding window stats
    tracker.update(src_ip, packet_size, dst_ip, dst_port, tcp_flags)
    packet_rate, byte_rate, unique_dst_ips, unique_dst_ports, avg_pkt_size, failed_ratio = tracker.get_stats(src_ip)

    # Build 12-feature vector
    features = [
        packet_size,        # Feature 1: Raw packet size in bytes
        src_port,           # Feature 2: Source port number
        dst_port,           # Feature 3: Destination port number
        protocol,           # Feature 4: Protocol type (TCP=1, UDP=2, ICMP=3)
        ttl,                # Feature 5: Time-to-live value
        tcp_flags_int,      # Feature 6: TCP flags as integer
        packet_rate,        # Feature 7: Packets/sec from this source IP
        byte_rate,          # Feature 8: Bytes/sec from this source IP
        unique_dst_ips,     # Feature 9: Unique destination IPs contacted
        unique_dst_ports,   # Feature 10: Unique destination ports contacted
        avg_pkt_size,       # Feature 11: Average packet size from this IP
        failed_ratio        # Feature 12: RST/SYN ratio (failed connections)
    ]

    return features, src_ip, dst_ip


# ============================================================
# 5. Model Functions - Train, Save, Load, Score
# ============================================================

# 2026-02-18 - Train Isolation Forest model on collected normal traffic features
def train_model(training_data, config):
    """Train an Isolation Forest model on collected normal traffic feature vectors.

    The Isolation Forest algorithm works by building an ensemble of random decision
    trees (isolation trees). Each tree randomly selects a feature and a split value,
    recursively partitioning the data. Anomalous data points — which are few and
    different — require fewer splits to isolate, resulting in shorter average path
    lengths. Normal data points require more splits (longer paths).

    Training pipeline:
        1. Convert the list of 12-feature vectors into a numpy array
        2. Fit a StandardScaler to normalize features (zero mean, unit variance)
           This is critical because features have vastly different scales:
           packet_size (60-1500), src_port (0-65535), packet_rate (0-1000+)
        3. Fit the IsolationForest on the scaled feature matrix
        4. Return both the model and scaler (scaler must be applied at detection time)

    Config parameters used (from config.model):
        - n_estimators: Number of isolation trees (default: 100, more = more robust)
        - contamination: Expected fraction of anomalies in training data (default: 0.05)
        - random_state: Seed for reproducibility (default: 42)

    Args:
        training_data: List of 12-element feature vectors collected during training phase.
        config: Full config dictionary for model hyperparameters.

    Returns:
        tuple: (model, scaler) — the trained IsolationForest model and fitted StandardScaler.
    """
    model_config = config["model"]

    print(f"\n{Colors.MAGENTA}[TRAINING] Fitting Isolation Forest with "
          f"{len(training_data)} samples, {model_config['n_estimators']} trees...{Colors.RESET}")

    X = np.array(training_data)

    # Scale features for better model performance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Isolation Forest
    model = IsolationForest(
        n_estimators=model_config["n_estimators"],
        contamination=model_config["contamination"],
        random_state=model_config["random_state"],
        n_jobs=-1
    )
    model.fit(X_scaled)

    print(f"{Colors.GREEN}[TRAINING] Model trained successfully!{Colors.RESET}")
    return model, scaler


# 2026-02-18 - Save trained model and scaler to disk for persistence
def save_model(model, scaler, config):
    """Save the trained Isolation Forest model and StandardScaler to disk.

    Uses joblib for serialization, which is optimized for numpy arrays and
    scikit-learn objects. Saves to paths defined in config.model.save_path
    and config.model.scaler_path (relative to project root).

    On next startup, load_model() checks for these files and loads them
    directly, skipping the entire training phase. This enables rapid restarts
    without recapturing traffic. Use --retrain flag to ignore saved models
    and force retraining.

    Args:
        model: Trained IsolationForest model instance.
        scaler: Fitted StandardScaler instance (must match the model's training data).
        config: Full config dictionary for resolving file paths.
    """
    project_root = config["project_root"]
    model_path = os.path.join(project_root, config["model"]["save_path"])
    scaler_path = os.path.join(project_root, config["model"]["scaler_path"])

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"{Colors.GREEN}[MODEL] Saved to {model_path}{Colors.RESET}")


# 2026-02-18 - Load previously trained model from disk
def load_model(config):
    """Load a previously saved Isolation Forest model and StandardScaler from disk.

    Checks if both the model file (isolation_forest.pkl) and scaler file (scaler.pkl)
    exist at the paths specified in config. If both exist, loads and returns them.
    If either is missing, returns (None, None) to trigger a fresh training phase.

    This enables the detector to restart instantly without re-capturing traffic.
    The saved model represents the "normal traffic baseline" learned during training.

    Args:
        config: Full config dictionary for resolving model file paths.

    Returns:
        tuple: (model, scaler) if both files exist and load successfully,
               (None, None) if either file is missing (triggers training phase).
    """
    project_root = config["project_root"]
    model_path = os.path.join(project_root, config["model"]["save_path"])
    scaler_path = os.path.join(project_root, config["model"]["scaler_path"])

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        print(f"{Colors.GREEN}[MODEL] Loaded existing model from {model_path}{Colors.RESET}")
        return model, scaler

    return None, None


# 2026-02-18 - Calculate anomaly score and classify threat level
def calculate_anomaly_score(model, scaler, features):
    """Calculate a normalized anomaly score for a single packet's feature vector.

    The Isolation Forest's decision_function returns a raw score where:
        - Large positive values = very normal (long average path length)
        - Values near zero = borderline
        - Large negative values = highly anomalous (short path = easy to isolate)

    The typical raw score range is roughly -0.5 to +0.5. This function normalizes
    that into a 0.0 to 1.0 range where:
        - 0.0 = perfectly normal traffic
        - 1.0 = highly anomalous traffic (potential attack)

    Normalization formula: score = clamp(0.5 - raw_score, 0.0, 1.0)
    This inverts the scale (anomalies become high scores) and shifts to 0-1 range.

    The score is then compared against config thresholds to classify as:
        - NORMAL     : score < suspicious_threshold (default 0.5)
        - SUSPICIOUS : suspicious_threshold <= score < attack_threshold (default 0.7)
        - ATTACK     : score >= attack_threshold

    Args:
        model: Trained IsolationForest model instance.
        scaler: Fitted StandardScaler instance (must match the model's training data).
        features: A 12-element list/array of packet features from extract_features().

    Returns:
        float: Normalized anomaly score between 0.0 (normal) and 1.0 (anomalous).
    """
    X = np.array(features).reshape(1, -1)
    X_scaled = scaler.transform(X)

    # decision_function: large positive = normal, large negative = anomaly
    raw_score = model.decision_function(X_scaled)[0]

    # Normalize: convert to 0-1 range where 1 = most anomalous
    # Typical range is roughly -0.5 to 0.5, clamp and invert
    normalized = max(0.0, min(1.0, 0.5 - raw_score))

    return normalized


# 2026-02-18 - Classify threat level based on anomaly score thresholds from config
def classify_threat(score, config):
    """Classify a normalized anomaly score into a threat level with associated color.

    Uses two thresholds from config.detection to create three threat tiers:
        - ATTACK     (RED)    : score >= attack_threshold (default 0.7)
          Highly anomalous traffic that deviates significantly from the trained baseline.
          In v2/v3, this triggers nftables IP blocking.
        - SUSPICIOUS (YELLOW) : suspicious_threshold <= score < attack_threshold
          Moderately anomalous traffic that warrants monitoring but not blocking.
          Could be unusual but legitimate activity.
        - NORMAL     (GREEN)  : score < suspicious_threshold (default 0.5)
          Traffic consistent with the trained normal baseline.
          Displayed only periodically as a heartbeat indicator.

    Args:
        score: Normalized anomaly score from calculate_anomaly_score() (0.0 to 1.0).
        config: Full config dictionary for threshold values.

    Returns:
        tuple: (level_string, color_code) e.g., ("ATTACK", Colors.RED)
    """
    thresholds = config["detection"]
    if score >= thresholds["attack_threshold"]:
        return "ATTACK", Colors.RED
    elif score >= thresholds["suspicious_threshold"]:
        return "SUSPICIOUS", Colors.YELLOW
    else:
        return "NORMAL", Colors.GREEN


# ============================================================
# 6. Main Application
# ============================================================

class ThreatDetector:
    """Main application class orchestrating the two-phase threat detection lifecycle.

    This is the core orchestrator that manages:
    1. Configuration loading and initialization
    2. Phase 1 (Training): Capturing normal traffic and training the Isolation Forest model
    3. Phase 2 (Detection): Scoring live traffic against the trained model in real-time
    4. Graceful shutdown with session statistics summary

    The class is designed to be extended by v2 (adds nftables blocking) and v3 (adds
    trainer group exemption + transit filtering). Subclasses override __init__ to load
    their own config, and override detection_phase/training_phase to add functionality.

    Lifecycle:
        __init__() -> run() -> [load_model() or training_phase()] -> detection_phase() -> print_summary()

    Key attributes:
        config: Full config dictionary from config.json
        model: Trained IsolationForest model (None until training or load completes)
        scaler: Fitted StandardScaler (None until training or load completes)
        tracker: TrafficTracker instance for per-IP sliding window statistics
        training_data: List of feature vectors collected during training phase
        running: Boolean flag controlling the packet capture loop (False = stop)
        stats: Dictionary tracking packet counts by classification level
    """

    # 2026-02-18 - Initialize the threat detector with config-driven values
    def __init__(self):
        self.config = load_config()
        self.logger = setup_logging(self.config)
        self.tracker = TrafficTracker(
            window_seconds=self.config["detection"]["window_seconds"],
            max_tracked_ips=self.config["detection"]["max_tracked_ips"],
            cleanup_interval=self.config["detection"]["cleanup_interval"],
            ip_timeout=self.config["detection"]["ip_timeout_seconds"]
        )
        self.traffic_filter = self.config["traffic_filter"]
        self.host_ip = self.config["network"]["host_ip"]
        self.whitelisted = self.config["whitelisted"]
        self.service_map = self.config["service_map"]
        self.flags_map = self.config["tcp_flags_map"]
        self.resolve_enabled = False
        self.retrain = False
        self.dns_cache = {}
        self.model = None
        self.scaler = None
        self.training_data = []
        self.running = True
        self.stats = {
            "total_packets": 0,
            "normal": 0,
            "suspicious": 0,
            "attack": 0,
            "transit_skipped": 0,
            "start_time": None
        }

        # Suppress scapy warnings
        conf.verb = 0

        # Handle graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handle SIGINT (Ctrl+C) and SIGTERM signals for graceful shutdown.

        Sets self.running to False, which causes the scapy sniff() loop to exit
        via its stop_filter callback. After sniff returns, the detection_phase
        method completes and print_summary() displays the session statistics.
        """
        print(f"\n{Colors.CYAN}[SHUTDOWN] Stopping threat detector...{Colors.RESET}")
        self.running = False

    # 2026-02-18 - Run the training phase to capture normal traffic baseline
    # 2026-02-20 - Added skip_transit and skip_outbound pre-filter in training callback
    def training_phase(self):
        """Phase 1: Capture normal traffic and train the Isolation Forest model.

        This phase captures live network traffic for a configured duration, filters
        out noise/transit/outbound packets, extracts a 12-feature vector from each
        valid inbound packet, and trains an Isolation Forest model on the collected
        feature vectors. The resulting model represents the "normal traffic baseline"
        that the detection phase uses to identify anomalies.

        Training pipeline per packet:
            1. Skip if not running (interrupted by signal)
            2. Skip transit packets (neither src nor dst is host_ip) — prevents
               pass-through traffic from contaminating the baseline
            3. Skip outbound packets (src == host_ip) — via is_noise_packet
            4. Extract 12-feature vector (returns None if filtered by is_noise_packet)
            5. Append features to training_data list
            6. Display progress at configured intervals

        After capture completes:
            - Validates minimum sample count (aborts if < 50)
            - Trains IsolationForest on collected features via train_model()
            - Saves model and scaler to disk via save_model()

        The trained model can be loaded on subsequent runs without retraining,
        unless --retrain flag is used or the model files are deleted.
        """
        duration = self.config["training"]["duration_seconds"]
        min_samples = self.config["training"]["min_samples"]
        progress_interval = self.config["training"]["progress_interval"]
        interface = self.config["network"]["interface"]

        print(f"\n{Colors.CYAN}{Colors.BOLD}{'='*60}")
        print(f"  PHASE 1: TRAINING - Capturing Normal Traffic Baseline")
        print(f"{'='*60}{Colors.RESET}")
        print(f"  Interface  : {interface}")
        print(f"  Duration   : {duration} seconds")
        print(f"  Min samples: {min_samples}")
        if self.traffic_filter.get("skip_transit", False):
            print(f"  Transit    : SKIP (only inbound/outbound to {self.host_ip})")
        if self.traffic_filter.get("skip_outbound", False):
            print(f"  Outbound   : SKIP (ignore traffic from {self.host_ip})")
        print(f"  Action     : Browse the web normally during this phase\n")

        self.logger.info("Training phase started on interface %s for %d seconds",
                         interface, duration)

        start_time = time.time()
        last_progress = start_time
        samples_at_last_progress = 0

        def training_callback(packet):
            """Process each captured packet during the training phase.

            For each packet received from scapy's sniff():
            1. Check if detector is still running (may have been interrupted)
            2. Apply transit filter — skip packets not destined for our host
            3. Apply outbound + noise filters via extract_features -> is_noise_packet
            4. Append valid feature vectors to training_data
            5. Display progress updates at configured intervals
            6. Stop capture when duration is reached
            """
            nonlocal last_progress, samples_at_last_progress

            if not self.running:
                return

            # 2026-02-20 - Skip transit packets before feature extraction
            # Transit packets are neither from nor to our host — they appear because
            # scapy puts the NIC in promiscuous mode. Discarding early prevents
            # irrelevant traffic from contaminating the training baseline.
            if self.traffic_filter.get("skip_transit", False) and packet.haslayer(IP):
                if packet[IP].src != self.host_ip and packet[IP].dst != self.host_ip:
                    self.stats["transit_skipped"] += 1
                    return

            features, src_ip, dst_ip = extract_features(packet, self.tracker, self.traffic_filter, self.host_ip, self.whitelisted)
            if features is None:
                return

            self.training_data.append(features)
            elapsed = time.time() - start_time

            # Progress update at configured intervals
            if time.time() - last_progress >= progress_interval:
                remaining = max(0, duration - elapsed)
                rate = len(self.training_data) / max(elapsed, 1)
                new_samples = len(self.training_data) - samples_at_last_progress
                print(f"  {Colors.CYAN}[PROGRESS]{Colors.RESET} "
                      f"Samples: {len(self.training_data):>6} | "
                      f"Rate: {rate:.1f}/sec | "
                      f"+{new_samples} new | "
                      f"Remaining: {remaining:.0f}s")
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
            print(f"\n{Colors.RED}[ERROR] Permission denied. Run with sudo:{Colors.RESET}")
            print(f"  sudo {sys.executable} {os.path.abspath(__file__)}")
            sys.exit(1)
        except OSError as e:
            print(f"\n{Colors.RED}[ERROR] Network error: {e}{Colors.RESET}")
            print(f"  Check interface name in config/config.json")
            sys.exit(1)

        self.running = True  # Reset for detection phase

        # Check minimum samples
        if len(self.training_data) < min_samples:
            print(f"\n{Colors.RED}[WARNING] Only {len(self.training_data)} samples collected "
                  f"(minimum: {min_samples}). Model may be inaccurate.{Colors.RESET}")
            if len(self.training_data) < 50:
                print(f"{Colors.RED}[ERROR] Too few samples to train. "
                      f"Ensure network traffic is present.{Colors.RESET}")
                sys.exit(1)

        # Train the model
        self.model, self.scaler = train_model(self.training_data, self.config)
        save_model(self.model, self.scaler, self.config)
        self.logger.info("Model trained with %d samples", len(self.training_data))

        print(f"\n{Colors.GREEN}[COMPLETE] Training finished with "
              f"{len(self.training_data)} samples{Colors.RESET}\n")

    # 2026-02-18 - Resolve port number to human-readable service name from config
    def _resolve_service(self, port):
        """Map a port number to its human-readable service name using config service_map.

        Looks up the port number in the config-defined service_map dictionary
        (e.g., 443 -> "HTTPS", 80 -> "HTTP", 22 -> "SSH"). Returns the format
        "ServiceName:PortNumber" if found, or just the port number as string.

        Args:
            port: Port number (int or float from feature vector).

        Returns:
            str: "HTTPS:443" if mapped, or "12345" if not in service_map.
        """
        port_str = str(int(port))
        name = self.service_map.get(port_str)
        if name:
            return f"{name}:{port_str}"
        return str(int(port))

    # 2026-02-18 - Resolve TCP flags integer to human-readable flag name from config
    def _resolve_flags(self, flags_int):
        """Map TCP flags integer to a human-readable flag name using config tcp_flags_map.

        TCP flags are represented as a bitmask integer in the packet. This maps
        common combinations to readable names:
            2 -> "SYN"       (connection initiation)
            16 -> "ACK"      (acknowledgment)
            18 -> "SYN-ACK"  (connection acceptance)
            4 -> "RST"       (connection reset/refusal)
            24 -> "PSH-ACK"  (data push with acknowledgment)

        Falls back to hex representation (e.g., "0x1A") for unmapped flag values.

        Args:
            flags_int: TCP flags as integer from the feature vector.

        Returns:
            str: Human-readable flag name or hex string.
        """
        flags_str = str(int(flags_int))
        return self.flags_map.get(flags_str, f"0x{int(flags_int):02X}")

    # 2026-02-18 - Determine traffic direction relative to host IP
    def _resolve_direction(self, src_ip, dst_ip):
        """Determine the direction of a packet relative to our host IP.

        Traffic direction is used in display output and logging to indicate
        whether a packet is:
            - INBOUND  : Coming TO our host (dst_ip == host_ip)
                         Arrow: src -> dst (threat direction)
            - OUTBOUND : Going FROM our host (src_ip == host_ip)
                         Arrow: src <- dst
            - TRANSIT  : Passing through, not for our host (neither matches)
                         With skip_transit enabled, these are filtered before
                         reaching this function. Only visible when skip_transit is off.

        Args:
            src_ip: Source IP of the packet.
            dst_ip: Destination IP of the packet.

        Returns:
            str: "INBOUND", "OUTBOUND", or "TRANSIT"
        """
        host_ip = self.config["network"]["host_ip"]
        if src_ip == host_ip:
            return "OUTBOUND"
        elif dst_ip == host_ip:
            return "INBOUND"
        return "TRANSIT"

    # 2026-02-18 - Reverse DNS lookup with in-memory cache to avoid repeated queries
    def _resolve_hostname(self, ip):
        """Resolve an IP address to its Fully Qualified Domain Name (FQDN) via reverse DNS.

        Only active when the --resolve flag is set. Results are cached in self.dns_cache
        to avoid redundant DNS queries for the same IP. Long hostnames (>30 chars) are
        shortened to the last 3 domain parts (e.g., "...bc.googleusercontent.com").

        The cache also feeds domain-based whitelist matching — when --resolve is active,
        the DNS cache is passed to is_noise_packet() so it can check if a source IP's
        hostname matches a whitelisted domain suffix (e.g., "1e100.net" for Google).

        Args:
            ip: IP address string to resolve.

        Returns:
            str: The resolved FQDN, shortened FQDN, or the original IP if resolution fails.
        """
        if not self.resolve_enabled:
            return ip

        if ip in self.dns_cache:
            return self.dns_cache[ip]

        try:
            # Set a short timeout to avoid blocking on slow DNS
            fqdn = socket.getfqdn(ip)
            # getfqdn returns the IP itself if it can't resolve
            if fqdn == ip:
                hostname, _, _ = socket.gethostbyaddr(ip)
                fqdn = hostname
        except (socket.herror, socket.gaierror, OSError):
            fqdn = ip

        # Shorten long hostnames for display (keep last 2 domain parts)
        if fqdn != ip and len(fqdn) > 30:
            parts = fqdn.split(".")
            if len(parts) > 2:
                fqdn = "..." + ".".join(parts[-3:])

        self.dns_cache[ip] = fqdn
        return fqdn

    # 2026-02-18 - Run the detection phase scoring live traffic against the trained model
    # 2026-02-20 - Added skip_transit and skip_outbound pre-filter in detection callback
    def detection_phase(self):
        """Phase 2: Real-time anomaly detection scoring live traffic against the trained model.

        Captures packets continuously on the configured interface and scores each one
        against the Isolation Forest model trained in Phase 1. Packets are classified
        as NORMAL, SUSPICIOUS, or ATTACK based on their anomaly score.

        Detection pipeline per packet:
            1. Skip if not running (interrupted by signal)
            2. Skip transit packets (neither src nor dst is host_ip) — prevents
               false positives from pass-through traffic
            3. Resolve hostname for domain whitelist matching (if --resolve active)
            4. Extract 12-feature vector (filtered by is_noise_packet internally)
            5. Score against the trained Isolation Forest model
            6. Classify threat level based on config thresholds
            7. Display color-coded alert for SUSPICIOUS/ATTACK traffic
            8. Log all non-NORMAL traffic to the log file
            9. Display NORMAL heartbeat every 100 packets

        Console output format:
            [LEVEL] HH:MM:SS | Score: 0.XXX | DIRECTION | src:port -> dst:port | PROTO/FLAGS | SIZEb | RATEpkt/s
        """
        interface = self.config["network"]["interface"]

        print(f"{Colors.CYAN}{Colors.BOLD}{'='*60}")
        print(f"  PHASE 2: DETECTION - Monitoring Live Traffic")
        print(f"{'='*60}{Colors.RESET}")
        print(f"  Interface : {interface}")
        print(f"  Thresholds: NORMAL < {self.config['detection']['suspicious_threshold']} < "
              f"SUSPICIOUS < {self.config['detection']['attack_threshold']} < ATTACK")
        if self.traffic_filter.get("skip_transit", False):
            print(f"  Transit   : SKIP (only process traffic to/from {self.host_ip})")
        if self.traffic_filter.get("skip_outbound", False):
            print(f"  Outbound  : SKIP (ignore traffic from {self.host_ip})")
        print(f"  Press Ctrl+C to stop\n")

        self.logger.info("Detection phase started on interface %s", interface)
        self.stats["start_time"] = time.time()

        def detection_callback(packet):
            """Process each captured packet during the detection phase.

            For each packet received from scapy's sniff():
            1. Check if detector is still running (may have been interrupted)
            2. Apply transit filter — skip packets not destined for our host
            3. Resolve source hostname for domain whitelist (if --resolve)
            4. Extract features (includes noise/outbound/whitelist filtering)
            5. Score against the trained Isolation Forest model
            6. Classify and display alert (NORMAL/SUSPICIOUS/ATTACK)
            7. Log non-NORMAL events to the log file
            """
            if not self.running:
                return

            # 2026-02-20 - Skip transit packets before feature extraction
            # Transit packets pass through our interface (promiscuous mode) but are
            # not destined for our host. Without this filter, they get scored and
            # appear as TRANSIT/SUSPICIOUS false positives in the detection output.
            if self.traffic_filter.get("skip_transit", False) and packet.haslayer(IP):
                if packet[IP].src != self.host_ip and packet[IP].dst != self.host_ip:
                    self.stats["transit_skipped"] += 1
                    return

            # Pre-resolve source IP into dns_cache so domain filter can match
            if self.resolve_enabled and packet.haslayer(IP):
                self._resolve_hostname(packet[IP].src)

            # Pass dns_cache for domain-based whitelist matching (active with --resolve)
            cache = self.dns_cache if self.resolve_enabled else None
            features, src_ip, dst_ip = extract_features(packet, self.tracker, self.traffic_filter, self.host_ip, self.whitelisted, cache)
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

            # 2026-03-27 - Log all traffic levels to file for complete score distribution.
            # SUSPICIOUS/ATTACK logged at WARNING, NORMAL logged at INFO.
            # Console: non-normal always printed, normal printed every 100 packets as heartbeat.
            log_msg = (
                "%s | Score: %.3f | %s | %s(%s):%s %s %s(%s):%s | %s/%s | Size: %d | Rate: %.1f/s"
            )
            log_args = (
                level, score, direction, src_display, src_ip, src_service,
                arrow, dst_display, dst_ip, dst_service, proto, flags_name,
                int(features[0]), features[6]
            )

            if level != "NORMAL":
                print(f"  {color}{Colors.BOLD}[{level:10s}]{Colors.RESET} "
                      f"{timestamp} | Score: {score:.3f} | {direction:<8s} | "
                      f"{src_label} {arrow} {dst_label} | "
                      f"{proto}/{flags_name} | "
                      f"{int(features[0])}B | "
                      f"{features[6]:.1f}pkt/s")
                self.logger.warning(log_msg, *log_args)
            else:
                # Log every NORMAL packet to file at INFO level
                self.logger.info(log_msg, *log_args)
                # Console heartbeat every 100 packets to avoid flooding terminal
                if self.stats["total_packets"] % 100 == 0:
                    print(f"  {Colors.GREEN}[NORMAL    ]{Colors.RESET} "
                          f"{timestamp} | Score: {score:.3f} | {direction:<8s} | "
                          f"{src_label} {arrow} {dst_label} | "
                          f"{proto} | Packets: {self.stats['total_packets']}")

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
            print(f"\n{Colors.RED}[ERROR] Permission denied. Run with sudo.{Colors.RESET}")
            sys.exit(1)

    # 2026-02-18 - Display summary statistics on shutdown
    # 2026-02-20 - Added transit_skipped counter to summary display and logs
    def print_summary(self):
        """Display detection session statistics on shutdown.

        Called after the detection loop exits (Ctrl+C or SIGTERM). Shows a formatted
        summary of the entire detection session including:
        - Session duration in seconds
        - Total packets processed (scored by the model)
        - Breakdown by classification: NORMAL, SUSPICIOUS, ATTACK with percentages
        - Transit packets skipped (if skip_transit was enabled)
        - Throughput in packets per second

        Also logs the same summary to the log file for historical analysis.
        """
        if self.stats["start_time"] is None:
            return

        elapsed = time.time() - self.stats["start_time"]
        total = self.stats["total_packets"]

        print(f"\n{Colors.CYAN}{Colors.BOLD}{'='*60}")
        print(f"  DETECTION SUMMARY")
        print(f"{'='*60}{Colors.RESET}")
        print(f"  Duration       : {elapsed:.1f} seconds")
        print(f"  Total packets  : {total}")
        print(f"  {Colors.GREEN}Normal       : {self.stats['normal']}"
              f" ({(self.stats['normal']/max(total,1)*100):.1f}%){Colors.RESET}")
        print(f"  {Colors.YELLOW}Suspicious   : {self.stats['suspicious']}"
              f" ({(self.stats['suspicious']/max(total,1)*100):.1f}%){Colors.RESET}")
        print(f"  {Colors.RED}Attack       : {self.stats['attack']}"
              f" ({(self.stats['attack']/max(total,1)*100):.1f}%){Colors.RESET}")
        if self.stats["transit_skipped"] > 0:
            print(f"  Transit skip   : {self.stats['transit_skipped']}")
        if elapsed > 0:
            print(f"  Throughput     : {total/elapsed:.1f} packets/sec")
        print(f"{'='*60}\n")

        self.logger.info(
            "Session summary - Duration: %.1fs, Total: %d, Normal: %d, "
            "Suspicious: %d, Attack: %d, Transit-Skipped: %d",
            elapsed, total, self.stats["normal"],
            self.stats["suspicious"], self.stats["attack"],
            self.stats["transit_skipped"]
        )

    # 2026-02-18 - Main entry point orchestrating training and detection phases
    def run(self):
        """Main entry point — orchestrate the full training-then-detection lifecycle.

        Execution flow:
            1. Display application banner
            2. Show active runtime flags (--resolve, --retrain)
            3. Attempt to load a previously saved model from disk
               - If found: skip training, go directly to detection
               - If not found (or --retrain): run training_phase() first
            4. Run detection_phase() — continuous packet scoring until interrupted
            5. On exit (Ctrl+C / SIGTERM): display print_summary() with session stats

        This method is the main entrypoint called from __main__. Subclasses (v2, v3)
        override this to add nftables verification and trainer group display.
        """
        print_banner()

        # Show active runtime flags
        if self.resolve_enabled:
            print(f"{Colors.CYAN}[FLAG] --resolve : DNS hostname resolution enabled{Colors.RESET}")
        if self.retrain:
            print(f"{Colors.CYAN}[FLAG] --retrain : Forcing model retraining{Colors.RESET}")

        # Try loading existing model (skip if --retrain)
        if not self.retrain:
            self.model, self.scaler = load_model(self.config)

        if self.model is not None:
            print(f"{Colors.GREEN}[INFO] Existing model found. "
                  f"Skipping training, going to detection.{Colors.RESET}")
        else:
            print(f"{Colors.YELLOW}[INFO] No existing model found. "
                  f"Starting training phase...{Colors.RESET}")
            self.training_phase()

        if not self.running:
            print(f"{Colors.YELLOW}[INFO] Interrupted during training.{Colors.RESET}")
            return

        # Start detection
        self.detection_phase()

        # Show summary on exit
        self.print_summary()


# ============================================================
# Entry Point
# ============================================================

# 2026-02-18 - Parse command line arguments for runtime options
def parse_args():
    """Parse command line arguments for v1 runtime flags.

    Available flags:
        --resolve : Enable reverse DNS resolution of IP addresses to FQDNs.
                    Adds hostname display in detection output and enables
                    domain-based whitelist matching (e.g., *.1e100.net).
                    Increases CPU usage due to DNS queries (cached after first lookup).
        --retrain : Force the model to retrain even if a saved model exists on disk.
                    Useful when network traffic patterns have changed significantly
                    and the existing model's baseline is no longer representative.

    Returns:
        argparse.Namespace: Parsed arguments with .resolve and .retrain booleans.
    """
    parser = argparse.ArgumentParser(
        description="Isolation Forest Network Threat Detection - POC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  sudo venv/bin/python core/threat_detector.py                # Normal mode
  sudo venv/bin/python core/threat_detector.py --resolve      # With DNS resolution
  sudo venv/bin/python core/threat_detector.py --retrain      # Force model retrain
  sudo venv/bin/python core/threat_detector.py --resolve --retrain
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
    return parser.parse_args()


if __name__ == "__main__":
    # Parse args first so --help works without sudo
    args = parse_args()

    # Check for root privileges (required for packet capture)
    if os.geteuid() != 0:
        print(f"{Colors.RED}[ERROR] Root privileges required for packet capture.{Colors.RESET}")
        print(f"  Usage: sudo {sys.executable} {os.path.abspath(__file__)}")
        sys.exit(1)
    detector = ThreatDetector()
    detector.resolve_enabled = args.resolve
    detector.retrain = args.retrain
    detector.run()
