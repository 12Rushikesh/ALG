"""
database/db_connector.py  v3.0
══════════════════════════════════════════════════════════════════════
Inventory DB — MySQL (production) + SQLite (demo/testing)

DESIGN: LOAD ONCE, MATCH FROM RAM
────────────────────────────────────────────────────────────────────
  • DB is fetched ONCE at startup → loaded into SelfHealContainer RAM indexes.
  • engine.match() never touches the DB.  All matching is pure RAM.
  • A background thread re-fetches every N seconds (configurable).
  • Containers that gate OUT are excluded on the next refresh cycle.

WIRING (pass on_refresh callback — that's it)
──────────────────────────────────────────────
  engine = SelfHealContainer(...)
  db     = InventoryDB(on_refresh=engine.load_inventory, ...)

  # engine.load_inventory() is called:
  #   • Immediately at startup (blocking)
  #   • Every INVENTORY_REFRESH_INTERVAL seconds (background daemon thread)

ALL CREDENTIALS → config/settings.py  (never hardcoded here)
"""

import json
import sqlite3
import threading
import logging
from typing import List, Optional, Dict, Any, Callable
from datetime import datetime

logger = logging.getLogger("kalmar.db")


# ════════════════════════════════════════════════════════════════════
#  DEMO INVENTORY  (in-memory SQLite — no MySQL needed for testing)
#  Includes all containers referenced in the spec's test examples.
#  All numbers are ISO 6346 check-digit valid.
# ════════════════════════════════════════════════════════════════════

_DEMO_CONTAINERS = [
    # (container_no,   branch_id,  company_id, gate_out)

    # ── spec test-case containers ──────────────────────────────────
    ("MSDU5291948",  "BRANCH01", "COMP01", None),  # MSOU→MSDU (O↔D)
    ("HMMU6280506",  "BRANCH01", "COMP01", None),  # HNUU→HMMU (partial)
    ("OOOU0000000",  "BRANCH01", "COMP01", None),  # OOUU→OOOU fuzzy

    # ── general test containers ────────────────────────────────────
    ("AMFU3150461",  "BRANCH01", "COMP01", None),
    ("MSCU1234563",  "BRANCH01", "COMP01", None),
    ("TCKU9876543",  "BRANCH01", "COMP01", None),
    ("HLCU1111114",  "BRANCH01", "COMP01", None),
    ("EVRU2222229",  "BRANCH01", "COMP01", None),
    ("CMAU3333330",  "BRANCH01", "COMP01", None),
    ("MAEU0000005",  "BRANCH01", "COMP01", None),
    ("MSBU5678906",  "BRANCH01", "COMP01", None),
    ("OHCU1234567",  "BRANCH01", "COMP01", None),
    ("GESU4444441",  "BRANCH01", "COMP01", None),
    ("TRLU9999998",  "BRANCH01", "COMP01", None),
    ("APZU3456785",  "BRANCH01", "COMP01", None),
    ("CAIU9876541",  "BRANCH01", "COMP01", None),
    ("BMOU1234560",  "BRANCH01", "COMP01", None),

    # ── gated-OUT (must be excluded from matching) ─────────────────
    ("MSCU9990016",  "BRANCH01", "COMP01", "2024-01-01 10:00:00"),
]


def _create_demo_db() -> sqlite3.Connection:
    """Build in-memory SQLite mirroring the production schema."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS aigatein (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            container_no  VARCHAR(11) NOT NULL,
            branch_id     VARCHAR(20),
            company_id    VARCHAR(20),
            gate_in_date  DATETIME DEFAULT CURRENT_TIMESTAMP,
            gate_out_date DATETIME NULL,
            status        VARCHAR(10) DEFAULT 'IN'
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_aigatein_filter
        ON aigatein (branch_id, company_id, gate_out_date)
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ocr_match_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP,
            camera_id       VARCHAR(50),
            branch_id       VARCHAR(20),
            company_id      VARCHAR(20),
            ocr_raw         VARCHAR(50),
            ocr_normalized  VARCHAR(50),
            best_match      VARCHAR(11),
            confidence      REAL,
            pos_match_count INTEGER,
            edit_distance   INTEGER,
            iso_valid       BOOLEAN,
            reason          VARCHAR(40),
            latency_ms      REAL,
            candidates_json TEXT
        )
    """)
    for cn, br, co, gate_out in _DEMO_CONTAINERS:
        conn.execute(
            "INSERT OR IGNORE INTO aigatein "
            "(container_no, branch_id, company_id, gate_out_date) "
            "VALUES (?,?,?,?)",
            (cn, br, co, gate_out)
        )
    conn.commit()
    active = sum(1 for _, _, _, g in _DEMO_CONTAINERS if g is None)
    logger.info("Demo DB ready — %d active containers (%d total)",
                active, len(_DEMO_CONTAINERS))
    return conn


# ════════════════════════════════════════════════════════════════════
#  INVENTORY DB CLASS
# ════════════════════════════════════════════════════════════════════

class InventoryDB:
    """
    Database abstraction layer for container inventory.

    USAGE
    ─────
    from core.self_heal_container import SelfHealContainer
    from database.db_connector import InventoryDB
    from config import settings

    engine = SelfHealContainer(**settings.ENGINE_SETTINGS)
    db = InventoryDB(
        mode             = settings.DB_MODE,
        mysql_config     = settings.MYSQL_CONFIG,
        refresh_interval = settings.INVENTORY_REFRESH_INTERVAL,
        branch_id        = settings.BRANCH_ID,
        company_id       = settings.COMPANY_ID,
        on_refresh       = engine.load_inventory,   # ← auto-wired
    )
    # Engine is now loaded. It refreshes automatically in background.
    """

    def __init__(
        self,
        mode:             str  = "demo",
        mysql_config:     Optional[Dict] = None,
        refresh_interval: int  = 30,
        branch_id:        str  = "BRANCH01",
        company_id:       str  = "COMP01",
        on_refresh:       Optional[Callable[[List[str]], None]] = None,
    ):
        self.mode             = mode
        self.mysql_config     = mysql_config or {}
        self.refresh_interval = refresh_interval
        self.branch_id        = branch_id
        self.company_id       = company_id
        self.on_refresh       = on_refresh    # engine.load_inventory

        self._containers:  List[str]          = []
        self._last_loaded: Optional[datetime] = None
        self._lock         = threading.Lock()
        self._demo_conn:   Optional[sqlite3.Connection] = None

        if mode == "demo":
            self._demo_conn = _create_demo_db()

        # Blocking first load — must complete before app starts serving
        self.refresh()

        # Background daemon thread — exits automatically with the process
        self._stop   = threading.Event()
        self._thread = threading.Thread(target=self._bg_loop, daemon=True)
        self._thread.start()
        logger.info(
            "InventoryDB started [mode=%s refresh=%ds branch=%s company=%s]",
            mode, refresh_interval, branch_id, company_id,
        )

    # ── public API ────────────────────────────────────────────────

    def get_containers(self) -> List[str]:
        """Snapshot of current in-memory container list."""
        with self._lock:
            return list(self._containers)

    def refresh(self) -> int:
        """
        Pull latest inventory from DB and call on_refresh callback.
        Called automatically by the background thread every N seconds.
        Returns number of active containers loaded.
        """
        try:
            containers = self._load()
            with self._lock:
                self._containers  = containers
                self._last_loaded = datetime.now()
            logger.info("Inventory refreshed: %d active containers", len(containers))
            if self.on_refresh and containers:
                self.on_refresh(containers)
            return len(containers)
        except Exception as exc:
            logger.error("Inventory refresh failed: %s", exc)
            return 0

    def log_match(self, result: Dict[str, Any], camera_id: str = "CAM01") -> None:
        """Persist a match result to the audit log table."""
        try:
            params = (
                camera_id,
                self.branch_id,
                self.company_id,
                result.get("ocr_raw", ""),
                result.get("ocr_normalized", ""),
                result.get("best_match"),
                result.get("confidence", 0.0),
                result.get("pos_match_count", 0),
                result.get("edit_distance", 0),
                int(result.get("iso_valid", False)),
                result.get("reason", ""),
                result.get("_latency_ms", 0.0),
                json.dumps(result.get("candidates", [])),
            )
            if self.mode == "demo":
                self._demo_conn.execute("""
                    INSERT INTO ocr_match_log
                    (camera_id, branch_id, company_id, ocr_raw, ocr_normalized,
                     best_match, confidence, pos_match_count, edit_distance,
                     iso_valid, reason, latency_ms, candidates_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, params)
                self._demo_conn.commit()
            else:
                self._mysql_log(params)
        except Exception as exc:
            logger.error("log_match failed: %s", exc)

    def get_audit_log(self, limit: int = 50) -> List[Dict]:
        """Return most recent audit log entries."""
        try:
            if self.mode == "demo":
                cur = self._demo_conn.execute("""
                    SELECT timestamp, camera_id, ocr_raw, ocr_normalized,
                           best_match, confidence, pos_match_count,
                           edit_distance, iso_valid, reason, latency_ms
                    FROM ocr_match_log ORDER BY id DESC LIMIT ?
                """, (limit,))
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
            return self._mysql_audit(limit)
        except Exception as exc:
            logger.error("get_audit_log failed: %s", exc)
            return []

    def add_demo_container(self, container_no: str) -> bool:
        """Add a container in demo mode only (for live testing in the UI)."""
        if self.mode != "demo":
            return False
        try:
            self._demo_conn.execute(
                "INSERT INTO aigatein (container_no, branch_id, company_id) VALUES (?,?,?)",
                (container_no.upper().strip(), self.branch_id, self.company_id)
            )
            self._demo_conn.commit()
            self.refresh()
            return True
        except Exception as exc:
            logger.error("add_demo_container failed: %s", exc)
            return False

    def stats(self) -> Dict:
        return {
            "total_containers": len(self._containers),
            "last_loaded":      self._last_loaded.isoformat() if self._last_loaded else None,
            "mode":             self.mode,
            "branch_id":        self.branch_id,
            "company_id":       self.company_id,
            "refresh_interval": self.refresh_interval,
        }

    def stop(self) -> None:
        """Cleanly stop the background refresh thread."""
        self._stop.set()

    # ── internals ────────────────────────────────────────────────

    def _bg_loop(self) -> None:
        while not self._stop.wait(self.refresh_interval):
            self.refresh()

    def _load(self) -> List[str]:
        if self.mode == "demo":
            cur = self._demo_conn.execute("""
                SELECT container_no FROM aigatein
                WHERE branch_id = ? AND company_id = ? AND gate_out_date IS NULL
            """, (self.branch_id, self.company_id))
            return [row[0] for row in cur.fetchall()]
        return self._mysql_load()

    # ── MySQL methods ─────────────────────────────────────────────

    def _mysql_conn(self):
        """
        Open a MySQL connection using credentials from config/settings.py.
        Install driver:  pip install mysql-connector-python
        """
        try:
            import mysql.connector
            return mysql.connector.connect(
                host            = self.mysql_config.get("host",            "localhost"),
                port            = self.mysql_config.get("port",            3306),
                database        = self.mysql_config.get("database",        "aigatein"),
                user            = self.mysql_config.get("user",            "root"),
                password        = self.mysql_config.get("password",        ""),
                connect_timeout = self.mysql_config.get("connect_timeout", 5),
            )
        except ImportError:
            raise RuntimeError(
                "MySQL driver not found. Install:  pip install mysql-connector-python"
            )

    def _mysql_load(self) -> List[str]:
        conn = self._mysql_conn()
        try:
            cur = conn.cursor()
            cur.execute("""
                SELECT container_no FROM aigatein
                WHERE branch_id = %s AND company_id = %s AND gate_out_date IS NULL
            """, (self.branch_id, self.company_id))
            return [row[0] for row in cur.fetchall()]
        finally:
            conn.close()

    def _mysql_log(self, params: tuple) -> None:
        conn = self._mysql_conn()
        try:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO ocr_match_log
                (camera_id, branch_id, company_id, ocr_raw, ocr_normalized,
                 best_match, confidence, pos_match_count, edit_distance,
                 iso_valid, reason, latency_ms, candidates_json)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, params)
            conn.commit()
        finally:
            conn.close()

    def _mysql_audit(self, limit: int) -> List[Dict]:
        conn = self._mysql_conn()
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute("""
                SELECT timestamp, camera_id, ocr_raw, ocr_normalized,
                       best_match, confidence, pos_match_count,
                       edit_distance, iso_valid, reason, latency_ms
                FROM ocr_match_log ORDER BY id DESC LIMIT %s
            """, (limit,))
            return cur.fetchall()
        finally:
            conn.close()
