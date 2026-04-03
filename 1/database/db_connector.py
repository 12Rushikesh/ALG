"""
database/db_connector.py
========================
MySQL connector for aigatein yard inventory.
Supports real MySQL AND a SQLite demo mode (no MySQL needed for testing).
"""

import time
import logging
import sqlite3
import threading
from typing import List, Optional, Dict, Any
from datetime import datetime

logger = logging.getLogger("kalmar.db")


# ===========================================================================
# DEMO MODE — SQLite (works out of the box, no MySQL needed)
# All container numbers below are ISO 6346 check-digit valid.
# ===========================================================================

DEMO_CONTAINERS = [
    # (container_no,    branch_id,  company_id, status)
    ("MSCU1234563", "BRANCH01", "COMP01", "IN"),   # exact match test
    ("TCKU9876547", "BRANCH01", "COMP01", "IN"),
    ("HLCU1111112", "BRANCH01", "COMP01", "IN"),
    ("EVRU2222224", "BRANCH01", "COMP01", "IN"),
    ("CMAU3333335", "BRANCH01", "COMP01", "IN"),
    ("MAEU0000007", "BRANCH01", "COMP01", "IN"),
    ("MSBU5678900", "BRANCH01", "COMP01", "IN"),   # confusion: MS8U5678900 → MSBU5678900
    ("OHCU1234563", "BRANCH01", "COMP01", "IN"),   # confusion: 0HCU1234563 → OHCU1234563
    ("GESU4444448", "BRANCH01", "COMP01", "IN"),
    ("TRLU9999992", "BRANCH01", "COMP01", "IN"),
    ("MSCU9990000", "BRANCH01", "COMP01", "IN"),
    ("TGHU0000005", "BRANCH01", "COMP01", "IN"),
    ("APZU3456780", "BRANCH01", "COMP01", "IN"),
    ("BMOU1234569", "BRANCH01", "COMP01", "IN"),
    ("CAIU9876546", "BRANCH01", "COMP01", "IN"),
    ("MSCU9990016", "BRANCH01", "COMP01", "OUT"),  # gated OUT — excluded from inventory
]


def create_demo_db(db_path: str = ":memory:") -> sqlite3.Connection:
    """Create an in-memory SQLite DB that mirrors aigatein schema."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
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
            edit_distance   INTEGER,
            iso_valid       BOOLEAN,
            reason          VARCHAR(30),
            latency_ms      REAL,
            candidates_json TEXT
        )
    """)
    for cn, br, co, status in DEMO_CONTAINERS:
        gate_out = "2024-01-01 10:00:00" if status == "OUT" else None
        conn.execute(
            "INSERT OR IGNORE INTO aigatein "
            "(container_no, branch_id, company_id, gate_out_date, status) VALUES (?,?,?,?,?)",
            (cn, br, co, gate_out, status)
        )
    conn.commit()
    logger.info("Demo SQLite DB created with %d containers", len(DEMO_CONTAINERS))
    return conn


# ===========================================================================
# INVENTORY LOADER
# ===========================================================================

class InventoryDB:
    """
    Abstraction over MySQL (production) and SQLite (demo/testing).
    Auto-refreshes inventory every `refresh_interval` seconds.
    """

    def __init__(self, mode: str = "demo", mysql_config: Optional[Dict] = None,
                 refresh_interval: int = 30, branch_id: str = "B00001",
                 company_id: str = "C00001"):
        self.mode = mode
        self.mysql_config = mysql_config or {}
        self.refresh_interval = refresh_interval
        self.branch_id = branch_id
        self.company_id = company_id

        self._containers: List[str] = []
        self._last_loaded: Optional[datetime] = None
        self._lock = threading.Lock()

        self._demo_conn: Optional[sqlite3.Connection] = None
        if mode == "demo":
            self._demo_conn = create_demo_db()

        self.refresh()

        self._stop_event = threading.Event()
        self._refresh_thread = threading.Thread(target=self._background_refresh, daemon=True)
        self._refresh_thread.start()

    def get_containers(self) -> List[str]:
        with self._lock:
            return list(self._containers)

    def refresh(self) -> int:
        try:
            containers = self._load_from_db()
            with self._lock:
                self._containers = containers
                self._last_loaded = datetime.now()
            logger.info("Inventory refreshed: %d active containers", len(containers))
            return len(containers)
        except Exception as e:
            logger.error("Inventory refresh failed: %s", e)
            return 0

    def log_match(self, result: Dict[str, Any], camera_id: str = "CAM01") -> None:
        import json
        try:
            candidates_json = json.dumps(result.get("candidates", []))
            if self.mode == "demo":
                self._demo_conn.execute("""
                    INSERT INTO ocr_match_log
                    (camera_id, branch_id, company_id, ocr_raw, ocr_normalized,
                     best_match, confidence, edit_distance, iso_valid, reason,
                     latency_ms, candidates_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    camera_id, self.branch_id, self.company_id,
                    result.get("ocr_raw", ""), result.get("ocr_normalized", ""),
                    result.get("best_match"), result.get("confidence", 0),
                    result.get("edit_distance", 0), result.get("iso_valid", False),
                    result.get("reason", ""), result.get("_latency_ms", 0), candidates_json
                ))
                self._demo_conn.commit()
            else:
                self._mysql_log_match(result, camera_id, candidates_json)
        except Exception as e:
            logger.error("Failed to log match: %s", e)

    def get_audit_log(self, limit: int = 50) -> List[Dict]:
        try:
            if self.mode == "demo":
                cursor = self._demo_conn.execute("""
                    SELECT timestamp, ocr_raw, best_match, confidence,
                           edit_distance, iso_valid, reason, latency_ms, camera_id
                    FROM ocr_match_log ORDER BY id DESC LIMIT ?
                """, (limit,))
                cols = [d[0] for d in cursor.description]
                return [dict(zip(cols, row)) for row in cursor.fetchall()]
            else:
                return self._mysql_get_audit_log(limit)
        except Exception as e:
            logger.error("Failed to fetch audit log: %s", e)
            return []

    def add_demo_container(self, container_no: str) -> bool:
        if self.mode != "demo":
            return False
        try:
            self._demo_conn.execute(
                "INSERT INTO aigatein (container_no, branch_id, company_id, status) VALUES (?,?,?,?)",
                (container_no, self.branch_id, self.company_id, "IN")
            )
            self._demo_conn.commit()
            self.refresh()
            return True
        except Exception as e:
            logger.error("Failed to add demo container: %s", e)
            return False

    def inventory_stats(self) -> Dict:
        return {
            "total": len(self._containers),
            "last_loaded": self._last_loaded.isoformat() if self._last_loaded else None,
            "mode": self.mode,
            "branch_id": self.branch_id,
            "company_id": self.company_id,
        }

    def _load_from_db(self) -> List[str]:
        if self.mode == "demo":
            cursor = self._demo_conn.execute("""
                SELECT container_no FROM aigatein
                WHERE branch_id = ? AND company_id = ? AND gate_out_date IS NULL
            """, (self.branch_id, self.company_id))
            return [row[0] for row in cursor.fetchall()]
        else:
            return self._mysql_load()

    def _background_refresh(self):
        while not self._stop_event.wait(self.refresh_interval):
            self.refresh()

    def stop(self):
        self._stop_event.set()

    # ── MySQL production methods ──────────────────────────────────────────

    def _get_mysql_conn(self):
        try:
            import mysql.connector
            return mysql.connector.connect(
                host=self.mysql_config.get("host", "localhost"),
                user=self.mysql_config.get("user", "root"),
                password=self.mysql_config.get("password", "rapport"),
                database=self.mysql_config.get("database", "yard"),
                port=self.mysql_config.get("port", 3306),
                connect_timeout=5,
            )
        except ImportError:
            raise RuntimeError("Run: pip install mysql-connector-python")

    def _mysql_load(self) -> List[str]:
        conn = self._get_mysql_conn()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT container_no FROM aigatein
                WHERE branch_id = %s AND company_id = %s AND gate_out_date IS NULL
            """, (self.branch_id, self.company_id))
            return [row[0] for row in cursor.fetchall()]
        finally:
            conn.close()

    def _mysql_log_match(self, result, camera_id, candidates_json):
        conn = self._get_mysql_conn()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO ocr_match_log
                (camera_id, branch_id, company_id, ocr_raw, ocr_normalized,
                 best_match, confidence, edit_distance, iso_valid, reason,
                 latency_ms, candidates_json)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, (
                camera_id, self.branch_id, self.company_id,
                result.get("ocr_raw", ""), result.get("ocr_normalized", ""),
                result.get("best_match"), result.get("confidence", 0),
                result.get("edit_distance", 0), result.get("iso_valid", False),
                result.get("reason", ""), result.get("_latency_ms", 0), candidates_json
            ))
            conn.commit()
        finally:
            conn.close()

    def _mysql_get_audit_log(self, limit: int) -> List[Dict]:
        conn = self._get_mysql_conn()
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("""
                SELECT timestamp, ocr_raw, best_match, confidence,
                       edit_distance, iso_valid, reason, latency_ms, camera_id
                FROM ocr_match_log ORDER BY id DESC LIMIT %s
            """, (limit,))
            return cursor.fetchall()
        finally:
            conn.close()
