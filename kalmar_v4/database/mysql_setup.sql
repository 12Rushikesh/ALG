-- ═══════════════════════════════════════════════════════════════
--  database/mysql_setup.sql  v4.0
--  Run ONCE on your MySQL server to create the required tables.
--
--  Usage:
--    mysql -u root -p < database/mysql_setup.sql
-- ═══════════════════════════════════════════════════════════════

CREATE DATABASE IF NOT EXISTS aigatein
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE aigatein;

-- ── Container inventory ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS aigatein (
    id            INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    container_no  VARCHAR(11)  NOT NULL,
    branch_id     VARCHAR(20)  NOT NULL,
    company_id    VARCHAR(20)  NOT NULL,
    gate_in_date  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    gate_out_date DATETIME     NULL,      -- NULL = still in yard
    notes         TEXT         NULL,

    INDEX idx_inventory (branch_id, company_id, gate_out_date),
    INDEX idx_container  (container_no)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── OCR match audit log ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ocr_match_log (
    id              INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    timestamp       DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
    camera_id       VARCHAR(50)   NOT NULL,
    branch_id       VARCHAR(20)   NOT NULL,
    company_id      VARCHAR(20)   NOT NULL,
    ocr_raw         VARCHAR(50)   NOT NULL,
    ocr_normalized  VARCHAR(50)   NOT NULL,
    best_match      VARCHAR(11)   NULL,        -- NULL if no match found
    confidence      DECIMAL(5,2)  NOT NULL DEFAULT 0,
    pos_match_count TINYINT       NOT NULL DEFAULT 0,
    edit_distance   TINYINT       NOT NULL DEFAULT 0,
    iso_valid       BOOLEAN       NOT NULL DEFAULT FALSE,
    reason          VARCHAR(50)   NOT NULL DEFAULT '',
    latency_ms      DECIMAL(8,3)  NOT NULL DEFAULT 0,
    candidates_json TEXT          NULL,

    INDEX idx_ts     (timestamp),
    INDEX idx_branch (branch_id, company_id),
    INDEX idx_match  (best_match)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

SELECT 'MySQL setup v4.0 complete.' AS status;
