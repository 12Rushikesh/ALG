-- ============================================================
-- Kalmar Container Intelligence — MySQL Setup Script
-- Run this on your MySQL server ONCE to set up the audit table
-- ============================================================
-- Usage: mysql -u root -p aigatein < database/mysql_setup.sql
-- ============================================================

USE aigatein;

-- ─────────────────────────────────────────────────────────────
-- OCR Match Audit Log table
-- (aigatein table already exists in your system)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ocr_match_log (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP,
    camera_id       VARCHAR(50),
    branch_id       VARCHAR(20),
    company_id      VARCHAR(20),
    ocr_raw         VARCHAR(50),
    ocr_normalized  VARCHAR(50),
    best_match      VARCHAR(11),
    confidence      DECIMAL(5,2),
    edit_distance   TINYINT,
    iso_valid       BOOLEAN,
    reason          VARCHAR(30),
    latency_ms      DECIMAL(8,2),
    candidates_json TEXT,

    INDEX idx_timestamp  (timestamp),
    INDEX idx_best_match (best_match),
    INDEX idx_reason     (reason),
    INDEX idx_branch     (branch_id, company_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;


-- ─────────────────────────────────────────────────────────────
-- Verify aigatein table has required columns
-- (Run this to check — it won't modify your table)
-- ─────────────────────────────────────────────────────────────
-- SELECT COLUMN_NAME, DATA_TYPE
-- FROM INFORMATION_SCHEMA.COLUMNS
-- WHERE TABLE_SCHEMA = 'aigatein' AND TABLE_NAME = 'aigatein'
-- ORDER BY ORDINAL_POSITION;


-- ─────────────────────────────────────────────────────────────
-- Query the engine uses to load inventory:
-- ─────────────────────────────────────────────────────────────
-- SELECT container_no
-- FROM aigatein
-- WHERE branch_id  = 'BRANCH01'
--   AND company_id = 'COMP01'
--   AND gate_out_date IS NULL;


-- ─────────────────────────────────────────────────────────────
-- Optional: Grant read access to app user
-- ─────────────────────────────────────────────────────────────
-- CREATE USER IF NOT EXISTS 'kalmar_app'@'localhost' IDENTIFIED BY 'your_password';
-- GRANT SELECT ON aigatein.aigatein      TO 'kalmar_app'@'localhost';
-- GRANT INSERT ON aigatein.ocr_match_log TO 'kalmar_app'@'localhost';
-- FLUSH PRIVILEGES;
