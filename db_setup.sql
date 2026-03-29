-- ============================================================
-- Smart Career Guidance System — MySQL Schema
-- Run this script once to set up the database.
-- Usage: mysql -u root -p < db_setup.sql
-- ============================================================

CREATE DATABASE IF NOT EXISTS smart_career_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE smart_career_db;

-- Stores every prediction made through the web app or API
CREATE TABLE IF NOT EXISTS predictions (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    predicted_at    DATETIME     NOT NULL,
    input_features  JSON         NOT NULL,   -- the 19 numeric scores as key-value pairs
    top_career      VARCHAR(100) NOT NULL,   -- first-ranked career label
    top_confidence  FLOAT        NOT NULL,   -- confidence % of top career
    all_results     JSON         NOT NULL    -- full top-3 list with career, confidence, description
);

-- Optional: index for date-range queries
CREATE INDEX idx_predicted_at ON predictions (predicted_at);
