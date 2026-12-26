CREATE OR REPLACE VIEW workspace.matchlab_bi.dim_team
COMMENT 'One row per club. Keys are strings: 19-digit hash IDs can lose precision in BI tools.'
AS
SELECT DISTINCT
  CAST(home_team_id AS STRING) AS team_key,
  home_team AS team_name
FROM workspace.matchlab.silver_matches
