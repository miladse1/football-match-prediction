CREATE OR REPLACE VIEW workspace.matchlab_bi.dim_season
COMMENT 'One row per season. is_current marks the season still being played.'
AS
SELECT
  season_start_year AS season_key,
  concat(season_start_year, '/', lpad((season_start_year + 1) % 100, 2, '0')) AS season_name,
  season_start_year = max(season_start_year) OVER () AS is_current
FROM (SELECT DISTINCT season_start_year FROM workspace.matchlab.silver_matches)
