CREATE OR REPLACE VIEW workspace.matchlab_bi.dim_date
COMMENT 'One row per calendar day, July 1 of the first season to June 30 of the last. No gaps.'
AS
SELECT
  d AS date,
  year(d) AS year,
  month(d) AS month_number,
  date_format(d, 'MMM') AS month_name,
  date_format(d, 'yyyy-MM') AS year_month,
  -- Football seasons start in July, so July sorts first.
  (month(d) + 5) % 12 + 1 AS season_month_number
FROM (
  SELECT explode(sequence(
    make_date(min(season_start_year), 7, 1),
    make_date(max(season_start_year) + 1, 6, 30)
  )) AS d
  FROM workspace.matchlab.silver_matches
)
