CREATE OR REPLACE VIEW workspace.matchlab_bi.dim_league
COMMENT 'One row per league.'
AS
SELECT * FROM VALUES
  ('E0',  'Premier League', 'England', 1),
  ('SP1', 'La Liga',        'Spain',   2),
  ('D1',  'Bundesliga',     'Germany', 3),
  ('I1',  'Serie A',        'Italy',   4),
  ('F1',  'Ligue 1',        'France',  5)
AS t(league_key, league_name, country, sort_order)
