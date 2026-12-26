CREATE OR REPLACE VIEW workspace.matchlab_bi.fact_team_match
COMMENT 'Two rows per played match, one from each team''s side. pre_match_elo is the rating before kickoff.'
AS
WITH played AS (
  SELECT
    m.match_id, m.match_date, m.competition, m.season_start_year,
    m.home_team_id, m.away_team_id, m.home_goals, m.away_goals,
    g.home_elo, g.away_elo
  FROM workspace.matchlab.silver_matches AS m
  JOIN workspace.matchlab.gold_match_features AS g ON g.match_id = m.match_id
  WHERE m.is_played
),
sides AS (
  SELECT match_id, match_date, competition, season_start_year,
         home_team_id AS team_id, away_team_id AS opponent_id, 'Home' AS venue,
         home_goals AS goals_for, away_goals AS goals_against, home_elo AS pre_match_elo
  FROM played
  UNION ALL
  SELECT match_id, match_date, competition, season_start_year,
         away_team_id, home_team_id, 'Away',
         away_goals, home_goals, away_elo
  FROM played
)
SELECT
  CAST(match_id AS STRING) AS match_key,
  match_date,
  competition AS league_key,
  season_start_year AS season_key,
  CAST(team_id AS STRING) AS team_key,
  CAST(opponent_id AS STRING) AS opponent_key,
  venue,
  goals_for,
  goals_against,
  CASE WHEN goals_for > goals_against THEN 'Win'
       WHEN goals_for = goals_against THEN 'Draw' ELSE 'Loss' END AS outcome,
  CASE WHEN goals_for > goals_against THEN 3
       WHEN goals_for = goals_against THEN 1 ELSE 0 END AS points,
  pre_match_elo
FROM sides
