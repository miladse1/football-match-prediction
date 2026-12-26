-- Independent check for the DAX measures, one row per league and season.
-- Reads Silver and Gold directly, not the matchlab_bi views.
WITH m AS (
  SELECT s.competition, s.season_start_year AS season, s.match_date,
         s.home_goals AS hg, s.away_goals AS ag, g.home_elo, g.away_elo
  FROM workspace.matchlab.silver_matches AS s JOIN workspace.matchlab.gold_match_features AS g USING (match_id)
  WHERE s.is_played
),
season_span AS (
  SELECT competition, season, min(match_date) AS first_day, max(match_date) AS last_day FROM m GROUP BY ALL
),
last_year AS (
  -- Same calendar dates one year earlier
  SELECT s.competition, s.season,
         avg(CAST(m.hg + m.ag AS DOUBLE)) AS goals_per_match_ly,
         avg(CASE WHEN m.hg = m.ag THEN 1D ELSE 1.5D END) AS points_per_game_ly
  FROM season_span AS s
  JOIN m ON m.competition = s.competition
   AND m.match_date BETWEEN add_months(s.first_day, -12) AND add_months(s.last_day, -12)
  GROUP BY ALL
),
elo AS (
  -- Each team's rating before its last match, averaged over the league
  SELECT competition, season, avg(last_elo) AS elo, max(top_elo) AS peak_elo
  FROM (
    SELECT competition, season, team, max_by(elo, match_date) AS last_elo, max(elo) AS top_elo
    FROM (
      SELECT s.competition, s.season_start_year AS season, s.match_date,
             explode(map(s.home_team, g.home_elo, s.away_team, g.away_elo)) AS (team, elo)
      FROM workspace.matchlab.silver_matches AS s JOIN workspace.matchlab.gold_match_features AS g USING (match_id)
      WHERE s.is_played
    ) GROUP BY ALL
  ) GROUP BY ALL
),
kpi AS (
  SELECT competition, season,
         count(*) AS matches,
         2 * count(*) AS team_matches,
         sum(hg + ag) AS goals_for,
         sum(hg + ag) AS goals_against,
         0 AS goal_difference,
         sum(hg + ag) / count(*) AS goals_per_match,
         (count_if(ag = 0) + count_if(hg = 0)) / (2 * count(*)) AS clean_sheet_pct,
         count_if(hg <> ag) AS wins,
         2 * count_if(hg = ag) AS draws,
         count_if(hg <> ag) AS losses,
         3 * count_if(hg <> ag) + 2 * count_if(hg = ag) AS points,
         (3 * count_if(hg <> ag) + 2 * count_if(hg = ag)) / (2 * count(*)) AS points_per_game,
         count_if(hg <> ag) / (2 * count(*)) AS win_pct,
         count_if(hg > ag) / count(*) AS home_win_pct,
         count_if(hg = ag) / count(*) AS draw_pct,
         count_if(ag > hg) / count(*) AS away_win_pct,
         3 * (count_if(hg > ag) - count_if(ag > hg)) / count(*) AS home_advantage,
         CAST(max(match_date) AS DATE) AS data_through
  FROM m GROUP BY ALL
)
SELECT k.*, e.elo, e.peak_elo,
       l.points_per_game_ly, k.points_per_game - l.points_per_game_ly AS points_per_game_change,
       l.goals_per_match_ly, k.goals_per_match - l.goals_per_match_ly AS goals_per_match_change
FROM kpi AS k JOIN elo AS e USING (competition, season) LEFT JOIN last_year AS l USING (competition, season)
ORDER BY k.competition, k.season
