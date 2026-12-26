-- Independent check for the DAX measures, one row per team and season.
-- Reads Silver and Gold directly, not the matchlab_bi views.
WITH t AS (
  SELECT m.competition, m.season_start_year AS season, m.home_team AS team, m.match_date, true AS home,
         m.home_goals AS gf, m.away_goals AS ga, g.home_elo AS elo
  FROM workspace.matchlab.silver_matches AS m JOIN workspace.matchlab.gold_match_features AS g USING (match_id)
  WHERE m.is_played
  UNION ALL
  SELECT m.competition, m.season_start_year, m.away_team, m.match_date, false, m.away_goals, m.home_goals, g.away_elo
  FROM workspace.matchlab.silver_matches AS m JOIN workspace.matchlab.gold_match_features AS g USING (match_id)
  WHERE m.is_played
),
span AS (
  SELECT competition, season, team, min(match_date) AS first_day, max(match_date) AS last_day FROM t GROUP BY ALL
),
last_year AS (
  -- Same calendar dates one year earlier. Missing when the team was not in the league.
  SELECT s.competition, s.season, s.team,
         avg(CASE WHEN t.gf > t.ga THEN 3D WHEN t.gf = t.ga THEN 1D ELSE 0D END) AS points_per_game_ly,
         avg(CAST(t.gf + t.ga AS DOUBLE)) AS goals_per_match_ly
  FROM span AS s
  JOIN t ON t.competition = s.competition AND t.team = s.team
   AND t.match_date BETWEEN add_months(s.first_day, -12) AND add_months(s.last_day, -12)
  GROUP BY ALL
),
kpi AS (
  SELECT competition, season, team,
         count(*) AS matches,
         count(*) AS team_matches,
         sum(gf) AS goals_for, sum(ga) AS goals_against, sum(gf - ga) AS goal_difference,
         sum(gf + ga) / count(*) AS goals_per_match,
         count_if(ga = 0) / count(*) AS clean_sheet_pct,
         count_if(gf > ga) AS wins, count_if(gf = ga) AS draws, count_if(gf < ga) AS losses,
         3 * count_if(gf > ga) + count_if(gf = ga) AS points,
         (3 * count_if(gf > ga) + count_if(gf = ga)) / count(*) AS points_per_game,
         count_if(gf > ga) / count(*) AS win_pct,
         count_if(home AND gf > ga) / count_if(home) AS home_win_pct,
         count_if(gf = ga) / count(*) AS draw_pct,
         count_if(NOT home AND gf > ga) / count_if(NOT home) AS away_win_pct,
         (3 * count_if(home AND gf > ga) + count_if(home AND gf = ga)) / count_if(home)
           - (3 * count_if(NOT home AND gf > ga) + count_if(NOT home AND gf = ga)) / count_if(NOT home) AS home_advantage,
         CAST(max(match_date) AS DATE) AS data_through,
         max_by(elo, match_date) AS elo, max(elo) AS peak_elo,
         array_join(transform(slice(array_sort(collect_list(struct(match_date,
           CASE WHEN gf > ga THEN 'W' WHEN gf = ga THEN 'D' ELSE 'L' END AS r))), -5, 5), x -> x.r), ' ') AS form
  FROM t GROUP BY ALL
)
SELECT k.*,
       rank() OVER (PARTITION BY competition, season
                    ORDER BY points DESC, goal_difference DESC, goals_for DESC) AS table_rank,
       l.points_per_game_ly, k.points_per_game - l.points_per_game_ly AS points_per_game_change,
       l.goals_per_match_ly, k.goals_per_match - l.goals_per_match_ly AS goals_per_match_change
FROM kpi AS k LEFT JOIN last_year AS l USING (competition, season, team)
ORDER BY competition, season, table_rank
