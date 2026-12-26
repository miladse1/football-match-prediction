# MatchLab in Power BI

A two-page report on the MatchLab match data in Databricks, built in the browser with Power BI Service
(not Power BI Desktop). It only reads the Silver and Gold tables, through views in its own schema, and
is separate from the pipeline and the web dashboard.

| League overview | Team analysis |
|---|---|
| ![League overview page](screenshots/league-overview.png) | ![Team analysis page](screenshots/team-analysis.png) |

## How it fits together

`matchlab` Silver and Gold tables → views in `workspace.matchlab_bi` → Power BI Import model → report

![Semantic model](screenshots/semantic-model.png)

The fact table has two rows per match, one for each team, so every team measure is a simple filter.
Dates, leagues, seasons and teams are separate dimensions with one-to-many relationships.

| Folder | Contents |
|---|---|
| `sql/` | Star schema views |
| `model/matchlab.tmdl` | Tables, relationships, marked date table, 26 KPI measures, a page note and a calculation group |
| `theme/matchlab.json` | Report theme |
| `validation/` | DAX and independent SQL for the same KPIs, and a script that compares them |

The report pages exist only in Power BI Service; this folder holds everything else.

## When the team does not match the league

A Power BI slicer keeps its team when the league or season changes, which would leave the cards blank.
The hidden `Team Fallback` calculation group shows league totals instead, and the `Team Note` measure
under the page title says so. The Elo chart has no fallback, because a league-wide Elo line means
little; it stays empty until a team from that league is picked.

## Set up

1. Create the views: `powerbi/deploy_views.sh <databricks-profile>`
2. In Power BI Service, create a semantic model from the Azure Databricks connector (Import, OAuth).
3. In TMDL view, replace `<DATABRICKS_HOST>` and `<WAREHOUSE_HTTP_PATH>` in `model/matchlab.tmdl` with
   your SQL warehouse's details, apply the script, then refresh the data.
4. In a report, import the theme from **Design > Import theme**.
5. For the fallback, add `Team Fallback` as a visual-level filter on the team cards and the points per
   game chart, and select its only item. The table is hidden, so unhide it while you do this.

## Refresh

Refreshes are manual; there is no schedule. Run the Databricks job first, then refresh the semantic model. A Power BI refresh alone only re-reads
what is already in Databricks.

## Check the numbers

Run the two queries in `validation/dax_kpis.dax` in DAX query view and the two SQL files in Databricks,
save the results outside the repository, then run `python validation/compare.py dax.tsv sql.csv 2`
(3 for the team file).

Last check, 26 December 2026: all 26 KPI measures matched, 23,804 values with no differences (1,080 by
league and season, 22,724 by team and season).

## Limits

- Elo is calculated within each league, so ratings are not comparable between leagues.
- Rank uses points, goal difference, then goals scored. It ignores head-to-head rules and points
  deductions, so it can differ from an official table.
- "vs last year" compares the same calendar dates one year earlier and needs a single season selected.
- Model predictions are not included.
