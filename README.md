# Football Match Prediction: Europe's Top 5 Leagues

[![CI](https://github.com/miladse1/football-match-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/miladse1/football-match-prediction/actions/workflows/ci.yml)

End-to-end data pipeline and models that estimate **Home / Draw / Away** probabilities for the Premier League, La Liga, Bundesliga, Serie A, and Ligue 1, then serve them in a local dashboard with season forecasts.

Built with **Apache Airflow, PySpark, PostgreSQL, scikit-learn, XGBoost, and FastAPI**, with a [Databricks lakehouse version](#databricks-lakehouse-version) of the data pipeline, a [Power BI report](#power-bi-report) on top of it, and a benchmarked [AWS Lambda inference API](#serverless-inference-aws-lambda). Each league gets its own walk-forward model selection and an untouched holdout season. Pre-match probabilities are frozen once a result arrives.

![MatchLab dashboard overview: live 2026/27 Premier League probabilities, next fixtures and title race](docs/images/dashboard-overview.png)

## Results (untouched 2025/26 holdout)

Production model per league, scored once on a season never used for features, tuning, or model choice. Lower log loss is better.

| League | Production model | Matches | Log loss | Accuracy | Baseline: uniform log loss | Baseline: always home |
|---|---|---:|---:|---:|---:|---:|
| Premier League | Logistic regression | 375 | 1.029 | 50.7% | 1.099 | 42.4% |
| La Liga | XGBoost | 375 | 0.978 | 54.1% | 1.099 | 48.5% |
| Bundesliga | Logistic regression | 301 | 0.968 | 54.5% | 1.099 | 43.9% |
| Serie A | Logistic regression | 375 | 1.009 | 52.0% | 1.099 | 39.2% |
| Ligue 1 | Logistic regression | 301 | 1.018 | 48.8% | 1.099 | 45.8% |

Every league beats both baselines on the holdout. Draws remain the hard class: draw recall is 0.00–0.13 (see [Draw calibration](#draw-calibration)). Figures come from the pipeline run of 6 November 2026 (`data/processed/**/final_test_metrics.json`); the Bundesliga and Ligue 1 have 18 clubs (306 matches) rather than 20 (380), and matches involving a club with fewer than five prior matches are excluded from training and scoring.

**Model comparison across all five leagues.** A walk-forward experiment (`ensemble_experiment.py`) compared logistic regression, XGBoost, random forest, a Dixon–Coles Poisson model, and weighted probability ensembles. An LR + XGBoost + Poisson ensemble had the best mean walk-forward log loss in every league, but by only 0.004–0.011. The project's promotion rule requires at least a 0.010 walk-forward gain that the holdout confirms, so the simpler production models stay in four leagues; for Ligue 1 the experiment recommends switching, and that model has not been promoted yet.

## Problem

Most public football models either leak future information, report shuffled-row accuracy, or hide the Draw class. This project treats match prediction as a **time-series forecasting** problem:

- ingest official results and remaining fixtures
- store a replayable curated schema in PostgreSQL
- build features only from matches that already finished
- select a model with expanding-window walk-forward validation
- score an untouched later season once
- show live 2026/27 probabilities without rewriting history

## Architecture

```text
football-data.co.uk (results)
fixturedownload.com (upcoming kickoffs)
        │
        ▼
  Airflow DAG  →  PostgreSQL
        │              │
        ├─ ingest / load matches
        ├─ PySpark pre-match features
        ├─ walk-forward train / select
        └─ predict remaining fixtures
                       │
                       ▼
              dashboard (read-only)
```

Design notes: [docs/architecture.md](docs/architecture.md)

## Tech stack

Python, PostgreSQL, Apache Airflow 2.10, PySpark 3.5, pandas, scikit-learn, XGBoost, FastAPI, Docker Compose. Cloud: Databricks (Delta Lake, Unity Catalog, Jobs) and AWS (Lambda, API Gateway, ECR, CloudFormation). BI: Power BI Service (semantic model, DAX).

## Data sources

| Source | What it supplies |
|---|---|
| [football-data.co.uk](https://www.football-data.co.uk/data.php) | Season CSVs for the Premier League (`E0`), La Liga (`SP1`), Bundesliga (`D1`), Serie A (`I1`), and Ligue 1 (`F1`) from 2018/19 through the current season. Results only (`FTHG`, `FTAG`, `FTR`). |
| [fixturedownload.com](https://fixturedownload.com) | Remaining 2026/27 kickoffs. Scores in that feed are ignored; official results stay on football-data.co.uk. |

## Database and ETL

PostgreSQL holds `raw_match_payloads`, `competitions`, `seasons`, `teams`, `matches`, `match_features`, `training_rows`, `model_runs`, and `predictions`.

The DAG `football_match_pipeline` runs the same full path on a schedule **and** on demand (Airflow **Trigger**). After one `migrate_db` task, each league (`E0`, `SP1`, `D1`, `I1`, `F1`) runs the same eight stages in its own TaskGroup. Groups run one after another so Spark and training never overlap, and every write is scoped to its competition.

1. `migrate_db`
2. `ingest_raw` — download season CSVs
3. `ingest_fixtures` — remaining unplayed kickoffs
4. `load_core_tables` — upsert curated matches (results never lose to a blank fixture row)
5. `spark_features` — leakage-safe rolling form, H2H, Elo
6. `assemble_training_table` — chrono split, drop clubs with fewer than 5 prior matches
7. `train_evaluate` — walk-forward, then one production retrain
8. `predict_upcoming` — score `is_played = false` rows; skip updates once a match is played
9. `season_forecast` — Monte Carlo title/top-4/relegation outlook from frozen probabilities

Schedule: `0 6 * * 1,4` (Monday and Thursday 06:00 **America/New_York**). Catchup is off. At most one run at a time.

![Airflow grid view of football_match_pipeline: migrate_db followed by one TaskGroup per league](docs/images/airflow-dag-grid.png)

## Feature engineering

Feature version `v2-draw-aware`. Every value is computed from **earlier** matches only:

- last-five form (win rate, points, goal difference, goals scored/conceded)
- home-only / away-only splits
- head-to-head win and draw rates
- pre-match Elo and the absolute Elo gap
- last-five draw rates and closeness proxies (PPG and goal differentials)

A unit test plants a fake future result and asserts that earlier features do not change.

## Models tested (Premier League)

The sections from here to [Draw calibration](#draw-calibration) describe the original Premier League study. Every other league goes through the same walk-forward selection; its production model and holdout scores are in the [results table](#results-untouched-202526-holdout).

Walk-forward compared four classifiers on the same features:

| Model | Mean OOT log loss | Mean accuracy | Mean draw F1 |
|---|---:|---:|---:|
| **Logistic regression (unweighted)** | **0.973** | 0.542 | 0.000 |
| XGBoost | 0.977 | 0.549 | 0.006 |
| Logistic regression (class-weighted) | 0.993 | 0.504 | 0.209 |
| Random forest | 1.024 | 0.490 | 0.264 |

A **Dixon–Coles Poisson** goals model is also implemented and unit-tested as a separate baseline (it predicts 1X2 from a score matrix, not from the rolling-form table). It was not part of the production selection grid.

## Why unweighted logistic regression

Primary selection metric: **mean out-of-time log loss** across four walk-forward folds. Macro-F1 and draw F1 are diagnostics only.

Unweighted logistic regression had the lowest mean log loss (0.973; median 0.978). XGBoost was close but only won the last fold, which is why a single-season validation would have picked it. Class-weighted logistic regression and random forest predict more draws and lose on log loss.

## Walk-forward validation

Expanding window. The holdout season is **not** used for features, hyperparameters, class weights, thresholds, or model choice. The live season is scored only.

Season boundaries are derived from the current date by `src/football_pipeline/seasons.py`, so the whole window rolls forward on 1 August each year rather than being pinned to one set of seasons. As of the 2026/27 season the holdout is 2025/26 and the folds are:

| Fold | Train through | Validate on |
|---|---|---|
| 1 | 2020/21 | 2021/22 |
| 2 | 2021/22 | 2022/23 |
| 3 | 2022/23 | 2023/24 |
| 4 | 2023/24 | 2024/25 |

The winner is retrained on all permitted history through 2024/25, then scored once on 2025/26.

## Untouched holdout test (Premier League, 2025/26)

Production logistic regression, n = 375:

| Metric | Value |
|---|---|
| Accuracy | 50.7% |
| Log loss | 1.029 |
| Macro-F1 | 0.377 |
| Away P / R / F1 | 0.475 / 0.509 / 0.492 |
| Draw P / R / F1 | 0.000 / 0.000 / 0.000 |
| Home P / R / F1 | 0.522 / 0.830 / 0.641 |

Confusion matrix (rows = true away / draw / home): `[[58, 0, 56], [37, 0, 65], [27, 0, 132]]`. Mean predicted P(Draw) was 0.217; argmax never chose Draw.

## Draw calibration

Premier League, out-of-sample only (walk-forward folds + 2025/26 test, n = 1,875):

| Class | Mean predicted | Actual | Gap | Brier | Argmax share |
|---|---:|---:|---:|---:|---:|
| Draw | 20.8% | 23.7% | +3.0 pp | 0.182 | 0% |
| Away | 33.3% | 32.1% | −1.2 pp | 0.190 | 36% |
| Home | 46.0% | 44.2% | −1.8 pp | 0.213 | 64% |

Draw probabilities sit in the right neighborhood but are **mildly underpredicted**, not overpredicted. The bulk of matches (predicted Draw around 20–30%) is close; the reliability curve is a bit flat. Predicted Draw never leaves about 4–37%, so Home or Away is almost always the argmax even when P(Draw) is honest.

That is a known limitation of the production model, not a dashboard rounding choice.

## Dashboard

Read-only FastAPI app at [http://127.0.0.1:8500](http://127.0.0.1:8500) (loopback only). It does not train models.

A league switcher in the header moves every page between the five leagues.

| Page | Contents |
|---|---|
| Overview | Live 2026/27 snapshot, next fixtures, latest result, title race |
| Fixtures | Unplayed fixtures with frozen pre-match probabilities |
| Results | Completed 2026/27 matches vs those original probabilities |
| Forecast | Monte Carlo projected table: title, Champions League, Europe and relegation odds |
| Accuracy | Live accuracy, log loss, and per-outcome hit rates |
| Method | Walk-forward method, holdout metrics, draw limitation |

Fixtures and Results paginate (16 matches per page) and filter by team or date. Each match opens a detail page.

| Season forecast | Results vs pre-match probabilities |
|---|---|
| ![Season forecast page: Monte Carlo title, Champions League and relegation odds](docs/images/dashboard-forecast.png) | ![Results page: completed matches with the probabilities stored before kickoff](docs/images/dashboard-results.png) |

![Accuracy page: live hit rate, log loss and per-outcome recall](docs/images/dashboard-accuracy.png)

## Run locally

Copy `.env.example` to `.env`. Generate an Airflow Fernet key and fill the placeholders. Never commit `.env`.

```bash
python -c "import base64,os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())"
docker compose up -d postgres airflow-init airflow-webserver airflow-scheduler dashboard
```

Then:

- Dashboard: [http://127.0.0.1:8500](http://127.0.0.1:8500)
- Airflow: [http://127.0.0.1:8080](http://127.0.0.1:8080) (credentials from `.env`)

PostgreSQL is bound to `127.0.0.1:5432`. Airflow and the dashboard are loopback-only. Do not publish them on `0.0.0.0` without a reverse proxy and auth.

The first pipeline run needs an Airflow Trigger (see below). Spark feature jobs run in Docker; host Python does not need a local Spark install.

Unit tests (no Docker, no database, no Spark):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The Spark leakage tests and the PostgreSQL integration tests are skipped by
default because the host cannot start Spark. Opt in with:

```bash
# Spark window / leakage tests (needs Java 17)
docker compose run --rm -e RUN_SPARK_TESTS=1 --entrypoint "" spark \
  python -m pytest tests/test_spark_features.py

# Database integration tests (needs the postgres service up).
# Each test builds and drops its own throwaway database.
docker compose up -d postgres
RUN_DB_TESTS=1 pytest tests/test_db_integration.py
```

GitHub Actions runs all three tiers on every push and pull request: unit tests,
Spark plus PostgreSQL tests, and an Airflow DAG import check.

## Refresh data

In the Airflow UI, open `football_match_pipeline` and click **Trigger**. Leave the form unchanged:

- Competition `all` (all five leagues; set `E0`, `SP1`, `D1`, `I1`, or `F1` for a single-league run)
- Historical start year `2018`
- End season `auto`
- Local CSV path blank (only valid with a single competition)

That ingests 2018/19 through the current August–July season, rebuilds features, retrains with the same walk-forward procedure, scores remaining unplayed fixtures, and reruns the season forecast for each selected league. Matches that already have a result keep their original probabilities.

CLI equivalent (do not pass `--conf`):

```bash
docker compose exec airflow-scheduler airflow dags trigger football_match_pipeline
```

Reload the dashboard after the run succeeds. The same DAG also runs automatically at 06:00 America/New_York on Mondays and Thursdays (`0 6 * * 1,4`). Catchup is disabled, and `max_active_runs=1` skips a new run while one is already going.

Stop services: `docker compose stop`. Start the dashboard later with `docker compose up -d postgres dashboard`.

## Reliability

- **Season windows move on their own.** Training cutoffs, the holdout season, the walk-forward folds, the live season and the fixture-feed URL all come from `seasons.py` and shift on 1 August. Nothing needs editing each August.
- **Scored history cannot be deleted.** The loader refuses to drop a match that has been played or that already has a stored prediction, even if the upstream feed stops listing it. It logs a warning instead.
- **Data quality gates.** Incomplete seasons, missing results, implausible club counts, bad Elo values and invalid probabilities fail the relevant Airflow task instead of reaching model training.
- **Reproducible model artifacts.** Each artifact is named by its `model_runs` id, so an old run always points at the model it actually produced. `registry.py` is the single lookup for the current production model.
- **No duplicate runs.** A retrain whose inputs and scores are unchanged reuses its existing model run rather than inserting another one plus a full copy of the holdout predictions.

## Serverless inference (AWS Lambda)

The Premier League model is also exported for NumPy-only inference and served by three ARM64 AWS Lambda container functions (512, 1,024 and 2,048 MB) behind an IAM-authenticated API Gateway HTTP API, defined in CloudFormation. A reproducible benchmark compared the three memory sizes with the same image, payload and client, and verified every sample against CloudWatch logs.

| Memory | Warm latency p50 / p95 | Cold-start init p50 | Throughput at 8 req/s offered | Cost per 1,000 predictions |
|---|---:|---:|---:|---:|
| 512 MB | 45.3 / 58.7 ms | 255 ms | 8.00 req/s | $0.001215 |
| 1,024 MB | 45.1 / 58.6 ms | 262 ms | 8.00 req/s | $0.001237 |
| 2,048 MB | 44.9 / 58.4 ms | 263 ms | 8.00 req/s | $0.001265 |

- **Memory size did not change latency for this model.** Lambda runs a prediction in about 2 ms; most of the ~45 ms is the network and API Gateway. 512 MB was the cheapest configuration.
- **Every sample verified.** 750 warm, 2,700 throughput and 60 cold-start requests, with no errors or throttles. The results apply to this small model and workload; maximum Lambda throughput was not tested.
- **Secured and patched.** Only SigV4-signed requests are accepted. Base-image CVEs found by ECR scanning are patched in the Dockerfile, and the patched image rescanned with no findings.

The AWS deployment was removed after the benchmark; `serverless/cloud/deploy.sh all` recreates it. Details: [serverless/README.md](serverless/README.md) (model export and API), [serverless/BENCHMARK.md](serverless/BENCHMARK.md) (method, full results, charts, limitations), [serverless/DEPLOYMENT_PLAN.md](serverless/DEPLOYMENT_PLAN.md) (AWS setup, cost and teardown).

## Databricks lakehouse version

A small Databricks version of the data and feature stages, separate from the Airflow/PostgreSQL pipeline. It reuses the same cleaning (`normalize.py`) and PySpark feature code (`spark_features.py`).

```text
Unity Catalog Volume (45 season CSVs, five leagues)
  → bronze_matches        source values plus file and load time
  → silver_matches        typed, canonical club names, quality checks
  → gold_match_features   form, head-to-head and Elo per match
```

![Databricks job run: bronze, silver and gold tasks all succeeded on serverless compute](docs/images/databricks-job-run.png)

- **Delta tables in Unity Catalog** (`workspace.matchlab`), built by a three-task Databricks Job on serverless compute.
- **Quality checks stop the job.** Silver fails on unparseable rows, duplicates, rows in the wrong league's file, or a finished season with the wrong number of matches. Gold fails on missing rows or out-of-range Elo.
- **Checked against the main pipeline.** The run of 23 December 2026 wrote 14,990 matches to each table. All 13,786 rows in the main pipeline's exported training tables had matching Gold features.
- **Defined as code.** [`databricks/databricks.yml`](databricks/databricks.yml) is a Databricks bundle that creates the schema, Volume and Job.

![Unity Catalog: the matchlab schema with three tables and the raw Volume, showing sample rows of gold_match_features](docs/images/databricks-unity-catalog.png)

### Exploratory data profile

[`databricks/04_data_profile.py`](databricks/04_data_profile.py) is a read-only PySpark notebook that profiles the Silver and Gold tables, overall and per league. It is run by hand: it writes no tables, is not a task in the `matchlab_medallion` job, and leaves both pipelines unchanged.

It covers missing values, duplicates, numeric ranges and summary statistics, match outcomes and goals per match. The run of 24 December 2026 on Free Edition serverless compute profiled 14,990 matches in each table and produced seven result tables:

- **No duplicates** in either table, by full row, match key, or home team and date.
- **Kickoff time is 12.2% missing in Silver**, all of it from 2018/19, whose source files have no time column.
- **Gaps in Gold are expected.** Head-to-head features are 13.4% missing and recent-form features about 1% or less, because a pairing or club has no earlier matches yet.
- **Leagues differ.** The Bundesliga averages the most goals per match (3.18) and La Liga the fewest (2.59); draws range from 23.4% (Premier League) to 27.0% (La Liga).

| Missing values | Results and goals by league |
|---|---|
| ![Data profile notebook: percentage of missing values per Silver column and league](docs/images/databricks-profile-missing.png) | ![Data profile notebook: matches, home, draw and away percentages and average goals per league](docs/images/databricks-profile-results.png) |

### Scope and setup

This version covers played matches only; training and predictions stay in the main pipeline. Elo runs on the driver because each rating depends on the previous match.

To run it on [Databricks Free Edition](https://www.databricks.com/learn/free-edition), with the Databricks CLI logged in and the season CSVs in `data/raw/`:

```bash
cd databricks
databricks bundle deploy
for f in ../data/raw/*.csv; do databricks fs cp "$f" dbfs:/Volumes/workspace/matchlab/raw/ --overwrite; done
databricks bundle run matchlab_medallion
```

## Power BI report

A two-page report on the Databricks tables, built entirely in the browser with Power BI Service, not Power BI Desktop. It is separate from the FastAPI dashboard and shows match history and team performance, not model predictions.

| League overview | Team analysis |
|---|---|
| ![Power BI league overview: goals per match, home, draw and away shares and home advantage by league and season](powerbi/screenshots/league-overview.png) | ![Power BI team analysis: Arsenal in 2025/26 with KPI cards, league table, Elo history and points per game](powerbi/screenshots/team-analysis.png) |

```text
matchlab Silver and Gold tables
  → matchlab_bi views      star schema: one fact, four dimensions
  → Power BI Import model  relationships, date table, DAX measures
  → two-page report        season, league and team slicers
```

![Power BI semantic model: Team, Date, League and Season dimensions linked one-to-many to the Team Match fact table, plus the hidden Team Fallback calculation group](powerbi/screenshots/semantic-model.png)

- **Star schema in SQL.** The fact view has one row per team per match (29,980 rows from 14,990 matches), linked to date, league, season and team dimensions.
- **26 DAX KPI measures**, including year-over-year change, league rank, last-five form and Elo.
- **Checked against independent SQL.** All 26 measures match separate Databricks queries: 23,804 values across every league and team season, with no differences.
- **Stale team selections handled.** If the selected team did not play in the chosen league or season, a calculation group switches the cards to league totals and a note on the page says so.
- **Manual refresh.** Nothing is scheduled: run the Databricks job, then refresh the model in Power BI.

SQL views, model definition, theme, validation queries and setup steps: [powerbi/README.md](powerbi/README.md).

## Limitations

- Five leagues only (football-data.co.uk codes `E0`, `SP1`, `D1`, `I1`, `F1`); no cups or European competitions
- No expected goals, injuries, or lineups
- The production models rarely make Draw the highest-probability class (holdout draw recall 0.00–0.13)
- Premier League draw probabilities are slightly too low on average (~3 pp on pooled OOS)
- Live 2026/27 accuracy is a small sample until more matches finish
- Local-only; not a public betting product

## Future work

- Expected goals (xG) and shot quality
- Player availability / injuries
- Decide whether to promote the LR + XGBoost + Poisson ensemble for Ligue 1, where the walk-forward experiment favours it
- Recalibration or a Draw-specific head only if it improves out-of-time log loss
