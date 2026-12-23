# Databricks notebook source
# MAGIC %md
# MAGIC # Silver: typed, cleaned matches with data-quality checks
# MAGIC Cleaning is the project's own `normalize.transform_payload` (dates, goals, club names, result check), run as a UDF.

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

from pyspark import cloudpickle
from pyspark.sql import functions as F

from football_pipeline import normalize
from football_pipeline.competitions import SUPPORTED_CODES, get

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "matchlab")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")

# Ship the module's code inside the UDF: the executors cannot import from the workspace folder.
cloudpickle.register_pickle_by_value(normalize)

# COMMAND ----------


@F.udf(
    "match_date date, kickoff_time string, home_team string, away_team string, "
    "home_goals int, away_goals int, result string, is_played boolean, error string"
)
def clean(row):
    try:
        m = normalize.transform_payload(row.asDict())
    except normalize.TransformError as exc:
        return (None, None, None, None, None, None, None, None, str(exc))
    kickoff = m.kickoff_time.strftime("%H:%M:%S") if m.kickoff_time else ""
    return (
        m.match_date, kickoff, m.home_canonical_name, m.away_canonical_name,
        m.home_goals, m.away_goals, m.result, m.is_played, None,
    )


source_columns = ["Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
competition_ids = F.create_map(*[F.lit(v) for i, code in enumerate(SUPPORTED_CODES, 1) for v in (code, i)])

silver = (
    spark.table(f"{catalog}.{schema}.bronze_matches")
    .where(F.coalesce("Date", "HomeTeam", "AwayTeam").isNotNull())  # blank trailing CSV lines
    .withColumn("m", clean(F.struct(*source_columns)))
    .select("competition", "season_start_year", "Div", "m.*", "source_file")
    # Hash keys are the same on every run, so no database sequence is needed.
    .withColumn("match_id", F.xxhash64("competition", "season_start_year", "home_team", "away_team"))
    .withColumn("competition_id", F.element_at(competition_ids, F.col("competition")).cast("long"))
    .withColumn("home_team_id", F.xxhash64("competition", "home_team"))
    .withColumn("away_team_id", F.xxhash64("competition", "away_team"))
)

table = f"{catalog}.{schema}.silver_matches"
silver.write.format("delta").mode("overwrite").option("overwriteSchema", True).saveAsTable(table)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data-quality checks
# MAGIC A failed check raises, which fails this task, so the job never builds Gold from bad data.

# COMMAND ----------

silver = spark.table(table)
problems = []

rejected = silver.where("error IS NOT NULL")
if rejected.count():
    problems.append(f"unparseable rows, e.g. {[r.error for r in rejected.limit(3).collect()]}")

wrong_league = silver.where("Div IS DISTINCT FROM competition").count()
if wrong_league:
    problems.append(f"{wrong_league} rows are in the wrong league's file")

duplicates = silver.groupBy("match_id").count().where("count > 1").count()
if duplicates:
    problems.append(f"{duplicates} duplicate matches")

# Every finished season must have exactly the number of matches in the project's league catalog.
seasons = silver.groupBy("competition", "season_start_year").count().orderBy("competition", "season_start_year").collect()
live_season = max(s.season_start_year for s in seasons)
for s in seasons:
    expected = get(s.competition).expected_matches(s.season_start_year)
    if s["count"] > expected or (s.season_start_year < live_season and s["count"] != expected):
        problems.append(f"{s.competition} {s.season_start_year}: {s['count']} matches, expected {expected}")

if problems:
    raise ValueError("Silver data-quality checks failed: " + "; ".join(problems))
print(f"{table}: {silver.count()} rows, all data-quality checks passed")
display(silver.groupBy("competition").agg(F.count("*").alias("matches"), F.max("match_date").alias("latest")))
