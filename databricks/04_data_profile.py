# Databricks notebook source
# MAGIC %md
# MAGIC # Data profile: Silver and Gold
# MAGIC Read-only: this notebook writes no tables and is not a task in the `matchlab_medallion` job. Run it by hand.
# MAGIC The pass/fail checks stay in `02_silver` and `03_gold`; this shows what the data looks like, per league.

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

from football_pipeline.competitions import COMPETITIONS

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "matchlab")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")

ALL = "All leagues"
LEAGUES = [c.name for c in COMPETITIONS.values()]
league_names = F.create_map(*[F.lit(v) for c in COMPETITIONS.values() for v in (c.code, c.name)])


def read(name):
    """Read a table with a league name, and every row repeated under "All leagues" for the totals."""
    df = spark.table(f"{catalog}.{schema}.{name}")
    df = df.withColumn("league", F.coalesce(F.element_at(league_names, F.col("competition")), F.lit("Unknown")))
    return df.unionByName(df.withColumn("league", F.lit(ALL)))


silver, gold = read("silver_matches"), read("gold_match_features")

# COMMAND ----------


def missing_values(df):
    """Percentage of missing values per column and league. Blank strings and NaN count as missing."""
    columns = [c for c in df.columns if c != "league"]
    values = df.select("league", *[F.col(c).cast("string").alias(c) for c in columns])
    is_missing = F.col("value").isNull() | F.trim("value").isin("", "NaN")
    return (
        values.unpivot("league", columns, "column", "value")
        .groupBy("column")
        .pivot("league", [ALL, *LEAGUES])
        .agg(F.round(100 * F.avg(is_missing.cast("int")), 2))
        .orderBy(F.desc(ALL), "column")
    )


def numeric_summary(df):
    """Range and summary statistics per numeric column and league. Id columns are hashes, so they are skipped."""
    columns = [f.name for f in df.schema if isinstance(f.dataType, NumericType) and not f.name.endswith("_id")]
    values = df.select("league", *[F.col(c).cast("double").alias(c) for c in columns])
    stats = {
        "min": F.min("value"),
        "p25": F.expr("percentile(value, 0.25)"),
        "median": F.expr("percentile(value, 0.5)"),
        "mean": F.avg("value"),
        "p75": F.expr("percentile(value, 0.75)"),
        "max": F.max("value"),
        "stddev": F.stddev("value"),
    }
    return (
        values.unpivot("league", columns, "column", "value")
        .groupBy("column", "league")
        .agg(F.count("value").alias("non_null"), *[F.round(s, 3).alias(name) for name, s in stats.items()])
        .orderBy("column", F.col("league") != ALL, "league")
    )


def duplicate_rows(df, table):
    """Rows beyond the first for each key, per league."""
    keys = {
        "entire row": [c for c in df.columns if c != "league"],
        "match_id (league, season, home, away)": ["match_id"],
        "same home team and date": ["competition", "match_date", "home_team"],
    }
    parts = [
        df.groupBy("league", *key).count().groupBy("league")
        .agg(F.sum("count").alias("rows"), F.sum(F.col("count") - 1).alias("duplicate_rows"))
        .select(F.lit(table).alias("table"), F.lit(label).alias("key"), "league", "rows", "duplicate_rows")
        for label, key in keys.items()
    ]
    return parts[0].unionByName(parts[1]).unionByName(parts[2])


# COMMAND ----------

# MAGIC %md
# MAGIC ## Duplicates
# MAGIC Sorted with the most duplicates first, so all zeros at the top means none anywhere.

# COMMAND ----------

display(
    duplicate_rows(silver, "silver_matches")
    .unionByName(duplicate_rows(gold, "gold_match_features"))
    .orderBy(F.desc("duplicate_rows"), F.desc("table"), "key", F.col("league") != ALL, "league")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Missing values (%)
# MAGIC Most incomplete columns first. Some gaps are expected:
# MAGIC - Silver `error` is empty for every row that parsed, so 100% is the good result.
# MAGIC - Silver `kickoff_time` is blank for 2018/19, whose files have no `Time` column.
# MAGIC - Gold form and head-to-head features have no value until a club or pairing has earlier matches.

# COMMAND ----------

display(missing_values(silver))

# COMMAND ----------

display(missing_values(gold))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Numerical ranges and summary statistics
# MAGIC Filter on `league` or `column` in the results table to compare.

# COMMAND ----------

display(numeric_summary(silver))

# COMMAND ----------

display(numeric_summary(gold))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results and goals by league

# COMMAND ----------

played = silver.where("is_played").withColumn("total_goals", F.col("home_goals") + F.col("away_goals"))


def share(condition):
    return F.round(100 * F.avg(F.expr(condition).cast("int")), 1)


display(
    played.groupBy("league")
    .agg(
        F.count("*").alias("matches"),
        F.min("match_date").alias("first_match"),
        F.max("match_date").alias("last_match"),
        share("home_goals > away_goals").alias("home_win_pct"),
        share("home_goals = away_goals").alias("draw_pct"),
        share("home_goals < away_goals").alias("away_win_pct"),
        F.round(F.avg("home_goals"), 2).alias("avg_home_goals"),
        F.round(F.avg("away_goals"), 2).alias("avg_away_goals"),
        F.round(F.avg("total_goals"), 2).alias("avg_total_goals"),
    )
    .orderBy(F.col("league") != ALL, "league")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Total goals per match (% of the league's matches)

# COMMAND ----------

matches = played.groupBy("league").agg(F.count("*").alias("matches"))
display(
    played.groupBy("league", "total_goals").count()
    .join(matches, "league")
    .groupBy("total_goals")
    .pivot("league", [ALL, *LEAGUES])
    .agg(F.round(100 * F.first(F.col("count") / F.col("matches")), 2))
    .na.fill(0)
    .orderBy("total_goals")
)
