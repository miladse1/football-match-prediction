# Databricks notebook source
# MAGIC %md
# MAGIC # Gold: one row of pre-match features per match
# MAGIC Calls the existing `spark_features.build_feature_frame` unchanged: last-five form, head-to-head and Elo.
# MAGIC Every feature uses earlier matches only.

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

from football_pipeline.spark_features import MATCH_ROW_SCHEMA, build_feature_frame

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "matchlab")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")

# COMMAND ----------

silver = spark.table(f"{catalog}.{schema}.silver_matches")

# build_feature_frame takes a list of rows because Elo is sequential and runs on the driver.
# That is fine at this size (about 15,000 matches); the windows and joins still run in Spark.
rows = [r.asDict() for r in silver.select(*MATCH_ROW_SCHEMA.fieldNames()).collect()]
features = build_feature_frame(spark, rows)

match_info = silver.select(
    "match_id", "competition", "season_start_year", "match_date", "home_team", "away_team",
    "result",  # the label, not a feature
)
table = f"{catalog}.{schema}.gold_match_features"
(
    match_info.join(features, "match_id")
    .write.format("delta").mode("overwrite").option("overwriteSchema", True).saveAsTable(table)
)

# COMMAND ----------

gold = spark.table(table)
n_gold, n_silver = gold.count(), silver.count()
# Same limits as the production gate in football_pipeline/quality.py (check_features).
bad = gold.where(
    "home_elo IS NULL OR away_elo IS NULL"
    " OR home_elo NOT BETWEEN 1000 AND 2200 OR away_elo NOT BETWEEN 1000 AND 2200"
    " OR home_prior_n NOT BETWEEN 0 AND 5 OR away_prior_n NOT BETWEEN 0 AND 5"
).count()
if n_gold != n_silver or bad:
    raise ValueError(f"Gold checks failed: {n_gold} feature rows for {n_silver} matches, {bad} out of range")

print(f"{table}: {n_gold} rows, all checks passed")
display(gold.orderBy("match_date", ascending=False).limit(20))
