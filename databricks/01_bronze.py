# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze: season CSVs to Delta
# MAGIC Values stay as the source strings. Only the result columns the project uses are kept (no betting odds).

# COMMAND ----------

import os
import sys
from functools import reduce

sys.path.insert(0, os.path.abspath("../src"))

from pyspark.sql import functions as F

from football_pipeline.competitions import SUPPORTED_CODES
from football_pipeline.football_data import REQUIRED_COLUMNS
from football_pipeline.validation import assert_header

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "matchlab")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
volume = f"/Volumes/{catalog}/{schema}/raw"

# COMMAND ----------


def read_season(filename):
    """Read one season file, e.g. E0_2023-2024.csv.

    Files are read one at a time because their columns differ by season (2018/19 has no Time).
    Reading the folder in one go would match columns by position and shift the values.
    """
    code, season = filename.removesuffix(".csv").split("_")
    raw = spark.read.option("header", True).csv(f"{volume}/{filename}")
    assert_header(raw.columns)
    time = F.col("Time") if "Time" in raw.columns else F.lit(None).cast("string")
    return raw.select(
        *REQUIRED_COLUMNS,
        time.alias("Time"),
        F.lit(code).alias("competition"),
        F.lit(int(season[:4])).alias("season_start_year"),
        F.lit(filename).alias("source_file"),
        F.current_timestamp().alias("ingested_at"),
    )


files = sorted(name for name in os.listdir(volume) if name.endswith(".csv"))
missing = set(SUPPORTED_CODES) - {name.split("_")[0] for name in files}
if missing:
    raise ValueError(f"No CSV files in {volume} for: {sorted(missing)}")

bronze = reduce(lambda a, b: a.unionByName(b), [read_season(name) for name in files])

# COMMAND ----------

table = f"{catalog}.{schema}.bronze_matches"
# Full overwrite: re-running the job gives the same table instead of duplicate rows.
bronze.write.format("delta").mode("overwrite").option("overwriteSchema", True).saveAsTable(table)
print(f"{table}: {spark.table(table).count()} rows from {len(files)} files")
display(spark.table(table).groupBy("competition").count().orderBy("competition"))
