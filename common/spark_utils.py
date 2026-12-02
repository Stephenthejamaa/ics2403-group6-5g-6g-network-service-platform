"""
spark_utils.py
---------------
[BIG DATA FRAMEWORK - shared across every assignment, starting Assignment 2]

One shared way to start Spark and run a distributed aggregation, so
every assignment's big-data batch layer (Assignment 2's 100K-row
workload, Assignment 3's 100K-row transaction/lock dataset, and every
assignment after that) uses the EXACT SAME mechanics instead of each
one reinventing Spark setup. This is what "integrated consistently"
means in code: one function, reused everywhere, rather than copy-pasted
and subtly drifting apart assignment to assignment.
"""

import pandas as pd


def get_spark_session(app_name: str = "5g6g-platform-batch-layer"):
    """
    Starts (or reuses) a local-mode Spark session. Every assignment's
    batch layer calls this exact function -- one shared configuration
    (memory, UI disabled for speed) instead of each script configuring
    Spark slightly differently.
    """
    from pyspark.sql import SparkSession
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "1g")
        .getOrCreate()
    )


def run_distributed_aggregation(pdf: pd.DataFrame, group_cols, agg_exprs, n_partitions: int = 8,
                                 app_name: str = "5g6g-platform-batch-layer") -> pd.DataFrame:
    """
    Generic distributed batch aggregation, reusable by ANY assignment's
    dataset: loads a pandas DataFrame into Spark, explicitly repartitions
    it across `n_partitions` (so processing is genuinely parallel
    regardless of how many CPU cores happen to be free), groups by
    `group_cols`, applies `agg_exprs` (a list of pyspark.sql.functions
    expressions), and returns the result as a pandas DataFrame.

    Example:
        from pyspark.sql import functions as F
        run_distributed_aggregation(
            pdf, group_cols=["service_class"],
            agg_exprs=[F.count("*").alias("count"), F.avg("cpu").alias("avg_cpu")],
        )
    """
    spark = get_spark_session(app_name)
    try:
        sdf = spark.createDataFrame(pdf)
        sdf = sdf.repartition(n_partitions)
        result = sdf.groupBy(*group_cols).agg(*agg_exprs)
        return result.toPandas()
    finally:
        spark.stop()


# =============================================================================
# [Practical 3] Grouped pandas jobs: Spark distributes the GROUPS, the same Python function runs on each group
# =============================================================================

def run_grouped_pandas(pdf, keys, func, schema_ddl, n_partitions=8, engine="auto", app_name="5g6g-platform-batch-layer"):
    """
    Runs func(group_dataframe) -> DataFrame once per group of `keys`.

      engine "spark"   : sdf.groupBy(keys).applyInPandas(func, schema_ddl)  (Apache Spark, local[*])
      engine "pandas"  : pdf.groupby(keys).apply(func)                       (identical function, single process)
      engine "auto"    : Spark if pyspark is importable AND works, otherwise pandas (the reason is printed)

    The SAME function is used by both engines, so the pandas path is a faithful reference implementation of the
    Spark job. Returns (result_dataframe, engine_actually_used).
    """
    import os
    import sys
    import pandas as pd
    if engine in ("auto", "spark"):
        try:
            import pyspark  # noqa: F401
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            os.environ["PYTHONPATH"] = root + os.pathsep + os.environ.get("PYTHONPATH", "")   # so Spark workers can import common/
            spark = get_spark_session(app_name)
            try:
                sdf = spark.createDataFrame(pdf).repartition(n_partitions, *keys)
                out = sdf.groupBy(*keys).applyInPandas(func, schema=schema_ddl).toPandas()
                return out, "spark"
            finally:
                spark.stop()
        except Exception as e:
            if engine == "spark":
                raise
            print(f"[BATCH] Spark not usable here ({type(e).__name__}: {str(e)[:80]}) -- using the pandas reference engine", file=sys.stderr)
    parts = [func(g.reset_index(drop=True)) for _, g in pdf.groupby(list(keys), sort=True)]
    return pd.concat(parts, ignore_index=True), "pandas"
