"""
step1_spark_preprocess.py
─────────────────────────
Loads creditcard.csv using Apache Spark, engineers features,
scales with Spark ML Pipeline, then exports to NumPy for sklearn/SMOTE.

Run:  python step1_spark_preprocess.py
Out:  data/X_processed.npy
      data/y_processed.npy
      data/feature_names.json
"""

import os
import json
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, log1p
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml import Pipeline

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH  = "data/creditcard.csv"          # put your CSV here
OUT_X      = "data/X_processed.npy"
OUT_Y      = "data/y_processed.npy"
OUT_FEATS  = "data/feature_names.json"

# ── Start Spark ───────────────────────────────────────────────────────────────
print("  Starting Spark session...")
spark = SparkSession.builder \
    .appName("FraudDetection_Preprocess") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.shuffle.partitions", "8") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print(f"   Spark version: {spark.version}")

# ── Load CSV ──────────────────────────────────────────────────────────────────
print(f"\n Loading {DATA_PATH} ...")
df = spark.read.csv(DATA_PATH, header=True, inferSchema=True)
print(f"   Rows: {df.count():,}  |  Columns: {len(df.columns)}")
print(f"   Partitions: {df.rdd.getNumPartitions()}")

# ── Class distribution ────────────────────────────────────────────────────────
class_counts = df.groupBy("Class").count().collect()
for row in class_counts:
    label = "FRAUD" if row["Class"] == 1 else "LEGIT"
    print(f"   {label}: {row['count']:,}")

# ── Feature Engineering ───────────────────────────────────────────────────────
print("\n  Engineering features...")

df = df.withColumn("Log_Amount", log1p(col("Amount"))) \
       .withColumn("Hour", (col("Time") / 3600 % 24).cast("double")) \
       .drop("Time", "Amount")

feature_cols = [c for c in df.columns if c != "Class"]
print(f"   Feature count: {len(feature_cols)}")

# ── Spark ML Pipeline (Assembler + StandardScaler) ────────────────────────────
print("\n   Building Spark ML Pipeline...")

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features_raw",
    handleInvalid="skip"
)

scaler = StandardScaler(
    inputCol="features_raw",
    outputCol="features",
    withMean=True,
    withStd=True
)

pipeline = Pipeline(stages=[assembler, scaler])

print("   Fitting pipeline on full dataset...")
fitted_pipeline = pipeline.fit(df)

print("   Transforming dataset...")
df_transformed = fitted_pipeline.transform(df)

# ── Export to Pandas → NumPy ──────────────────────────────────────────────────
print("\n  Exporting to NumPy arrays (Spark → Pandas)...")

pdf = df_transformed.select("features", "Class").toPandas()
X = np.array([row.toArray() for row in pdf["features"]])
y = pdf["Class"].values

print(f"   X shape: {X.shape}")
print(f"   y shape: {y.shape}")
print(f"   Fraud rate: {y.mean()*100:.4f}%")

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)
np.save(OUT_X, X)
np.save(OUT_Y, y)

with open(OUT_FEATS, "w") as f:
    json.dump(feature_cols, f)

print(f"\n  Saved:")
print(f"   {OUT_X}   → {X.shape}")
print(f"   {OUT_Y}   → {y.shape}")
print(f"   {OUT_FEATS}")

spark.stop()
print("\n  Spark session stopped.")