import logging
from datetime import datetime, timedelta
from typing import Optional, Iterator, Dict, List
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, DataFrame as SparkDF
from pyspark.sql.functions import col, pandas_udf, PandasUDFType

from features.feature_engineering import FeaturePipeline
from models.model_factory import ModelFactory
from evaluation.metrics import CTRMetrics

logger = logging.getLogger(__name__)


class BatchScorer:
    def __init__(self, config: dict, spark: Optional[SparkSession] = None):
        self.config = config
        self.batch_config = config["inference"]["batch"]
        self.feature_pipeline = FeaturePipeline(config)
        self.metrics = CTRMetrics(config)
        self.spark = spark or self._init_spark()

    def _init_spark(self) -> SparkSession:
        return (
            SparkSession.builder.appName("CTR_Batch_Scoring")
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
            .config("spark.sql.adaptive.skewJoin.enabled", "true")
            .getOrCreate()
        )

    def run_batch(
        self,
        model,
        model_name: str,
        input_date: Optional[str] = None,
    ) -> Dict:
        input_date = input_date or datetime.now().strftime("%Y-%m-%d")
        logger.info(f"Running batch scoring for {model_name} on {input_date}")

        source_path = self.config["data"]["source"]["click_logs"].replace(
            "{dt=%Y-%m-%d}", input_date
        )
        df = self.spark.read.parquet(source_path)
        total = df.count()
        logger.info(f"Loaded {total} records from {source_path}")

        pdf = df.toPandas()
        features = self.feature_pipeline.transform(pdf)
        combined = np.hstack([features["hashed_features"], features["numerical"]])
        predictions = model.predict_proba(combined)

        pdf["predicted_ctr"] = predictions
        pdf["prediction"] = (predictions >= 0.5).astype(int)
        pdf["model_name"] = model_name
        pdf["scoring_ts"] = datetime.now().isoformat()
        pdf["score_date"] = input_date

        output_path = self.batch_config["output_path"].format(
            model_name=model_name, dt=input_date
        )
        spark_df = self.spark.createDataFrame(pdf)
        spark_df.write.mode("overwrite").parquet(output_path)
        logger.info(f"Scored predictions written to {output_path}")

        y_true = pdf[self.config["data"]["schema"]["label"]].values
        y_pred = pdf["prediction"].values
        y_proba = pdf["predicted_ctr"].values

        metrics = self.metrics.compute_all(y_true, y_pred, y_proba)
        metrics["total_records"] = total
        metrics["input_date"] = input_date

        return {"metrics": metrics, "output_path": output_path, "records": total}

    def run_batch_spark_udf(
        self,
        model_path: str,
        model_type: str,
        input_date: str,
    ):
        model = ModelFactory.create(model_type, self.config)
        model.load(model_path)

        @pandas_udf("float", PandasUDFType.SCALAR)
        def predict_udf(*cols):
            pdf = pd.concat(cols, axis=1)
            pdf.columns = self.config["data"]["schema"]["categorical_features"]
            feats = self.feature_pipeline.transform(pdf)
            combined = np.hstack([feats["hashed_features"], feats["numerical"]])
            return pd.Series(model.predict_proba(combined))

        source_path = self.config["data"]["source"]["click_logs"].replace(
            "{dt=%Y-%m-%d}", input_date
        )
        df = self.spark.read.parquet(source_path)
        cat_cols = self.config["data"]["schema"]["categorical_features"]
        scored = df.withColumn(
            "predicted_ctr", predict_udf(*[col(c) for c in cat_cols])
        )

        output_path = self.batch_config["output_path"].format(
            model_name=model_type, dt=input_date
        )
        scored.write.mode("overwrite").parquet(output_path)
        return {"output_path": output_path, "records": df.count()}
