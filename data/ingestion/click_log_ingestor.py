import logging
from datetime import datetime, timedelta
from typing import Optional, Iterator

import pandas as pd
import pyarrow.parquet as pq
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, to_date, when, count, isnan
from pyspark.sql.types import (
    StructType, StructField, StringType, LongType,
    DoubleType, IntegerType, TimestampType,
)

logger = logging.getLogger(__name__)


class ClickLogIngestor:
    def __init__(self, spark: SparkSession, config: dict):
        self.spark = spark
        self.config = config
        self.source_path = config["data"]["source"]["click_logs"]
        self.partition_col = config["data"]["partition_col"]

    def ingest_batch(
        self, start_date: str, end_date: str
    ) -> DataFrame:
        logger.info(f"Ingesting click logs from {start_date} to {end_date}")
        paths = []
        current = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        while current <= end:
            day_path = current.strftime(self.source_path.replace(
                "{dt=%Y-%m-%d}", "%Y-%m-%d"
            ))
            paths.append(day_path)
            current += timedelta(days=1)

        df = self.spark.read.parquet(*paths)
        df = df.withColumn(self.partition_col, to_date(col(self.partition_col)))
        return df

    def ingest_stream(self, batch_interval_minutes: int = 5) -> Iterator[DataFrame]:
        from pyspark.sql.functions import current_timestamp, col, expr
        checkpoint_path = "/tmp/checkpoint/click_logs"
        return (
            self.spark.readStream.format("parquet")
            .schema(self._get_schema())
            .load(self.source_path)
            .filter(
                col("event_timestamp")
                > current_timestamp() - expr(f"interval {batch_interval_minutes} minutes")
            )
        )

    def _get_schema(self) -> StructType:
        return StructType([
            StructField("user_id", StringType(), True),
            StructField("ad_id", StringType(), True),
            StructField("campaign_id", StringType(), True),
            StructField("advertiser_id", StringType(), True),
            StructField("site_id", StringType(), True),
            StructField("device_type", StringType(), True),
            StructField("browser", StringType(), True),
            StructField("os", StringType(), True),
            StructField("geo_location", StringType(), True),
            StructField("hour_of_day", IntegerType(), True),
            StructField("day_of_week", IntegerType(), True),
            StructField("user_age", DoubleType(), True),
            StructField("ad_size_width", IntegerType(), True),
            StructField("ad_size_height", IntegerType(), True),
            StructField("session_duration_sec", DoubleType(), True),
            StructField("pages_viewed", IntegerType(), True),
            StructField("user_historical_ctr", DoubleType(), True),
            StructField("ad_bid_price", DoubleType(), True),
            StructField("time_since_last_click_hrs", DoubleType(), True),
            StructField("click", IntegerType(), True),
            StructField("event_timestamp", TimestampType(), True),
        ])


class DataValidator:
    def __init__(self, config: dict):
        self.config = config
        self.validation_config = config["data"]["validation"]

    def validate(self, df: DataFrame) -> dict:
        total = df.count()
        if total < self.validation_config["min_records"]:
            raise ValueError(
                f"Record count {total} below minimum {self.validation_config['min_records']}"
            )

        null_rates = {}
        duplicate_rate = 0.0
        for col_name in df.columns:
            null_count = df.filter(col(col_name).isNull() | isnan(col_name)).count()
            null_rate = null_count / total
            null_rates[col_name] = null_rate
            if null_rate > self.validation_config["null_threshold"]:
                logger.warning(
                    f"Column {col_name} has {null_rate:.2%} nulls "
                    f"(threshold: {self.validation_config['null_threshold']:.0%})"
                )

        duplicate_count = df.count() - df.dropDuplicates().count()
        duplicate_rate = duplicate_count / total if total > 0 else 0.0
        if duplicate_rate > self.validation_config["duplicate_threshold"]:
            logger.warning(
                f"Duplicate rate {duplicate_rate:.2%} exceeds threshold"
            )

        return {
            "total_records": total,
            "null_rates": null_rates,
            "duplicate_rate": duplicate_rate,
            "passed": True,
        }
