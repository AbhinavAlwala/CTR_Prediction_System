import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


class CICDPipeline:
    def __init__(self, config: dict):
        self.config = config["mlops"]["ci_cd"]
        self.project_root = Path(__file__).parent.parent.parent

    def run_linting(self) -> bool:
        tools = []
        if self.config["code_quality"]["linting"]:
            tools.extend(["ruff", "flake8"])
        success = True
        for tool in tools:
            try:
                subprocess.run(
                    [tool, "."],
                    cwd=self.project_root,
                    capture_output=True,
                    check=True,
                )
                logger.info(f"Linting passed: {tool}")
            except subprocess.CalledProcessError:
                logger.error(f"Linting failed: {tool}")
                success = False
        return success

    def run_type_checking(self) -> bool:
        if not self.config["code_quality"]["type_checking"]:
            return True
        try:
            subprocess.run(
                ["mypy", "."],
                cwd=self.project_root,
                capture_output=True,
                check=True,
            )
            logger.info("Type checking passed")
            return True
        except subprocess.CalledProcessError:
            logger.error("Type checking failed")
            return False

    def run_tests(self) -> bool:
        try:
            subprocess.run(
                ["pytest", "tests/", "--cov=.", "--cov-fail-under=80", "-v"],
                cwd=self.project_root,
                capture_output=True,
                check=True,
            )
            logger.info("All tests passed")
            return True
        except subprocess.CalledProcessError:
            logger.error("Tests failed")
            return False

    def validate_data(self, data_path: str) -> bool:
        from data.validation.click_log_ingestor import DataValidator
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.getOrCreate()
        df = spark.read.parquet(data_path)
        validator = DataValidator(self.config)
        try:
            result = validator.validate(df)
            return result["passed"]
        except Exception as e:
            logger.error(f"Data validation failed: {e}")
            return False

    def run_full_pipeline(self, data_path: Optional[str] = None) -> bool:
        stages = [
            ("Linting", self.run_linting),
            ("Type Checking", self.run_type_checking),
            ("Tests", self.run_tests),
        ]
        if data_path:
            stages.append(("Data Validation", lambda: self.validate_data(data_path)))

        all_passed = True
        for name, func in stages:
            logger.info(f"Stage: {name}")
            if not func():
                logger.error(f"Stage '{name}' failed")
                all_passed = False
                if self.config.get("fail_fast", False):
                    break

        return all_passed
