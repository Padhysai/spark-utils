import os
import time
import threading
import pandas as pd
from typing import Iterator
from concurrent.futures import ThreadPoolExecutor
from tenacity import retry, wait_exponential, stop_after_attempt
from pyspark.sql import functions as F
from pyspark.sql.types import StringType
from pyspark.sql.functions import pandas_udf


# =====================================================================
# Utility Class
# =====================================================================
class UDFUtils:
    # ---------------------------------------------------------------
    # Inner: TokenLimiter
    # ---------------------------------------------------------------
    class TokenLimiter:
        """
        Thread-safe rate limiter (per worker)
        Ensures requests don't exceed per-second limits.
        """

        def __init__(self, rpm_limit: int = 10000, tpm_limit: int = 3000000, tokens_per_call: int = 500):
            self.rps_limit = rpm_limit / 60                    # requests per second
            self.tps_limit = tpm_limit / 60                    # tokens per second
            self.tokens_per_call = tokens_per_call
            self.lock = threading.Lock()
            self.last_request_time = 0
            self.allowance = self.rps_limit

        def acquire(self):
            """Blocks if sending requests too fast (leaky bucket)."""
            with self.lock:
                now = time.time()
                elapsed = now - self.last_request_time

                # Refill allowance
                self.allowance += elapsed * self.rps_limit
                if self.allowance > self.rps_limit:
                    self.allowance = self.rps_limit

                # If no allowance left, sleep until next slot
                if self.allowance < 1:
                    sleep_time = (1 - self.allowance) / self.rps_limit
                    time.sleep(sleep_time)
                    self.allowance = 0
                else:
                    self.allowance -= 1

                self.last_request_time = time.time()

    # ---------------------------------------------------------------
    # Register Dynamic Pandas/Iterator UDF
    # ---------------------------------------------------------------
    @staticmethod
    def register_dynamic_udf(
        spark,
        func,
        udf_name: str,
        return_type="string",
        safe_threads_per_worker: int = 2,
        arrow_max_records_per_batch: int = 10,
        retry_attempts: int = 3,
        exponential_wait_max: int = 8,
        rpm_limit: int = 10000,
        tpm_limit: int = 3000000,
        tokens_per_call: int = 500,
        use_iterator_udf: bool = True,
    ):
        """
        Registers a dynamic Pandas (or iterator-style) UDF with:
        - Thread pool concurrency
        - Exponential retry logic
        - Token rate limiting per worker
        """

        spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", arrow_max_records_per_batch)

        # -----------------------------------------------------------
        # Wrap the user function with retry logic
        # -----------------------------------------------------------
        @retry(wait=wait_exponential(multiplier=1, min=1, max=exponential_wait_max),
               stop=stop_after_attempt(retry_attempts))
        def safe_func(*args, **kwargs):
            return func(*args, **kwargs)

        # -----------------------------------------------------------
        # Iterator-based streaming UDF
        # -----------------------------------------------------------
        if use_iterator_udf:
            @pandas_udf(return_type, functionType="iterator")
            def _dynamic_iterator_udf(batch_iter: Iterator[pd.Series]) -> Iterator[pd.Series]:
                limiter = UDFUtils.TokenLimiter(rpm_limit, tpm_limit, tokens_per_call)

                for batch in batch_iter:
                    start = time.time()

                    def fetch(x):
                        limiter.acquire()
                        return safe_func(x)

                    with ThreadPoolExecutor(max_workers=safe_threads_per_worker) as executor:
                        results = list(executor.map(fetch, batch))

                    elapsed = time.time() - start
                    print(f"[Iterator Worker] {len(batch)} rows in {elapsed:.2f}s "
                          f"→ {len(batch)/max(elapsed,1):.2f} req/s")

                    yield pd.Series(results)

            udf_obj = _dynamic_iterator_udf

        # -----------------------------------------------------------
        # Fallback: normal Pandas UDF
        # -----------------------------------------------------------
        else:
            @pandas_udf(return_type)
            def _dynamic_pandas_udf(series: pd.Series) -> pd.Series:
                limiter = UDFUtils.TokenLimiter(rpm_limit, tpm_limit, tokens_per_call)

                def fetch(x):
                    limiter.acquire()
                    return safe_func(x)

                start = time.time()
                with ThreadPoolExecutor(max_workers=safe_threads_per_worker) as executor:
                    results = list(executor.map(fetch, series))
                elapsed = time.time() - start

                print(f"[Pandas Worker] {len(series)} rows in {elapsed:.2f}s "
                      f"→ {len(series)/max(elapsed,1):.2f} req/s")

                return pd.Series(results)

            udf_obj = _dynamic_pandas_udf

        # -----------------------------------------------------------
        # Register UDF with Spark Catalog
        # -----------------------------------------------------------
        spark.udf.register(udf_name, udf_obj)
        print(f"✅ Registered dynamic UDF '{udf_name}' "
              f"(iterator={use_iterator_udf}, threads={safe_threads_per_worker}, "
              f"rpm={rpm_limit}, arrow_batch={arrow_max_records_per_batch})")

        return udf_obj
