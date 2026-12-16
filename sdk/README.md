# driftguard (Python SDK)

```bash
pip install -e ./sdk            # from the repo root; add [pandas] for DataFrame helpers
```

```python
from driftguard import DriftGuardAdmin

admin = DriftGuardAdmin("http://127.0.0.1:8000", admin_key="dev-admin-key")
model = admin.register_model(
    "credit-risk",
    "1.0",
    {"income": "numeric", "employment_type": "categorical"},
    reference=train_df,
    predictions=train_scores,  # optional: baseline + prediction drift
)
client = model.client()  # keep model.api_key: the server shows it only once


@client.track_prediction  # logs features, prediction and measured latency_ms
def score(features: dict) -> float:
    return my_model.predict_proba(features)


client.log_prediction({"income": 52_000, "employment_type": "salaried"}, 0.12)  # manual
client.flush()
client.close()  # optional: atexit flushes for you
```

## Guarantees

* `log_prediction` / `@track_prediction` only append to an in-memory buffer: no network I/O,
  no exceptions, no blocking. A daemon thread sends batches (`batch_size` or `flush_interval`).
* Failed sends are retried with exponential backoff + jitter (`Retry-After` honoured) for
  5xx / 408 / 429 / network errors; other 4xx are dropped (retrying cannot help). After
  `max_retries` the batch is dropped and counted — the outage is logged once at WARNING.
* Bounded memory: past `max_queue_size`, new predictions are dropped, never queued unboundedly.
* `client.stats` exposes `enqueued / sent / dropped / failed / retries / batches / queued`.
* NaN, ±inf, pandas NA and unparsable values are sent as `null` (= missing).
* A prediction that is `None`/NaN is dropped locally so one bad row cannot fail a whole batch.
* Explicit calls (`upload_reference`, `get_drift`, `list_alerts`, ...) *do* raise
  `DriftGuardError` subclasses.
