# sensor

## Score and store flows (SEN-FR-17, TC-06)

Runs a PCAP through the model and writes each flow and its detection to PostgreSQL.

```bash
docker compose up -d postgres            # applies db/schema.sql on first start
export DATABASE_URL=postgresql://sentinel:<password>@localhost:5432/sentinel
python -m sentinel_ml.dummy_package      # builds models/sentinel-dummy-v0
python -m sensor.run --pcap slice.pcap --model models/sentinel-dummy-v0
```

Use `localhost` in `DATABASE_URL` when running from the host. The `postgres` host name in `.env.example` only works inside the compose network.

Per flow it writes:

- `flows`: time, IPs, ports, protocol, duration, packets, bytes, `source` (`replay` unless `--source` is set)
- `detections`: `flow_id`, `predicted_class`, `confidence`, `model_version`, `is_alert = false`
- `model_versions`: the package version (added if missing, since detections reference it)

All rows for a run are written in one transaction, so a failure leaves nothing half-written. `is_alert` stays false until the threshold lands (SEN-FR-18).

### Honeypot captures (TC-16)

```bash
python -m sensor.run --pcap <private folder>/honeypot.pcap \
    --model models/sentinel-lgbm-noport-v1 \
    --source honeypot --parquet <private folder>/honeypot_flows.parquet
```

`--source` takes `replay`, `live` or `honeypot`. `--parquet` also saves one row per flow: IPs, ports, protocol, first and last seen (UTC), predicted class, confidence, model version and source. The run prints how many flows were kept and how many the RST/FIN filter dropped. Merge rotated captures into one file first (`mergecap -F pcap`), so flows that cross a rotation aren't split. Keep the captures and the Parquet file outside the repo.

Each run adds rows, so clear old honeypot rows before rerunning on a pull that covers the same days.

Tests: `pytest tests/test_store.py`. Set `TEST_DATABASE_URL` to also run the round trip against a real database.
