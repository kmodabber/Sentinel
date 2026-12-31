"""Run the sensor on a PCAP file: flows -> score -> PostgreSQL.

    python -m sensor.run --pcap slice.pcap --model models/sentinel-dummy-v0

Honeypot captures are stored as source='honeypot', and --parquet also saves
the flows with their predictions to one file (keep it outside the repo).

Reads DATABASE_URL from the environment. From the host use localhost, e.g.
postgresql://sentinel:<password>@localhost:5432/sentinel
"""

# ruff: noqa: I001 — lightgbm must stay before pandas; see sentinel_ml/dev_model.py.
import lightgbm  # noqa: F401

import argparse
import json
from pathlib import Path

from sensor import store
from sensor.package import load_package, score
from sensor.pcap_flows import flows_from_pcap


def run(pcap, model_dir, conn, source="replay", parquet=None):
    """Score every flow in the PCAP and store it. Returns the flow count.

    With parquet set, the scored flows are also written to that file.
    """
    package = load_package(model_dir)
    flows = flows_from_pcap(pcap, keep_metadata=True)
    scores = score(package, flows)
    dropped = flows.attrs.get("dropped_rst_fin", "?")
    print(f"{len(flows)} flows kept, {dropped} dropped by the RST/FIN filter")

    # Before the database: if this fails nothing is stored, so a rerun is safe.
    if parquet:
        store.scored_flows_frame(flows, scores, source).to_parquet(parquet, index=False)

    metrics_file = Path(model_dir) / "metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    store.register_model(conn, package["version"], metrics)
    return store.store_scored_flows(conn, flows, scores, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pcap", required=True)
    parser.add_argument("--model", required=True, help="model package folder")
    parser.add_argument("--source", choices=store.SOURCES, default="replay",
                        help="value for flows.source (default: replay)")
    parser.add_argument("--parquet", help="also save the scored flows to this file")
    args = parser.parse_args()

    conn = store.connect()
    try:
        n = run(args.pcap, args.model, conn, args.source, args.parquet)
    finally:
        conn.close()
    print(f"Stored {n} flows with detections (source={args.source})")


if __name__ == "__main__":
    main()