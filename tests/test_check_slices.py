"""SEN-135 unit tests: slice-label mapping + verdict rules.

Only exercises pure helpers — no nfstream, no PCAP, no model package.
"""

from __future__ import annotations

import json

from demo.check_slices import (
    HARDCODED_RARE_MERGED,
    RARE_LABEL,
    _load_rare_merged,
    _verdict,
    build_summary_markdown,
    map_slice_label_to_model_class,
)
from sentinel_features.features import LABELS


def test_direct_label_maps_to_itself():
    model_class, status = map_slice_label_to_model_class(
        "PortScan", rare_merged=set(), labels=LABELS
    )
    assert model_class == "PortScan"
    assert status == "direct"


def test_rare_merged_label_maps_to_rare_attack():
    model_class, status = map_slice_label_to_model_class(
        "Web Attack - Sql Injection",
        rare_merged={"Web Attack - Sql Injection", "Web Attack - XSS"},
        labels=LABELS,
    )
    assert model_class == RARE_LABEL
    assert status == "rare"


def test_unknown_label_passes_through_with_status():
    model_class, status = map_slice_label_to_model_class(
        "Totally Not A Class", rare_merged={"Web Attack - XSS"}, labels=LABELS
    )
    assert model_class == "Totally Not A Class"
    assert status == "unknown"


def test_load_rare_merged_reads_data_card(tmp_path):
    card = tmp_path / "data_card.json"
    card.write_text(json.dumps({
        "rare_classes": {"merged": ["Heartbleed", "Infiltration"]},
    }))
    merged = _load_rare_merged(card)
    assert merged == {"Heartbleed", "Infiltration"}


def test_load_rare_merged_falls_back_when_card_missing(tmp_path):
    merged = _load_rare_merged(tmp_path / "does_not_exist.json")
    assert merged == HARDCODED_RARE_MERGED


def test_verdict_hit_requires_direct_or_rare_mapping():
    # Direct mapping, enough alerts, enough hit-class → HIT.
    assert _verdict(0.80, 0.90, "PortScan", mapping_status="direct") == "HIT"


def test_verdict_miss_on_low_alert_share():
    assert _verdict(0.05, 0.90, "PortScan", mapping_status="direct") == "MISS"


def test_verdict_unknown_mapping_never_returns_hit():
    """Even with lots of alerts and 'matching' class share, an unknown mapping
    must NOT silently be called a HIT — the whole premise is undefined."""
    v = _verdict(0.90, 0.90, "Totally Not A Class", mapping_status="unknown")
    assert v in {"PARTIAL", "MISS"}
    assert v != "HIT"


def test_verdict_partial_when_class_share_too_low():
    assert _verdict(0.80, 0.30, "PortScan", mapping_status="direct") == "PARTIAL"


# ---------- build_summary_markdown ----------

def _ok_row(name, verdict, other_alerts=0, **overrides):
    row = {
        "slice_name": name,
        "model_version": "team-sen68-v1",
        "slice_label": "PortScan",
        "expected_model_class": "PortScan",
        "mapping_status": "direct",
        "flows_total": 100,
        "flows_attacker_victim": 40,
        "flows_other": 60,
        "attacker_alerts": 32,
        "attacker_alert_share": 0.80,
        "attacker_hit_class_share": 0.75,
        "other_alerts": other_alerts,
        "attacker_median_confidence": 0.951,
        "single_packet_rst_fin": 3,
        "verdict": verdict,
    }
    row.update(overrides)
    return row


def test_build_summary_markdown_header_shows_version_and_threshold():
    rows = [_ok_row("PortScan-firewall-on", "HIT")]
    md = build_summary_markdown(rows, model_version="team-sen68-v1",
                                threshold=0.89, missing=[],
                                run_date="2026-11-29")
    assert "team-sen68-v1" in md
    assert "0.89" in md
    assert "2026-11-29" in md
    assert "Slices run: 1" in md
    assert "Missing PCAPs (skipped): none" in md


def test_build_summary_markdown_lists_every_slice_and_missing():
    rows = [
        _ok_row("PortScan-firewall-on", "HIT"),
        _ok_row("SSH-Patator", "PARTIAL", other_alerts=5,
                expected_model_class="SSH-Patator"),
        {"slice_name": "FTP-Patator", "error": "nfstream explode"},
    ]
    md = build_summary_markdown(rows, model_version="v1", threshold=0.89,
                                missing=["Benign-browse"])
    assert "PortScan-firewall-on" in md
    assert "SSH-Patator" in md
    assert "FTP-Patator" in md
    assert "ERROR: nfstream explode" in md
    assert "Benign-browse" in md


def test_build_summary_markdown_formats_percentages():
    rows = [_ok_row("PortScan-firewall-on", "HIT",
                    attacker_alert_share=0.8, attacker_hit_class_share=0.123)]
    md = build_summary_markdown(rows, model_version="v1", threshold=0.89)
    assert "80.0%" in md
    assert "12.3%" in md


def test_build_summary_markdown_totals_count_verdicts():
    rows = [
        _ok_row("a", "HIT", other_alerts=2),
        _ok_row("b", "HIT", other_alerts=1),
        _ok_row("c", "PARTIAL", other_alerts=4),
        _ok_row("d", "MISS", other_alerts=0),
        {"slice_name": "e", "error": "boom"},
    ]
    md = build_summary_markdown(rows, model_version="v1", threshold=0.89)
    totals_line = [ln for ln in md.splitlines() if "**totals**" in ln][0]
    assert "HIT=2" in totals_line
    assert "PARTIAL=1" in totals_line
    assert "MISS=1" in totals_line
    assert "ERROR=1" in totals_line
    assert "**7**" in totals_line  # 2+1+4+0 total other alerts
