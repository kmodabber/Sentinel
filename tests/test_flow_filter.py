import pandas as pd
import pytest

from sentinel_features.flow_filter import (
    drop_single_packet_rst_fin,
    is_single_packet_rst_fin,
)


def _flows():
    # name, packets, rst, fin, syn
    rows = [
        ("rst_only", 1, 1, 0, 0),    # dropped
        ("fin_only", 1, 0, 1, 0),    # dropped
        ("rst_and_fin", 1, 1, 1, 0),  # dropped
        ("syn_only", 1, 0, 0, 1),    # kept: a lone SYN, e.g. a port scan probe
        ("long_with_rst", 5, 1, 1, 1),  # kept: more than one packet
        ("normal", 8, 0, 2, 1),      # kept
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "name",
            "bidirectional_packets",
            "bidirectional_rst_packets",
            "bidirectional_fin_packets",
            "bidirectional_syn_packets",
        ],
    )


def test_marks_only_single_packet_rst_or_fin():
    mask = is_single_packet_rst_fin(_flows())
    assert list(mask) == [True, True, True, False, False, False]


def test_drop_keeps_the_rest_in_order_with_a_fresh_index():
    out = drop_single_packet_rst_fin(_flows())
    assert list(out["name"]) == ["syn_only", "long_with_rst", "normal"]
    assert list(out.index) == [0, 1, 2]


def test_input_is_not_changed():
    flows = _flows()
    drop_single_packet_rst_fin(flows)
    assert len(flows) == 6


def test_missing_column_raises():
    flows = _flows().drop(columns=["bidirectional_fin_packets"])
    with pytest.raises(KeyError, match="bidirectional_fin_packets"):
        drop_single_packet_rst_fin(flows)
