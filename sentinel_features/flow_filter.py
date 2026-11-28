"""Drop single-packet RST/FIN flows (SEN-122).

NFStream ends a TCP flow on RST or FIN. A closing packet that arrives after
that starts a new flow with only one packet in it. The NFS-2023-TE dataset
drops these flows (the authors' notebook 3-NFS-2023-TE-1-analyse-dataset.ipynb,
FlowFrontiers/CyberML-DataQuality), so the model was trained without them.

regenerate.py and the sensor both call this, so the training data and the
flows the sensor scores follow the same rule.
"""

import pandas as pd

REQUIRED_COLUMNS = [
    "bidirectional_packets",
    "bidirectional_rst_packets",
    "bidirectional_fin_packets",
]


def is_single_packet_rst_fin(flows: pd.DataFrame) -> pd.Series:
    """True for flows with exactly one packet that carries RST or FIN."""
    missing = [c for c in REQUIRED_COLUMNS if c not in flows.columns]
    if missing:
        raise KeyError(f"flows are missing columns: {missing}")
    return (flows["bidirectional_packets"] == 1) & (
        (flows["bidirectional_rst_packets"] == 1)
        | (flows["bidirectional_fin_packets"] == 1)
    )


def drop_single_packet_rst_fin(flows: pd.DataFrame) -> pd.DataFrame:
    """Return the flows without single-packet RST/FIN flows, index reset."""
    return flows.loc[~is_single_packet_rst_fin(flows)].reset_index(drop=True)
