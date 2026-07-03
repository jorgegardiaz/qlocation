"""Loads BLE fingerprinting data from data.xlsm.

Excel structure:
  - rssi_PR_ch37 : RSSI (8 beacons) of the 30 TRAINING points (odd)
  - rssi_PA_ch37 : RSSI (8 beacons) of the 30 TEST points (even)
  - coord_PR     : real (x,y) coordinates of the training points
  - coord_PA     : real (x,y) coordinates of the test points
  - dist_eucl    : reference Euclidean distance matrix (validation)

Points are aligned by the label's number (PR1, PA6, ...), not the full
text, because the test sheets mix PR/PA prefixes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openpyxl

BEACONS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"]

# Project root (folder containing src/, input/, and output/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "input" / "data.xlsm"


def _point_number(label) -> int:
    """Extracts the point number from a label like 'PR13' or 'PA6'."""
    m = re.search(r"(\d+)", str(label))
    if not m:
        raise ValueError(f"Label without number: {label!r}")
    return int(m.group(1))


@dataclass
class Dataset:
    train_rssi: np.ndarray  # (30, 8)  training RSSI
    test_rssi: np.ndarray  # (30, 8)  test RSSI
    train_xy: np.ndarray  # (30, 2)  training coords
    test_xy: np.ndarray  # (30, 2)  real test coords
    train_ids: list[int]  # point numbers (odd)
    test_ids: list[int]  # point numbers (even)
    dist_eucl_ref: np.ndarray  # (30, 30) Excel reference [train x test]


def _read_rssi(ws) -> dict[int, np.ndarray]:
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        vals = row[1:9]
        if any(v is None for v in vals):
            continue
        out[_point_number(row[0])] = np.array(vals, dtype=float)
    return out


def _read_coords(ws) -> dict[int, np.ndarray]:
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None or row[1] is None or row[2] is None:
            continue
        out[_point_number(row[0])] = np.array([row[1], row[2]], dtype=float)
    return out


def load_dataset(path: str | Path | None = None) -> Dataset:
    wb = openpyxl.load_workbook(path or DEFAULT_DATA, data_only=True)

    train_rssi_d = _read_rssi(wb["rssi_PR_ch37"])
    test_rssi_d = _read_rssi(wb["rssi_PA_ch37"])
    train_xy_d = _read_coords(wb["coord_PR"])
    test_xy_d = _read_coords(wb["coord_PA"])

    train_ids = sorted(train_rssi_d)
    test_ids = sorted(test_rssi_d)

    train_rssi = np.array([train_rssi_d[i] for i in train_ids])
    test_rssi = np.array([test_rssi_d[i] for i in test_ids])
    train_xy = np.array([train_xy_d[i] for i in train_ids])
    test_xy = np.array([test_xy_d[i] for i in test_ids])

    # dist_eucl reference matrix: rows = train (PR1,PR3..), cols = test.
    ws = wb["dist_eucl"]
    ref_rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        ref_rows.append([v for v in row[1 : 1 + len(test_ids)]])
    dist_eucl_ref = np.array(ref_rows, dtype=float)

    return Dataset(
        train_rssi=train_rssi,
        test_rssi=test_rssi,
        train_xy=train_xy,
        test_xy=test_xy,
        train_ids=train_ids,
        test_ids=test_ids,
        dist_eucl_ref=dist_eucl_ref,
    )


if __name__ == "__main__":
    ds = load_dataset()
    print("train_rssi", ds.train_rssi.shape, "test_rssi", ds.test_rssi.shape)
    print("train_xy", ds.train_xy.shape, "test_xy", ds.test_xy.shape)
    print("dist_eucl_ref", ds.dist_eucl_ref.shape)
    print("first train RSSI:", ds.train_rssi[0])
    print("first test  RSSI:", ds.test_rssi[0])
