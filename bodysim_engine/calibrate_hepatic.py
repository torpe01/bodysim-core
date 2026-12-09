"""
calibrate_hepatic.py — Calls /calibrate-hepatic-clearance with two
different test values to find (and confirm the linearity of) the
conversion factor between "Specific clearance" [1/min] and
"Plasma clearance" [L/min/kg].

Does not run any simulation. Safe to re-run.

Run from bodysim_engine/:
    python calibrate_hepatic.py
"""

import sys
import os
import requests

sys.path.insert(0, os.path.dirname(__file__))
from osp_client import OSPClient  # noqa: E402


def main():
    print("Starting OSP service (calibration probe, no full simulation)...")
    client = OSPClient()
    try:
        for test_value in (1.0, 2.0):
            print(f"\n=== /calibrate-hepatic-clearance?test_value={test_value} ===")
            r = requests.get(
                f"{client.base}/calibrate-hepatic-clearance",
                params={"test_value": test_value},
                timeout=30,
            )
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                print(f"  [ERROR] {data['error']}")
                continue
            print(f"  specific_clearance_set  = {data['specific_clearance_set']}")
            print(f"  plasma_clearance_before = {data['plasma_clearance_before']}")
            print(f"  plasma_clearance_after  = {data['plasma_clearance_after']}")
            print(f"  derived_ratio           = {data['derived_ratio_after_over_set']}")

        print("\nIf the derived_ratio is the SAME for both test_value=1.0 and "
              "test_value=2.0, the relationship is linear and that ratio is "
              "your conversion factor. If it differs, the relationship is "
              "NOT a simple linear scale and needs a different approach.")
    finally:
        client.stop()


if __name__ == "__main__":
    main()