"""
probe_clearance.py — READ-ONLY probe of CLint/CLrenal candidate parameters.

Loads the template and reports each candidate parameter's current value
and unit. Does NOT set any values and does NOT run a simulation — safe
to call any number of times without risk.

Run from bodysim_engine/:
    python probe_clearance.py
"""

import sys
import os
import requests

sys.path.insert(0, os.path.dirname(__file__))
from osp_client import OSPClient  # noqa: E402


def main():
    print("Starting OSP service (read-only probe, no simulation will run)...")
    client = OSPClient()
    try:
        r = requests.get(f"{client.base}/probe-clearance", timeout=30)
        r.raise_for_status()
        data = r.json()

        print("\n=== Clearance / absorption parameter probe ===")
        for label, info in data.items():
            print(f"\n{label}:")
            print(f"  path  = {info.get('path')}")
            if info.get("found"):
                print(f"  value = {info.get('current_value')}")
                print(f"  unit  = {info.get('unit')}")
            else:
                print(f"  NOT FOUND — this path doesn't exist in the template")
    finally:
        client.stop()


if __name__ == "__main__":
    main()