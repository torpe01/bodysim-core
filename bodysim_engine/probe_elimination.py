"""
probe_elimination.py — calls GET /probe-elimination and prints:
  A) every clearance-related parameter in the template (value, unit,
     formula or constant, formula text) + top-level containers
  B) functional runs on the unmodified Aciclovir template:
     total CL = Dose / AUCinf with one clearance knob changed per run

Runs ~7 throwaway simulations. Does not touch /simulate. Safe to re-run.

Run from bodysim_engine/:
    python probe_elimination.py
"""

import sys
import os
import requests

sys.path.insert(0, os.path.dirname(__file__))
from osp_client import OSPClient  # noqa: E402


def fmt(x, nd=4):
    if x is None:
        return "NA"
    if isinstance(x, (int, float)):
        return f"{x:.{nd}g}"
    return str(x)


def main():
    print("Starting OSP service (elimination probe, ~7 throwaway simulations)...")
    client = OSPClient()
    try:
        r = requests.get(
            f"{client.base}/probe-elimination",
            params={"hep_values": "0.001,0.01,0.1", "plasma_cl_value": 0.001},
            timeout=600,
        )
        r.raise_for_status()
        d = r.json()

        print("\n=== Template context ===")
        print(f"  body weight = {fmt(d.get('template_body_weight_kg'))} kg")
        print(f"  fup         = {fmt(d.get('template_fup'))}")
        print(f"  GFR         = {fmt(d.get('template_gfr_l_min'))} l/min")

        print("\n=== A1. Top-level containers ===")
        tc = d.get("top_level_containers", [])
        for c in (tc if isinstance(tc, list) else [tc]):
            print(f"  {c}")

        print("\n=== A2. Clearance-related parameters ===")
        for p in d.get("clearance_parameters", []):
            print(f"\n  {p.get('path')}")
            print(f"    value={fmt(p.get('value'))}  unit={p.get('unit')}  "
                  f"is_formula={p.get('is_formula')}")
            if p.get("formula") not in (None, "NA"):
                print(f"    formula: {p.get('formula')}")

        print("\n=== B. Functional runs (Aciclovir template, own IV dose) ===")
        print(f"  {'run':<62} {'CL L/h':>9} {'t1/2 h':>8} {'%extrap':>8} "
              f"{'SpecCL':>9} {'PlasCL':>9}")
        for run in d.get("functional_runs", []):
            if "error" in run:
                print(f"  {run.get('label'):<62} ERROR: {run['error']}")
                continue
            print(f"  {run.get('label'):<62} "
                  f"{fmt(run.get('total_cl_l_h')):>9} "
                  f"{fmt(run.get('t_half_h')):>8} "
                  f"{fmt(run.get('pct_auc_extrapolated'), 3):>8} "
                  f"{fmt(run.get('specific_cl_after_mods')):>9} "
                  f"{fmt(run.get('plasma_cl_after_mods')):>9}")
        print("\nPaste this entire output back.")
    finally:
        client.stop()


if __name__ == "__main__":
    main()
