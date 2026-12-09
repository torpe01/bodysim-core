"""
probe_compound.py — calls GET /probe-compound and prints:
  A) every parameter (value, unit, formula?) in the compound container, the
     Undefined Liver metabolism process, CYP3A4, the hepatic clearance
     process, the tubular secretion process and the IV application
  B) total CL for baseline / TS=0 / TS=0 + GFR fraction=0 on the
     unmodified Aciclovir template

Runs 3 throwaway simulations. Does not touch /simulate. Safe to re-run.

Run from bodysim_engine/:
    python probe_compound.py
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
    print("Starting OSP service (compound / hidden-process probe)...")
    client = OSPClient()
    try:
        r = requests.get(f"{client.base}/probe-compound", timeout=600)
        r.raise_for_status()
        d = r.json()

        for group, params in d.get("structure", {}).items():
            print(f"\n=== A. {group} ({len(params)} parameters) ===")
            if not params:
                print("  (none found)")
            for p in params:
                line = (f"  {p.get('path')}\n"
                        f"    value={fmt(p.get('value'))}  unit={p.get('unit')}  "
                        f"is_formula={p.get('is_formula')}")
                if p.get("formula") not in (None, "NA"):
                    line += f"\n    formula: {p.get('formula')}"
                print(line)

        print("\n=== B. Functional runs (Aciclovir template, own IV dose) ===")
        print(f"  {'run':<46} {'CL L/h':>9} {'t1/2 h':>9} {'%extrap':>8} {'Cend/Cmax':>10}")
        for run in d.get("functional_runs", []):
            if "error" in run:
                print(f"  {run.get('label'):<46} ERROR: {run['error']}")
                continue
            print(f"  {run.get('label'):<46} {fmt(run.get('total_cl_l_h')):>9} "
                  f"{fmt(run.get('t_half_h')):>9} {fmt(run.get('pct_auc_extrapolated'), 3):>8} "
                  f"{fmt(run.get('c_end_over_cmax')):>10}")
        print("\nPaste this entire output back.")
    finally:
        client.stop()


if __name__ == "__main__":
    main()
