"""
test_caffeine_bridge.py — FIRST TASK: connect admet.py to the OSP bridge
for the first real (non-template) drug.

Run from the repo root (bodysim_engine/ must be a sibling or on sys.path),
inside your Codespaces environment where R / .NET / ospsuite are installed:

    export DOTNET_ROOT=$HOME/.dotnet
    export PATH=$PATH:$HOME/.dotnet
    python bodysim_engine/test_caffeine_bridge.py

This does NOT run in this chat sandbox — it needs the plumber.R / PK-Sim
stack from your devcontainer. Written to drop straight into your repo.
"""

import sys
import os

# admet.py uses relative imports (e.g. "from .physiology import ...") because
# it lives inside the engine/ package. It must be imported as engine.admet,
# NOT loaded standalone from inside engine/ — that's what broke the first run.
sys.path.insert(0, os.path.dirname(__file__))   # repo root: bodysim_engine/

from engine.admet import build_drug_profile     # noqa: E402  (Layer 1 — core IP)
from osp_client import OSPClient                # noqa: E402  (Layer 2 — bridge)

# ── Test drug: Caffeine ──────────────────────────────────────────────────
# KNOWN LIMITATION: build_drug_profile() does not output p_eff / peff_cms
# (admet.py has no permeability field in its returned profile dict), so
# osp_client._map_to_osp_params() always falls back to a default 1e-5 cm/s
# unless the drug dict explicitly carries peff_cms. Until admet.py is
# refactored to predict this, we hardcode the literature value from
# reference_pk.py per drug. Do NOT treat this as admet.py output — it is a
# manual override for this test only.
CAFFEINE = dict(
    name="Caffeine",
    logp=-0.07,
    fup=0.64,
    mw=194.2,
    pka=0.52,            # matches reference_pk.py fixture (no effect on
                          # OSP result for a neutral drug, kept for consistency)
    drug_type="neutral",
)
PEFF_CMS_OVERRIDE = 1.7e-5   # hardcoded from reference_pk.py — see limitation above
DOSE_MG = 200
T_END_H = 24.0

# Clinical reference values (from literature, per session prompt)
REF_CMAX = 1.94   # mg/L
REF_AUC  = 15.5   # mg/L·h
REF_THALF = 5.0   # h

FOLD_LO, FOLD_HI = 0.5, 2.0   # industry-standard 2-fold acceptance window


def main():
    # Step 1 & 2 — profile the drug via admet.py
    print("1. Building drug profile via admet.py ...")
    profile = build_drug_profile(**CAFFEINE)
    # Fix 1: admet.py has no p_eff/peff_cms output — override explicitly so
    # osp_client doesn't silently fall back to its generic 1e-5 default.
    profile["peff_cms"] = PEFF_CMS_OVERRIDE
    print(f"   CLint={profile['CLint']:.3f} L/h  CLrenal={profile['CLrenal']:.3f} L/h  "
          f"ka={profile['ka']:.3f} h^-1  F={profile['F']:.3f}  Rb={profile['Rb']:.3f}  "
          f"peff_cms={profile['peff_cms']:.2e} (hardcoded override)")

    # Step 3 — pass to osp_client.simulate()
    print("\n2. Starting OSP bridge (plumber.R + PK-Sim) ...")
    client = OSPClient()
    try:
        print("\n3. Running simulation ...")
        result = client.simulate(
            drug=profile,
            dose_mg=DOSE_MG,
            route="oral",
            t_end_h=T_END_H,
        )

        if result.get("status") != "success":
            print(f"   [FAIL] Simulation error: {result.get('error')}")
            sys.exit(1)

        nca = result.get("nca", {})
        pred_cmax = nca.get("cmax_mg_l")
        pred_auc = nca.get("auc_mg_l_h")
        pred_thalf = nca.get("t_half_h")
        pred_cmax = pred_cmax[0] if isinstance(pred_cmax, list) else pred_cmax
        pred_auc = pred_auc[0] if isinstance(pred_auc, list) else pred_auc

        # Step 4 — print predicted values
        print(f"\n4. Predicted:  Cmax={pred_cmax:.3f} mg/L   AUC={pred_auc:.3f} mg/L*h"
              + (f"   t1/2={pred_thalf:.2f} h" if pred_thalf else ""))

        # Step 5 — fold error vs reference
        cmax_fold = pred_cmax / REF_CMAX
        auc_fold = pred_auc / REF_AUC
        print(f"\n5. Fold error vs clinical reference:")
        print(f"   Cmax: pred={pred_cmax:.3f}  obs={REF_CMAX}  fold={cmax_fold:.2f}")
        print(f"   AUC : pred={pred_auc:.3f}  obs={REF_AUC}  fold={auc_fold:.2f}")

        # Step 6 — pass/fail vs 2-fold criterion
        cmax_pass = FOLD_LO <= cmax_fold <= FOLD_HI
        auc_pass = FOLD_LO <= auc_fold <= FOLD_HI
        overall_pass = cmax_pass and auc_pass

        print(f"\n6. 2-fold criterion (0.5x - 2.0x):")
        print(f"   Cmax: {'PASS' if cmax_pass else 'FAIL'}")
        print(f"   AUC : {'PASS' if auc_pass else 'FAIL'}")
        print(f"   OVERALL: {'PASS' if overall_pass else 'FAIL'}")

    finally:
        client.stop()


if __name__ == "__main__":
    main()