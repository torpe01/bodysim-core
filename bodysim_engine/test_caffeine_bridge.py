"""
test_caffeine_bridge.py — TEST A vs TEST B for the admet.py -> OSP bridge.

TEST A — Calibrated inputs (reference_pk.py overrides)
  Isolates: is the OSP bridge / PK-Sim physics correct?
  build_drug_profile() is called with the literature-calibrated
  cl_systemic / clrenal / ka / F / p_eff values straight out of
  REFERENCE_PK["Caffeine"]. Run this first.

TEST B — Fully predicted inputs (admet.py alone, no overrides)
  Isolates: how good is admet.py's own ML/QSPR prediction, end-to-end?
  Only SMILES + logp + fup + mw + pka + drug_type are passed; CLint,
  CLrenal, ka, F, and permeability all come from admet.py's own models
  (or its defaults, in the case of permeability — see limitation note).
  Only run this once TEST A passes; don't mix the two questions.

Run from the repo root (bodysim_engine/) inside your Codespaces env:

    export DOTNET_ROOT=$HOME/.dotnet
    export PATH=$PATH:$HOME/.dotnet
    python test_caffeine_bridge.py
"""

import sys
import os

# admet.py uses relative imports (e.g. "from .physiology import ...") because
# it lives inside the engine/ package, so it must be imported as engine.admet,
# not loaded standalone.
sys.path.insert(0, os.path.dirname(__file__))   # repo root: bodysim_engine/

from engine.admet import build_drug_profile                # noqa: E402
from engine.validation.reference_pk import REFERENCE_PK    # noqa: E402
from osp_client import OSPClient                            # noqa: E402

DRUG_NAME = "Caffeine"
REF = REFERENCE_PK[DRUG_NAME]

# Ground truth pulled straight from reference_pk.py — no hand-typed numbers.
DOSE_MG = REF["dose"]      # 100 mg (NOT 200 — earlier runs used the wrong dose)
ROUTE = REF["route"]       # "oral"
T_END_H = 24.0
REF_CMAX = REF["cmax"]     # 1.94 mg/L
REF_AUC = REF["auc"]       # 15.5 mg/L*h

FOLD_LO, FOLD_HI = 0.5, 2.0   # industry-standard 2-fold acceptance window

# KNOWN LIMITATION: build_drug_profile() does not output p_eff / peff_cms
# on its own — admet.py has no permeability prediction in its returned
# profile dict, so osp_client._map_to_osp_params() silently falls back to
# a generic 1e-5 cm/s unless a p_eff/peff_cms key is explicitly present.
# TEST A supplies the literature p_eff via REFERENCE_PK (passed straight
# through build_drug_profile's **kwargs, picked up automatically). TEST B
# deliberately does NOT override it, so it honestly reflects what admet.py
# alone currently produces (i.e. the generic default, gap included).


def iv_clearance_check(client, profile, label):
    """Same inputs given IV on BodySim's IV template: only IV can show
    target-vs-achieved clearance. Not scored against the oral reference."""
    result = client.simulate(drug=profile, dose_mg=DOSE_MG, route="iv", t_end_h=T_END_H)
    cc = result.get("clearance_check", {})
    print(f"\n--- {label} ---")
    if result.get("status") != "success":
        print(f"   [FAIL] Simulation error: {result.get('error')}")
        return
    print(f"   Template: {result.get('template')}  route: {result.get('route')}")
    print(f"   Clearance check: target={cc.get('cl_target_l_h')} L/h  "
          f"achieved={cc.get('cl_achieved_l_h')} L/h  "
          f"ratio={cc.get('ratio_achieved_over_target')}")


def run_simulation(client, profile, label):
    print(f"\n--- {label}: {DRUG_NAME} ---")
    print(f"   CLint={profile.get('CLint', float('nan')):.3f} L/h  "
          f"CLrenal={profile.get('CLrenal', float('nan')):.3f} L/h  "
          f"ka={profile.get('ka', float('nan')):.3f} h^-1  "
          f"F={profile.get('F', float('nan')):.3f}  "
          f"Rb={profile.get('Rb', float('nan')):.3f}  "
          f"p_eff/peff_cms={profile.get('p_eff', profile.get('peff_cms', 'DEFAULT (1e-5, no override)'))}")

    result = client.simulate(drug=profile, dose_mg=DOSE_MG, route=ROUTE, t_end_h=T_END_H)

    if result.get("status") != "success":
        print(f"   [FAIL] Simulation error: {result.get('error')}")
        return False

    nca = result.get("nca", {})
    pred_cmax = nca.get("cmax_mg_l")
    pred_auc = nca.get("auc_mg_l_h")
    pred_thalf = nca.get("t_half_h")
    pred_cmax = pred_cmax[0] if isinstance(pred_cmax, list) else pred_cmax
    pred_auc = pred_auc[0] if isinstance(pred_auc, list) else pred_auc

    print(f"   Predicted: Cmax={pred_cmax:.3f} mg/L  AUC={pred_auc:.3f} mg/L*h"
          + (f"  t1/2={pred_thalf:.2f} h" if pred_thalf else ""))

    cmax_fold = pred_cmax / REF_CMAX
    auc_fold = pred_auc / REF_AUC
    cmax_pass = FOLD_LO <= cmax_fold <= FOLD_HI
    auc_pass = FOLD_LO <= auc_fold <= FOLD_HI
    overall = cmax_pass and auc_pass

    print(f"   Fold vs obs (Cmax={REF_CMAX}, AUC={REF_AUC} @ {DOSE_MG}mg {ROUTE}):")
    print(f"     Cmax fold={cmax_fold:.2f}  [{'PASS' if cmax_pass else 'FAIL'}]")
    print(f"     AUC  fold={auc_fold:.2f}  [{'PASS' if auc_pass else 'FAIL'}]")
    print(f"   OVERALL: {'PASS' if overall else 'FAIL'}")

    print(f"   Template: {result.get('template')}  route: {result.get('route')}")
    cc = result.get("clearance_check", {})
    if result.get("route") == "iv":
        print(f"   Clearance check: target={cc.get('cl_target_l_h')} L/h  "
              f"achieved={cc.get('cl_achieved_l_h')} L/h  "
              f"ratio={cc.get('ratio_achieved_over_target')}")
    else:
        print(f"   Clearance (oral): target={cc.get('cl_target_l_h')} L/h  "
              f"apparent CL/F={cc.get('cl_over_f_l_h')} L/h  (equals CL only if F=1)")
    ab = result.get("absorption") or {}
    if ab:
        print(f"   Absorption: fraction absorbed into gut wall = "
              f"{ab.get('fraction_absorbed_into_mucosa')}")
    for w in result.get("warnings", []):
        print(f"   [BRIDGE] {w}")
    return overall


def main():
    client = OSPClient()
    try:
        # ── TEST A — calibrated inputs (bridge/physics validation) ──────
        profile_a = build_drug_profile(
            name=DRUG_NAME,
            **{k: v for k, v in REF.items() if k not in ("dose", "route", "cmax", "auc")},
        )
        pass_a = run_simulation(client, profile_a, "TEST A (calibrated)")
        iv_clearance_check(client, profile_a, "TEST A inputs given IV (clearance check only, not scored)")

        # ── TEST B — admet.py alone, no overrides ────────────────────────
        if not pass_a:
            print("\nTEST A did not pass — running TEST B anyway for visibility, "
                  "but per the validation plan, treat TEST A as the priority fix.")

        profile_b = build_drug_profile(
            name=DRUG_NAME,
            logp=REF["logp"],
            fup=REF["fup"],
            mw=REF["mw"],
            pka=REF["pka"],
            drug_type=REF["drug_type"],
            smiles=REF["smiles"],
        )
        run_simulation(client, profile_b, "TEST B (admet.py predicted, no overrides)")

    finally:
        client.stop()


if __name__ == "__main__":
    main()