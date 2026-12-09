# BodySim — Session 2 Handoff (OSP Bridge Debugging)

Date: 2026-10-05. Read this first, then look at the uploaded code files.

## 1. What BodySim is (short)

Python PBPK platform. SMILES -> drug properties -> PK-Sim simulation -> C(t), Cmax, AUC, t1/2.

```
admet.py (build_drug_profile)  ->  osp_client.py (HTTP POST /simulate)
   ->  plumber.R (R REST, port 8000)  ->  ospsuite-R 12.4.3 / PK-Sim  ->  C(t), Cmax, AUC
```

Environment: GitHub Codespaces (Debian), Python 3.11, R 4.5.0, .NET 8 at $HOME/.dotnet.
Before running anything: `export DOTNET_ROOT=$HOME/.dotnet; export PATH=$PATH:$HOME/.dotnet`

Repo layout (`/workspaces/bodysim-core/bodysim_engine/`):
- `engine/admet.py`, `engine/validation/reference_pk.py` (REFERENCE_PK dict, 23+ drugs)
- `osp_client.py`, `osp_service/plumber.R`, `test_bridge.py`
- run scripts from `bodysim_engine/`; import admet as `from engine.admet import build_drug_profile` (it uses relative imports).

Validation standard: predicted Cmax AND AUC within 2-fold (0.5x-2.0x) of observed; target >80% of drugs.

## 2. Test philosophy agreed this session

- **TEST A** = calibrated inputs from `REFERENCE_PK` (cl_systemic, clrenal, ka, F, p_eff). Isolates: is the bridge/physics correct? Run first.
- **TEST B** = admet.py predictions only (SMILES, logp, fup, mw, pka, drug_type). Benchmarks admet.py's ML quality. Only meaningful after TEST A is trustworthy.
- Do not mix the two. TEST A and TEST B giving identical output = proof inputs are not reaching the simulation.

## 3. Findings (in order discovered)

1. **Import error**: `admet.py` has `from .physiology import ...`; must import as `engine.admet`.
2. **admet.py outputs no `p_eff`/`peff_cms`**. osp_client silently falls back to 1e-5 cm/s. Known limitation, not fixed. `REFERENCE_PK` entries carry `p_eff`, which passes through `build_drug_profile(**kwargs)` into the profile and is picked up by osp_client.
3. **Caffeine reference data (REFERENCE_PK["Caffeine"])**: dose = **100 mg oral** (the original starter prompt said 200 mg — wrong), p_eff = **2.5e-5** (1.7e-5 was Paracetamol's old value), pka = 0.52, cl_systemic = 5.35 L/h (resolved to CLint = 8.91 L/h), clrenal = 0.3, ka = 1.8, F = 0.99, cmax = 1.94 mg/L, auc = 15.5 mg/L·h. Test A call: `build_drug_profile(name="Caffeine", **{k:v for k,v in REF.items() if k not in ("dose","route","cmax","auc")})`.
4. **Original plumber.R never applied dose or clearance.** `dose_mg` was parsed and never used; CLint/CLrenal/ka/F were never even sent by osp_client. Aciclovir "passed" only because its dose equals the template's built-in 250 mg IV dose.
5. **The template's only dosing event is IV**: `Events|IV 250mg 10min|Application_1|ProtocolSchemaItem|Dose`. There is NO oral application. Every run so far is an IV infusion regardless of `route`. Oral drugs (Caffeine) cannot be fairly compared to oral clinical references until an oral application is built.
6. **Dose parameter unit is `kg`** (found via a [DOSE DEBUG] log). Correct value = `dose_mg / 1e6`. My earlier µmol assumption caused the ~4.5-million-fold blowup (Cmax 67,459,528 mg/L for Aciclovir). Setting `DosePerBodyWeight`/`DosePerBodySurfaceArea` was NOT the cause. **Fixed and verified**: Aciclovir back to 6/6 (Cmax 15.19, fold 1.01; AUC 15.35, fold 1.02; `value_actually_set=0.00025`).
7. **ospsuite-R wildcard syntax**: `**` must be its own path segment. Correct recursive keyword search: `"**|*keyword*"` (not `"**keyword**"`).
8. **After dose fix, Caffeine TEST A**: Cmax 4.82 (fold 2.48, FAIL), AUC 7.33 (fold 0.47, FAIL), t1/2 2.39 h. TEST B is **identical** -> CLint/CLrenal/ka/F/peff are still not affecting the simulation. (peff/ka/F cannot matter for an IV event anyway.)
9. A "stale process" scare turned out to be the repo's plumber.R having been reverted by the user, not a zombie process. Check with `grep -n "DOSE_PARAM_PATH" osp_service/plumber.R` and `lsof -i :8000`.
10. VS Code "requests could not be resolved" is a Pylance interpreter warning only; runtime works.

## 4. Clearance probe results (read-only, from `probe_clearance.py`)

| Label | Path | Value | Unit |
|---|---|---|---|
| hepatic specific clearance | `Aciclovir-Total Hepatic Clearance-Test\|Specific clearance` | 0 | 1/min |
| hepatic plasma clearance | `Aciclovir-Total Hepatic Clearance-Test\|Plasma clearance` | 0 | l/min/kg |
| renal GFR fraction | `Neighborhoods\|Kidney_pls_Kidney_ur\|Aciclovir\|Glomerular Filtration-GFR-Aciclovir\|GFR fraction` | 1 | (dimensionless) |
| kidney GFR | `Organism\|Kidney\|GFR` | 0.1087 | l/min |
| kidney GFR (specific) | `Organism\|Kidney\|GFR (specific)` | 0.266 | l/min/kg organ |

**Renal plan (hypothesis, NOT yet verified):** GFR fraction is a multiplier, so
`GFR_fraction = CLrenal[L/h] / 60 / (GFR * fup)`. For Caffeine: 0.3/60/(0.1087*0.64) ≈ 0.072. Verify the model really computes CLrenal = GFR x fup x fraction before trusting it (e.g. probe, or run IV Aciclovir and compare renal clearance).

**Hepatic plan (unresolved):** `Specific clearance` is a rate (1/min), not L/h, and both values are 0 in the template. Calibration probe written: `calibrate_hepatic.py` + `GET /calibrate-hepatic-clearance?test_value=X` sets Specific clearance to 1.0 then 2.0 and reads back Plasma clearance to check linearity and derive a conversion factor. **NOT YET RUN.** Caveats: Plasma clearance may not recompute without a simulation run; the "Test" container may be a placeholder, so the real hepatic route might need a proper enzyme reaction instead.

## 5. Files changed / created this session

- `plumber.R` (latest): kg dose fix with `[DOSE DEBUG]` log, exact `DOSE_PARAM_PATH`, `warnings` array in response, best-effort CLint/CLrenal mapping with explicit warnings (patterns are likely wrong and should be replaced), ka/F deliberately NOT applied, plus endpoints `GET /params?keyword=`, `GET /probe-clearance`, `GET /calibrate-hepatic-clearance`.
- `osp_client.py` (updated): payload now also sends `clint_l_h`, `clrenal_l_h`, `ka_h`, `f_oral` when present. **Check the repo copy has this**; the copy uploaded most recently was the original.
- `test_caffeine_bridge.py`: runs TEST A then TEST B from REFERENCE_PK, prints bridge warnings.
- `diagnose_bridge.py`, `probe_clearance.py`, `calibrate_hepatic.py`: read-only diagnostics.
- `test_bridge.py` (user's): needs `for w in result.get("warnings", []): info(f"[BRIDGE] {w}")` after the t1/2 line to show warnings. Also has the bad `from osp_client.py import OSPClient` line (caught by fallback; cosmetic).

## 6. Known limitations / open items

- CLint/CLrenal not yet applied (current blocker); ka/F intentionally not applied (reference_pk notes a p_eff + ka double-count for Aciclovir).
- No oral application in template -> route is always IV in practice.
- `t_end_h` is sent but never applied in plumber.R (duration comes from the template; outputs were 491 points / 24 h).
- p_eff not predicted by admet.py; fu_tissue uses fup x 1.5 (should be Berezhkovskiy 2004); RDKit MorganGenerator deprecation warnings; OATP unit conversion incomplete; Phase II (SULT/UGT) not mapped; per-CYP routing not done.
- test_bridge.py uses a 3x tolerance; the real criterion is 2x.

## 7. Agreed plan / order

1. Run `calibrate_hepatic.py`, interpret result.
2. Apply renal (GFR fraction) + hepatic fixes together; each verified with a read-back/log, not assumed. Re-run TEST A and TEST B — they must now DIFFER.
3. Build a real oral application event (so oral references are comparable).
4. Verify one patient, IV and oral, individually.
5. Then wire `population.py`: same virtual patients run IV then oral to compare routes across demographics (user's idea; deliberately deferred until 1-4 are solid).
6. Then `validate_osp.py` (all REFERENCE_PK drugs, TEST A mode first), dose/route handling, enzyme routing, web frontend.

## 8. Working rules that paid off

- Probe/log the real value and unit before writing any conversion. Never guess units.
- One change at a time; re-run Aciclovir (`test_bridge.py`, must stay 6/6) after every plumber.R change as a regression check.
- Bit-for-bit identical results across different inputs = inputs are not reaching the simulation.
- Claude's sandbox has no R/.NET/PK-Sim: Claude cannot run the bridge. The user runs everything in Codespaces and pastes output back.
