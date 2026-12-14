"""
test_quick.py — fast CI checks for the OSP bridge. No R / PK-Sim needed.

Run locally from bodysim_engine/:
    pytest -v tests/test_quick.py

B. Translator: every REFERENCE_PK drug goes admet.py -> osp_client.py
   (the request sent to the simulator) without crashing, and the request
   has the fields plumber.R expects, as real finite numbers.
C. Fixed answers: conversions and mappings checked against values already
   verified by hand / by the real simulator in Session 2.
   (Unit conversions written in R are checked by tests/test_r_conversions.R.)
G. Revert guard: plumber.R still contains every verified fix. Session 2 once
   lost all fixes because an old plumber.R silently came back.
"""

import math
import os
import sys

import pytest

ENGINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE_ROOT)

from engine.admet import build_drug_profile               # noqa: E402
from engine.validation.reference_pk import REFERENCE_PK   # noqa: E402
from osp_client import OSPClient                           # noqa: E402

to_request = OSPClient._map_to_osp_params
PLUMBER_R = os.path.join(ENGINE_ROOT, "osp_service", "plumber.R")
VALID_TYPES = {"neutral", "acidic", "basic", "zwitterion"}
NOT_INPUTS = ("dose", "route", "cmax", "auc")   # observed results, not drug inputs


def profile_test_a(name):
    """Same call test_caffeine_bridge.py uses for TEST A."""
    ref = REFERENCE_PK[name]
    return build_drug_profile(name=name, **{k: v for k, v in ref.items() if k not in NOT_INPUTS})


def is_real_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ── B. Translator ────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", sorted(REFERENCE_PK))
def test_B_every_drug_translates_to_a_valid_request(name):
    ref = REFERENCE_PK[name]
    req = to_request(profile_test_a(name), ref["dose"], 24.0)

    for key in ("drug_name", "drug_type", "logp", "fup", "mw", "pka_acid",
                "pka_base", "peff_cms", "rb", "dose_mg", "t_end_h"):
        assert key in req, f"{name}: request is missing '{key}'"

    for key in ("logp", "fup", "mw", "pka_acid", "pka_base", "peff_cms", "rb",
                "dose_mg", "t_end_h", "clint_l_h", "clrenal_l_h", "cl_hepatic_l_h"):
        if key in req:
            assert is_real_number(req[key]), f"{name}: '{key}'={req[key]!r} is not a finite number"

    assert req["drug_type"] in VALID_TYPES, f"{name}: unknown drug_type {req['drug_type']!r}"
    assert 0 < req["fup"] <= 1, f"{name}: fup={req['fup']} must be in (0, 1]"
    assert req["mw"] > 0 and req["dose_mg"] > 0 and req["peff_cms"] > 0
    assert req.get("cl_hepatic_l_h", 0) >= 0 and req.get("clrenal_l_h", 0) >= 0


# ── C. Fixed answers ─────────────────────────────────────────────────────

def test_C_caffeine_clearance_round_trip():
    # reference_pk: cl_systemic 5.35 L/h -> admet.py CLint 8.91 -> back to 5.35
    # (the value TEST A sent to PK-Sim in the verified Session 2 run)
    req = to_request(profile_test_a("Caffeine"), 100, 24.0)
    assert req["clint_l_h"] == pytest.approx(8.907, abs=0.01)
    assert req["cl_hepatic_l_h"] == pytest.approx(5.35, abs=0.01)
    assert req["clrenal_l_h"] == pytest.approx(0.3)


@pytest.mark.parametrize("name", sorted(n for n, r in REFERENCE_PK.items() if "cl_systemic" in r))
def test_C_hepatic_clearance_round_trip_all_drugs(name):
    # For every drug given as a literature clearance, what we send to PK-Sim
    # must equal that literature value (forward well-stirred undoes reverse).
    req = to_request(profile_test_a(name), REFERENCE_PK[name]["dose"], 24.0)
    assert req["cl_hepatic_l_h"] == pytest.approx(REFERENCE_PK[name]["cl_systemic"], rel=1e-3)


def test_C_hepatic_clearance_formula():
    # forward well-stirred: Q*fu*CLint / (Q + fu*CLint), Q = 87 L/h
    req = to_request({"name": "X", "fup": 0.5, "CLint": 10.0}, 100, 24.0)
    assert req["cl_hepatic_l_h"] == pytest.approx(87 * 5 / 92)


def test_C_no_clint_means_no_hepatic_clearance_sent():
    req = to_request({"name": "X", "fup": 0.5}, 100, 24.0)
    assert "cl_hepatic_l_h" not in req and "clint_l_h" not in req


@pytest.mark.parametrize("drug_type, pka, expect_acid, expect_base", [
    ("neutral",    0.52,                         0.0,  0.0),
    ("acidic",     4.91,                         4.91, 0.0),
    ("basic",      9.42,                         0.0,  9.42),
    ("zwitterion", {"acid": 6.09, "base": 8.74}, 6.09, 8.74),   # dict form (Session 2 crash)
    ("zwitterion", [2.68, 7.40],                 2.68, 7.40),   # list form
])
def test_C_pka_routing(drug_type, pka, expect_acid, expect_base):
    req = to_request({"name": "X", "drug_type": drug_type, "pka": pka}, 100, 24.0)
    assert req["drug_type"] == drug_type
    assert req["pka_acid"] == pytest.approx(expect_acid)
    assert req["pka_base"] == pytest.approx(expect_base)


def test_C_defaults_when_values_missing():
    req = to_request({"name": "X"}, 100, 24.0)
    assert req["peff_cms"] == pytest.approx(1e-5)   # documented fallback
    assert req["rb"] == pytest.approx(1.0)
    assert req["dose_mg"] == pytest.approx(100.0)


def test_C_route_and_template_are_sent():
    req = to_request({"name": "X"}, 100, 24.0, route="oral")
    assert req["route"] == "oral" and "template" not in req
    req = to_request({"name": "X"}, 100, 24.0, route="iv", template="aciclovir")
    assert req["route"] == "iv" and req["template"] == "aciclovir"
    req = to_request({"name": "X"}, 100, 24.0)          # old callers: neither sent
    assert "route" not in req and "template" not in req


# ── H. Template files match what plumber.R expects ───────────────────────

TEMPLATE_DIR = os.path.join(ENGINE_ROOT, "osp_service", "templates")


@pytest.mark.parametrize("fname, must_contain", [
    ("bodysim_iv.pkml",   ["BodySimDrug", "IV 100 mg 10 min", "Total Hepatic Clearance-BodySim",
                           "Glomerular Filtration-BodySim-BodySimDrug"]),
    ("bodysim_oral.pkml", ["BodySimDrug", "PO 100 mg", "Oral solution", "Total Hepatic Clearance-BodySim",
                           "Glomerular Filtration-BodySim-BodySimDrug"]),
])
def test_H_template_file_has_the_names_plumber_uses(fname, must_contain):
    path = os.path.join(TEMPLATE_DIR, fname)
    assert os.path.exists(path), f"{fname} missing — rebuild with templates/build_templates.R"
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    for name in must_contain:
        assert name in text, f"{fname} no longer contains '{name}' (template rebuilt with other names?)"
    assert "TS-" not in text or "Renal Clearances" not in text, f"{fname} has tubular secretion"


# ── G. Revert guard ──────────────────────────────────────────────────────

REQUIRED_IN_PLUMBER = {
    "exact IV dose path": "Events|IV 250mg 10min|Application_1|ProtocolSchemaItem|Dose",
    "dose mg -> kg (unit verified as kg)": "dose_mg / 1e6",
    "tubular secretion switched off": "Renal Clearances-TS-Aciclovir|Tubular secretion",
    "GFR fraction path": "Glomerular Filtration-GFR-Aciclovir|GFR fraction",
    "hepatic input is Plasma clearance": "|Plasma clearance",
    "hepatic fu copy updated": "|Fraction unbound (experiment)",
    "hepatic logP copy updated": "|Lipophilicity (experiment)",
    "hepatic body weight copy used": "|Body weight",
    "compound type set per pKa slot": "Compound type ",
    "clearance check in response": "clearance_check",
    "template table (route -> template)": "TEMPLATES <- list(",
    "oral template file": "bodysim_oral.pkml",
    "IV template file": "bodysim_iv.pkml",
    "oral dose path": "Events|PO 100 mg|Oral solution|Application_1|ProtocolSchemaItem|Dose",
    "oral absorption reported": "absorbed_path_for",
}


@pytest.mark.parametrize("label", sorted(REQUIRED_IN_PLUMBER))
def test_G_plumber_still_contains_verified_fix(label):
    with open(PLUMBER_R, encoding="utf-8") as f:
        text = f.read()
    assert REQUIRED_IN_PLUMBER[label] in text, (
        f"plumber.R no longer contains the '{label}' fix "
        f"({REQUIRED_IN_PLUMBER[label]!r}). Was an old plumber.R restored?")
