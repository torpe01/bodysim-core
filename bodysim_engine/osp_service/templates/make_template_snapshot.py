"""
make_template_snapshot.py — writes bodysim_template.json, a PK-Sim project
snapshot (plain JSON) describing BodySim's own simulation templates.

Why: ospsuite-R 12.4.3 cannot add a dosing event to a loaded simulation, and
the only full template it ships (Aciclovir.pkml) is IV-only. PK-Sim CAN build
complete simulations from a snapshot (ospsuite::runSimulationsFromSnapshot,
exportPKML = TRUE), so this file defines exactly what BodySim needs and
nothing else:

  * one generic compound "BodySimDrug" (neutral; every property is
    overwritten per request by plumber.R, like the Aciclovir template today)
  * only the elimination routes plumber.R controls:
      - Total Hepatic Clearance  (PK-Sim process "LiverClearance";
        input "Plasma clearance", the knob verified in Session 2)
      - Glomerular Filtration    (input "GFR fraction")
    No tubular secretion, no enzymes, no transporters, no binding sites:
    nothing Aciclovir-specific can leak into other drugs again.
  * one healthy adult (European ICRP 2002, male, 30 y, fixed seed)
  * two simulations, identical except the dosing:
      bodysim_iv    100 mg IV infusion over 10 min  (same shape as Aciclovir)
      bodysim_oral  100 mg oral solution (drug already dissolved)
  * distribution method "PK-Sim Standard" — the same method the Aciclovir
    template uses, so IV results stay comparable.

Every name below was checked against PK-Sim's own database
(src/Db/PKSimDB.sqlite, tab_processes / tab_calculation_methods) and against
the OSP model library's Midazolam snapshot, which uses the same format.

Run (no PK-Sim needed, just writes the JSON):
    python make_template_snapshot.py
Then build the .pkml templates in Codespaces:
    Rscript build_templates.R
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bodysim_template.json")

COMPOUND = "BodySimDrug"
INDIVIDUAL = "BodySim Adult"
DATA_SOURCE = "BodySim"
CALC_METHODS = [
    "Cellular partition coefficient method - PK-Sim Standard",
    "Cellular permeability - PK-Sim Standard",
]
DOSE_MG = 100.0


def p(name, value, unit=None):
    d = {"Name": name, "Value": value, "ValueOrigin": {}}
    if unit:
        d["Unit"] = unit
    return d


def alternative(name, *params, species=None):
    d = {"Name": name, "Parameters": list(params)}
    if species:
        d["Species"] = species
    return d


compound = {
    "Name": COMPOUND,
    "IsSmallMolecule": True,
    "PlasmaProteinBindingPartner": "Albumin",
    # Placeholder values — plumber.R overwrites all of these per request.
    "Lipophilicity": [alternative("Default", p("Lipophilicity", 1.0, "Log Units"))],
    "FractionUnbound": [alternative(
        "Default", p("Fraction unbound (plasma, reference value)", 0.5), species="Human")],
    # High solubility so an oral solution never precipitates in the gut.
    "Solubility": [alternative(
        "Default", p("Solubility at reference pH", 10.0, "mg/ml"), p("Reference pH", 7.0))],
    "IntestinalPermeability": [alternative(
        "Default", p("Specific intestinal permeability (transcellular)", 6e-4, "cm/min"))],
    "PkaTypes": [],   # neutral; plumber.R sets Compound type + pKa per slot
    "Processes": [
        {
            "InternalName": "LiverClearance",          # = "Total Hepatic Clearance"
            "DataSource": DATA_SOURCE,
            "Species": "Human",
            "Parameters": [p("Plasma clearance", 0.0, "l/min/kg")],
        },
        {
            "InternalName": "GlomerularFiltration",    # = "Glomerular Filtration"
            "DataSource": DATA_SOURCE,
            "Species": "Human",
            "Parameters": [p("GFR fraction", 1.0)],
        },
    ],
    "CalculationMethods": CALC_METHODS,
    "Parameters": [p("Molecular weight", 200.0, "g/mol")],
}

individual = {
    "Name": INDIVIDUAL,
    "Seed": 20261211,
    "OriginData": {
        "CalculationMethods": ["SurfaceAreaPlsInt_VAR1", "Body surface area - Mosteller"],
        "Species": "Human",
        "Population": "European_ICRP_2002",
        "Gender": "MALE",
        "Age": {"Value": 30.0, "Unit": "year(s)"},
    },
    "ExpressionProfiles": [],
    "Parameters": [],
}

protocol_iv = {
    "Name": "IV 100 mg 10 min",
    "ApplicationType": "Intravenous",
    "DosingInterval": "Single",
    "Parameters": [p("Start time", 0.0, "h"), p("InputDose", DOSE_MG, "mg"),
                   p("Infusion time", 10.0, "min")],
}

protocol_oral = {
    "Name": "PO 100 mg",
    "ApplicationType": "Oral",
    "DosingInterval": "Single",
    "Parameters": [p("Start time", 0.0, "h"), p("InputDose", DOSE_MG, "mg"),
                   p("Volume of water/body weight", 3.5, "ml/kg")],
}

formulation = {"Name": "Oral solution", "FormulationType": "Formulation_Dissolved"}

output_schema = [
    {"Parameters": [p("Start time", 0.0, "h"), p("End time", 2.0, "h"), p("Resolution", 20.0, "pts/h")]},
    {"Parameters": [p("Start time", 2.0, "h"), p("End time", 24.0, "h"), p("Resolution", 4.0, "pts/h")]},
]

PLASMA = f"Organism|PeripheralVenousBlood|{COMPOUND}|Plasma (Peripheral Venous Blood)"


def simulation(name, protocol_name, formulations):
    proto = {"Name": protocol_name}
    if formulations:
        proto["Formulations"] = formulations
    return {
        "Name": name,
        "Model": "4Comp",
        "ObservedData": [],
        "Solver": {},
        "OutputSchema": output_schema,
        "Parameters": [],
        "OutputSelections": [PLASMA],
        "OutputMappings": [],
        "Individual": INDIVIDUAL,
        "Compounds": [{
            "Name": COMPOUND,
            "CalculationMethods": CALC_METHODS,
            "Alternatives": [
                {"AlternativeName": "Default", "GroupName": "COMPOUND_SOLUBILITY"},
                {"AlternativeName": "Default", "GroupName": "COMPOUND_INTESTINAL_PERMEABILITY"},
            ],
            "Processes": [
                {"Name": f"Total Hepatic Clearance-{DATA_SOURCE}", "SystemicProcessType": "Hepatic"},
                {"Name": f"Glomerular Filtration-{DATA_SOURCE}", "SystemicProcessType": "GFR"},
            ],
            "Protocol": proto,
        }],
        "HasResults": False,
    }


snapshot = {
    "Name": "BodySim templates",
    "Version": 81,                 # same snapshot version as the OSP Midazolam model
    "ApplicationName": "PK-Sim",
    "ExpressionProfiles": [],
    "Individuals": [individual],
    "Compounds": [compound],
    "Formulations": [formulation],
    "Protocols": [protocol_iv, protocol_oral],
    "Events": [],
    "Simulations": [
        simulation("bodysim_iv", protocol_iv["Name"], None),
        simulation("bodysim_oral", protocol_oral["Name"],
                   [{"Name": formulation["Name"], "Key": "Formulation"}]),
    ],
    "ParameterIdentifications": [],
    "ObservedData": [],
    "ObservedDataClassifications": [],
    "SimulationClassifications": [],
}

if __name__ == "__main__":
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)
        f.write("\n")
    print(f"wrote {OUT}")
