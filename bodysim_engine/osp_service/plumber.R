# plumber.R — BodySim OSP Bridge REST Service
#
# Wraps ospsuite-R to expose a PK-Sim PBPK simulation as a single REST
# endpoint.  The Aciclovir.pkml bundled with ospsuite is used as a
# structural template; all compound parameters are overwritten at
# runtime from the JSON request body produced by admet.py.
#
# ── CHANGE LOG (this revision) ────────────────────────────────────────────
#  - FIX: dose_mg was parsed but never applied to the simulation — every
#    run used the template's built-in dose. Now discovered + applied via
#    getAllParametersMatching() rather than a hardcoded path, since the
#    exact path can vary by template/route.
#  - FIX: CLint / CLrenal / ka / F were computed by admet.py but never
#    sent to R at all. osp_client.py now sends them; this file attempts
#    to map them onto the template via pattern search, and — critically —
#    returns an explicit "warnings" array in the response when a mapping
#    can't be found, instead of silently ignoring the value like before.
#  - NEW: GET /params — lists every parameter path in the loaded template
#    matching a keyword (Dose, clearance, CYP, etc.) so the exact paths
#    for THIS template can be confirmed instead of guessed.
#
# Start the service:
#   Rscript -e "pr <- plumber::plumb('osp_service/plumber.R'); pr$run(port=8000, host='0.0.0.0')"
#
# POST /simulate   — run simulation, return C(t) + NCA metrics + warnings
# GET  /health     — confirm service is alive
# GET  /params?keyword=Dose — list matching parameter paths in the template

library(plumber)
library(ospsuite)
library(jsonlite)

# ── Constants ────────────────────────────────────────────────────────────────
PKML_TEMPLATE <- system.file("extdata/Aciclovir.pkml", package = "ospsuite")
PLASMA_PATH   <- paste0(
  "Organism|PeripheralVenousBlood|Aciclovir|",
  "Plasma (Peripheral Venous Blood)"
)
DRUG_PREFIX   <- "Aciclovir|"

# ── Simulation templates used by /simulate ───────────────────────────────────
# The request picks one with "template" (explicit) or "route" ("iv"/"oral").
# A request with neither keeps the original Aciclovir template, so older
# callers behave exactly as before. Every path below was read from the real
# template files (Aciclovir: /probe-compound; BodySim: build_templates.R).
#   aciclovir  ospsuite's Aciclovir.pkml, IV 250 mg 10 min. Kept as the
#              regression template for test_bridge.py (6/6).
#   iv / oral  BodySim's own templates, built from templates/bodysim_template.json:
#              generic "BodySimDrug", only hepatic clearance + GFR (no tubular
#              secretion), same adult, 100 mg IV 10 min vs 100 mg oral solution.
# osp_client.py sets BODYSIM_TEMPLATE_DIR to osp_service/templates.
TEMPLATE_DIR <- Sys.getenv("BODYSIM_TEMPLATE_DIR", unset = "")
if (!nzchar(TEMPLATE_DIR)) TEMPLATE_DIR <- file.path(getwd(), "osp_service", "templates")

TEMPLATES <- list(
  aciclovir = list(
    file          = PKML_TEMPLATE,
    drug          = "Aciclovir",
    route         = "iv",
    dose_path     = "Events|IV 250mg 10min|Application_1|ProtocolSchemaItem|Dose",
    hep_proc      = "Aciclovir-Total Hepatic Clearance-Test",
    gfr_frac_path = "Neighborhoods|Kidney_pls_Kidney_ur|Aciclovir|Glomerular Filtration-GFR-Aciclovir|GFR fraction",
    ts_path       = "Neighborhoods|Kidney_pls_Kidney_ur|Aciclovir|Renal Clearances-TS-Aciclovir|Tubular secretion"
  ),
  iv = list(
    file          = file.path(TEMPLATE_DIR, "bodysim_iv.pkml"),
    drug          = "BodySimDrug",
    route         = "iv",
    dose_path     = "Events|IV 100 mg 10 min|Application_1|ProtocolSchemaItem|Dose",
    hep_proc      = "BodySimDrug-Total Hepatic Clearance-BodySim",
    gfr_frac_path = "Neighborhoods|Kidney_pls_Kidney_ur|BodySimDrug|Glomerular Filtration-BodySim-BodySimDrug|GFR fraction",
    ts_path       = NA_character_
  ),
  oral = list(
    file          = file.path(TEMPLATE_DIR, "bodysim_oral.pkml"),
    drug          = "BodySimDrug",
    route         = "oral",
    dose_path     = "Events|PO 100 mg|Oral solution|Application_1|ProtocolSchemaItem|Dose",
    hep_proc      = "BodySimDrug-Total Hepatic Clearance-BodySim",
    gfr_frac_path = "Neighborhoods|Kidney_pls_Kidney_ur|BodySimDrug|Glomerular Filtration-BodySim-BodySimDrug|GFR fraction",
    ts_path       = NA_character_
  )
)
plasma_path_for <- function(drug) paste0("Organism|PeripheralVenousBlood|", drug, "|Plasma (Peripheral Venous Blood)")
absorbed_path_for <- function(drug) paste0("Organism|Lumen|", drug, "|Fraction of oral drug mass absorbed into mucosa")

# ── Null-coalescing operator ─────────────────────────────────────────────────
`%||%` <- function(a, b) if (!is.null(a) && length(a) > 0) a else b

# ── Unit conversion helpers ──────────────────────────────────────────────────

# OSP time axis is in minutes; PK convention uses hours
min_to_h <- function(x) x / 60.0

# OSP concentration is in µmol/L; clinical PK uses mg/L
# C [mg/L] = C [µmol/L] × MW [g/mol] / 1000
umol_to_mgl <- function(x, mw_g_per_mol) x * mw_g_per_mol / 1000.0

# MW: g/mol → kg/µmol (OSP internal unit)
mw_to_osp <- function(mw_g_per_mol) mw_g_per_mol * 1e-9

# Peff: cm/s → dm/min (OSP internal unit for intestinal permeability)
peff_to_osp <- function(peff_cms) peff_cms * 6.0

# mg -> µmol amount, using MW [g/mol]. µmol = (mg / MW[g/mol]) * 1000
mg_to_umol <- function(mg, mw_g_per_mol) (mg / mw_g_per_mol) * 1000.0

# ── NCA helpers ─────────────────────────────────────────────────────────────

trap_auc <- function(t, c) {
  n <- length(t)
  if (n < 2) return(0.0)
  sum(diff(t) * (head(c, -1) + tail(c, -1)) / 2.0, na.rm = TRUE)
}

terminal_thalf <- function(t_h, c_mgl) {
  n   <- length(t_h)
  idx <- seq(max(1L, as.integer(0.7 * n)), n)
  t_s <- t_h[idx]
  c_s <- c_mgl[idx]
  c_s[c_s <= 0] <- 1e-12
  fit <- tryCatch(lm(log(c_s) ~ t_s), error = function(e) NULL)
  if (is.null(fit)) return(NA_real_)
  k <- coef(fit)[["t_s"]]
  if (is.na(k) || k >= 0) return(NA_real_)
  -log(2) / k
}

# ── Parameter discovery helper ───────────────────────────────────────────────
# Tries several wildcard patterns and returns the first non-empty match.
# Never throws — returns an empty list if nothing matches any pattern.
find_params <- function(sim, patterns) {
  for (pat in patterns) {
    found <- tryCatch(
      getAllParametersMatching(pat, sim),
      error = function(e) list()
    )
    if (length(found) > 0) return(found)
  }
  list()
}

# ── Plumber API ──────────────────────────────────────────────────────────────

#* @apiTitle BodySim OSP Bridge
#* @apiDescription PK-Sim PBPK simulation via ospsuite-R.

#* Health check — confirms service is running and ospsuite is loaded.
#* @get /health
function() {
  list(
    status   = "ok",
    ospsuite = as.character(packageVersion("ospsuite")),
    plumber  = as.character(packageVersion("plumber")),
    template = basename(PKML_TEMPLATE),
    templates = lapply(TEMPLATES, function(t) list(
      file   = jsonlite::unbox(basename(t$file)),
      route  = jsonlite::unbox(t$route),
      exists = jsonlite::unbox(file.exists(t$file))))
  )
}

#* Diagnostic — list parameter paths in the template matching a keyword.
#* Use this to find the REAL dose / clearance / absorption paths for
#* Aciclovir.pkml instead of guessing. Examples:
#*   GET /params?keyword=Dose
#*   GET /params?keyword=Clearance
#*   GET /params?keyword=CYP
#*   GET /params?keyword=Application
#* @get /params
function(keyword = "Dose") {
  sim <- loadSimulation(PKML_TEMPLATE, loadFromCache = FALSE)
  # NOTE: ospsuite-R wildcard syntax requires "**" to occupy its own
  # path segment (between "|" separators) to mean "any depth". Gluing
  # it directly onto text (e.g. "**Dose**") is invalid and matches
  # nothing. Correct form: "**|*keyword*"
  matches <- tryCatch(
    getAllParametersMatching(paste0("**|*", keyword, "*"), sim),
    error = function(e) list()
  )
  list(
    keyword = jsonlite::unbox(keyword),
    count   = jsonlite::unbox(length(matches)),
    paths   = if (length(matches) > 0) {
      vapply(matches, function(p) p$path, character(1))
    } else {
      list()
    }
  )
}

#* Diagnostic — READ-ONLY probe of specific clearance/absorption
#* parameters. Loads the template, reads current value + unit for each
#* candidate path, and changes NOTHING (no setParameterValues, no
#* runSimulations). Safe to call any number of times.
#* @get /probe-clearance
function() {
  sim <- loadSimulation(PKML_TEMPLATE, loadFromCache = FALSE)

  candidates <- c(
    hepatic_specific_clearance = "Aciclovir-Total Hepatic Clearance-Test|Specific clearance",
    hepatic_plasma_clearance   = "Aciclovir-Total Hepatic Clearance-Test|Plasma clearance",
    renal_gfr_fraction         = "Neighborhoods|Kidney_pls_Kidney_ur|Aciclovir|Glomerular Filtration-GFR-Aciclovir|GFR fraction",
    kidney_gfr                 = "Organism|Kidney|GFR",
    kidney_gfr_specific        = "Organism|Kidney|GFR (specific)"
  )

  results <- list()
  for (label in names(candidates)) {
    path <- candidates[[label]]
    p <- tryCatch(getParameter(path, sim), error = function(e) NULL)
    if (is.null(p)) {
      results[[label]] <- list(
        path   = jsonlite::unbox(path),
        found  = jsonlite::unbox(FALSE)
      )
    } else {
      val  <- tryCatch(p$value, error = function(e) NA)
      unit <- tryCatch(p$unit,  error = function(e) NA_character_)
      results[[label]] <- list(
        path          = jsonlite::unbox(path),
        found         = jsonlite::unbox(TRUE),
        current_value = jsonlite::unbox(val),
        unit          = jsonlite::unbox(if (is.na(unit)) "UNKNOWN" else unit)
      )
    }
  }
  results
}

#* Diagnostic — ONE-TIME CALIBRATION probe for hepatic clearance.
#* Sets "Specific clearance" [1/min] to a known test value, then reads
#* back the resulting "Plasma clearance" [L/min/kg] to derive the
#* conversion factor between the two. Sets one parameter on a freshly
#* loaded, throwaway simulation object — does NOT run a simulation, and
#* does NOT affect /simulate (which loads its own fresh copy each call).
#* @get /calibrate-hepatic-clearance
function(test_value = 1.0) {
  test_value <- as.numeric(test_value)
  sim <- loadSimulation(PKML_TEMPLATE, loadFromCache = FALSE)

  specific_path <- "Aciclovir-Total Hepatic Clearance-Test|Specific clearance"
  plasma_path   <- "Aciclovir-Total Hepatic Clearance-Test|Plasma clearance"

  specific_param <- tryCatch(getParameter(specific_path, sim), error = function(e) NULL)
  if (is.null(specific_param)) {
    return(list(error = jsonlite::unbox(paste0("Path not found: ", specific_path))))
  }

  before_plasma <- tryCatch(getParameter(plasma_path, sim)$value, error = function(e) NA)

  tryCatch(
    setParameterValues(parameters = list(specific_param), values = test_value),
    error = function(e) {
      return(list(error = jsonlite::unbox(paste0("Could not set specific clearance: ", e$message))))
    }
  )

  # Re-fetch — formula-driven params should recompute from the new dependency.
  after_param <- tryCatch(getParameter(plasma_path, sim), error = function(e) NULL)
  after_plasma <- if (!is.null(after_param)) after_param$value else NA

  list(
    specific_clearance_set    = jsonlite::unbox(test_value),
    specific_clearance_unit   = jsonlite::unbox("1/min"),
    plasma_clearance_before   = jsonlite::unbox(before_plasma),
    plasma_clearance_after    = jsonlite::unbox(after_plasma),
    plasma_clearance_unit     = jsonlite::unbox("l/min/kg"),
    derived_ratio_after_over_set = jsonlite::unbox(
      if (!is.na(after_plasma) && test_value != 0) after_plasma / test_value else NA
    ),
    note = jsonlite::unbox(paste0(
      "If plasma_clearance_after changed from before and scales with ",
      "specific_clearance_set, the ratio above is your conversion factor ",
      "(per kg body weight, since unit is l/min/kg). Call this endpoint ",
      "again with a different test_value (e.g. ?test_value=2.0) to confirm ",
      "the relationship is linear before trusting the ratio."
    ))
  )
}

#* Diagnostic — ELIMINATION PROBE (structure + functional clearance test).
#* Part A (read-only): lists every clearance-related parameter in the
#*   template with value, unit, and whether it is a formula (and the formula
#*   text), plus all top-level containers so hidden elimination processes
#*   show up.
#* Part B (functional): runs the UNMODIFIED template drug (Aciclovir, its own
#*   built-in IV dose) several times on fresh throwaway simulations, changing
#*   one clearance parameter per run, and measures total clearance as
#*   CL = Dose / AUCinf. This is ground truth for what each parameter
#*   actually does inside the ODEs. Does NOT touch /simulate.
#* @get /probe-elimination
function(hep_values = "0.001,0.01,0.1", plasma_cl_value = 0.001) {
  hep_values      <- as.numeric(strsplit(as.character(hep_values), ",")[[1]])
  plasma_cl_value <- as.numeric(plasma_cl_value)

  GFR_FRAC_PATH  <- "Neighborhoods|Kidney_pls_Kidney_ur|Aciclovir|Glomerular Filtration-GFR-Aciclovir|GFR fraction"
  SPEC_CL_PATH   <- "Aciclovir-Total Hepatic Clearance-Test|Specific clearance"
  PLASMA_CL_PATH <- "Aciclovir-Total Hepatic Clearance-Test|Plasma clearance"
  DOSE_PATH      <- "Events|IV 250mg 10min|Application_1|ProtocolSchemaItem|Dose"

  s1 <- function(x, na = NA) {
    if (is.null(x) || length(x) == 0) na else x[[1]]
  }
  describe_param <- function(p) {
    list(
      path       = jsonlite::unbox(p$path),
      value      = jsonlite::unbox(s1(tryCatch(p$value, error = function(e) NA))),
      unit       = jsonlite::unbox(s1(tryCatch(p$unit, error = function(e) NA), NA_character_)),
      is_formula = jsonlite::unbox(s1(tryCatch(p$isFormula, error = function(e) NA))),
      formula    = jsonlite::unbox(s1(tryCatch(p$formulaString, error = function(e) NA), NA_character_))
    )
  }

  # ── Part A: structure ──────────────────────────────────────────────
  sim0 <- loadSimulation(PKML_TEMPLATE, loadFromCache = FALSE)

  top_containers <- tryCatch(
    vapply(getAllContainersMatching("*", sim0), function(c) c$path, character(1)),
    error = function(e) paste("ERROR:", e$message)
  )

  keywords <- c("Clearance", "clearance", "GFR", "ecretion", "Vmax", "kcat")
  seen <- character(0); params_out <- list()
  for (kw in keywords) {
    found <- tryCatch(getAllParametersMatching(paste0("**|*", kw, "*"), sim0),
                      error = function(e) list())
    for (p in found) {
      if (!(p$path %in% seen)) {
        seen <- c(seen, p$path)
        params_out[[length(params_out) + 1]] <- describe_param(p)
      }
    }
  }

  body_weight <- s1(tryCatch(getParameter("Organism|Weight", sim0)$value, error = function(e) NA))
  fup_val     <- s1(tryCatch(getParameter(paste0(DRUG_PREFIX, "Fraction unbound (plasma, reference value)"), sim0)$value, error = function(e) NA))
  gfr_val     <- s1(tryCatch(getParameter("Organism|Kidney|GFR", sim0)$value, error = function(e) NA))

  # ── Part B: functional clearance runs ─────────────────────────────
  # mods: named list path -> value, applied to a fresh sim before running.
  run_cl <- function(label, mods) {
    out <- tryCatch({
      sim <- loadSimulation(PKML_TEMPLATE, loadFromCache = FALSE)
      for (path in names(mods)) {
        setParameterValues(parameters = list(getParameter(path, sim)), values = mods[[path]])
      }
      # Read back what the hepatic parameters look like AFTER the mods
      # (shows whether setting Plasma clearance recomputes Specific clearance).
      spec_after   <- s1(tryCatch(getParameter(SPEC_CL_PATH, sim)$value,   error = function(e) NA))
      plasma_after <- s1(tryCatch(getParameter(PLASMA_CL_PATH, sim)$value, error = function(e) NA))

      dose_kg  <- getParameter(DOSE_PATH, sim)$value
      mw_kg_umol <- getParameter(paste0(DRUG_PREFIX, "Molecular weight"), sim)$value
      dose_umol  <- dose_kg / mw_kg_umol

      clearOutputs(sim)
      addOutputs(quantitiesOrPaths = PLASMA_PATH, simulation = sim)
      res <- runSimulations(simulations = sim)[[1]]
      raw <- getOutputValues(simulationResults = res, quantitiesOrPaths = PLASMA_PATH)
      t_min <- raw$data$Time
      c_um  <- raw$data[[PLASMA_PATH]]           # µmol/L

      auc_last <- trap_auc(t_min, c_um)           # µmol·min/L
      thalf_h  <- terminal_thalf(t_min / 60, c_um)
      lambda_min <- if (!is.na(thalf_h)) log(2) / (thalf_h * 60) else NA
      c_last   <- tail(c_um, 1)
      auc_inf  <- if (!is.na(lambda_min)) auc_last + c_last / lambda_min else NA
      cl_l_h   <- if (!is.na(auc_inf) && auc_inf > 0) dose_umol / auc_inf * 60 else NA

      list(
        label                  = jsonlite::unbox(label),
        mods                   = lapply(mods, jsonlite::unbox),
        specific_cl_after_mods = jsonlite::unbox(spec_after),
        plasma_cl_after_mods   = jsonlite::unbox(plasma_after),
        dose_mg                = jsonlite::unbox(dose_kg * 1e6),
        auc_last_umol_min_l    = jsonlite::unbox(auc_last),
        pct_auc_extrapolated   = jsonlite::unbox(if (!is.na(auc_inf)) 100 * (auc_inf - auc_last) / auc_inf else NA),
        t_half_h               = jsonlite::unbox(thalf_h),
        total_cl_l_h           = jsonlite::unbox(cl_l_h)
      )
    }, error = function(e) {
      list(label = jsonlite::unbox(label), error = jsonlite::unbox(e$message))
    })
    out
  }

  runs <- list()
  runs[[length(runs) + 1]] <- run_cl("baseline (template as-is)", list())
  runs[[length(runs) + 1]] <- run_cl("GFR fraction = 0",   setNames(list(0),   GFR_FRAC_PATH))
  runs[[length(runs) + 1]] <- run_cl("GFR fraction = 0.5", setNames(list(0.5), GFR_FRAC_PATH))
  for (hv in hep_values) {
    runs[[length(runs) + 1]] <- run_cl(
      paste0("GFR fraction = 0 + Specific clearance = ", hv, " 1/min"),
      setNames(list(0, hv), c(GFR_FRAC_PATH, SPEC_CL_PATH))
    )
  }
  runs[[length(runs) + 1]] <- run_cl(
    paste0("GFR fraction = 0 + Plasma clearance = ", plasma_cl_value, " l/min/kg"),
    setNames(list(0, plasma_cl_value), c(GFR_FRAC_PATH, PLASMA_CL_PATH))
  )

  list(
    template_body_weight_kg = jsonlite::unbox(body_weight),
    template_fup            = jsonlite::unbox(fup_val),
    template_gfr_l_min      = jsonlite::unbox(gfr_val),
    top_level_containers    = top_containers,
    clearance_parameters    = params_out,
    functional_runs         = runs
  )
}

#* Diagnostic — COMPOUND / HIDDEN-PROCESS PROBE (audit of unverified inputs).
#* Part A (read-only): every parameter (value, unit, formula?) in:
#*   - the compound container (Compound type, pKa, B/P, fu ...)
#*   - every top-level process / molecule container (Undefined Liver
#*     metabolism, CYP3A4, hepatic clearance)
#*   - the tubular-secretion process
#*   - the IV application (to see whether dose -> amount uses MW)
#* Part B (functional, throwaway sims): total CL = Dose/AUCinf for
#*   baseline, TS = 0, and TS = 0 + GFR fraction = 0. The last run should
#*   be ~0 L/h if nothing else eliminates the drug; anything left over is a
#*   hidden pathway that /simulate does not yet control.
#* Does NOT touch /simulate.
#* @get /probe-compound
function() {
  TS_PATH       <- "Neighborhoods|Kidney_pls_Kidney_ur|Aciclovir|Renal Clearances-TS-Aciclovir|Tubular secretion"
  GFR_FRAC_PATH <- "Neighborhoods|Kidney_pls_Kidney_ur|Aciclovir|Glomerular Filtration-GFR-Aciclovir|GFR fraction"
  DOSE_PATH     <- "Events|IV 250mg 10min|Application_1|ProtocolSchemaItem|Dose"

  s1 <- function(x, na = NA) if (is.null(x) || length(x) == 0) na else x[[1]]
  describe <- function(p) list(
    path       = jsonlite::unbox(p$path),
    value      = jsonlite::unbox(s1(tryCatch(p$value, error = function(e) NA))),
    unit       = jsonlite::unbox(s1(tryCatch(p$unit, error = function(e) NA), NA_character_)),
    is_formula = jsonlite::unbox(s1(tryCatch(p$isFormula, error = function(e) NA))),
    formula    = jsonlite::unbox(s1(tryCatch(p$formulaString, error = function(e) NA), NA_character_))
  )
  # Direct children AND all descendants of a container, de-duplicated.
  list_under <- function(sim, prefix) {
    seen <- character(0); out <- list()
    for (pat in c(paste0(prefix, "|*"), paste0(prefix, "|**|*"))) {
      found <- tryCatch(getAllParametersMatching(pat, sim), error = function(e) list())
      for (p in found) if (!(p$path %in% seen)) {
        seen <- c(seen, p$path); out[[length(out) + 1]] <- describe(p)
      }
    }
    out
  }

  sim0 <- loadSimulation(PKML_TEMPLATE, loadFromCache = FALSE)
  groups <- list(
    compound               = "Aciclovir",
    undefined_liver_metab  = "Aciclovir-Undefined Liver Metabolite",
    undefined_liver_enzyme = "Undefined Liver",
    cyp3a4                 = "CYP3A4",
    hepatic_clearance_proc = "Aciclovir-Total Hepatic Clearance-Test",
    tubular_secretion      = "Neighborhoods|Kidney_pls_Kidney_ur|Aciclovir|Renal Clearances-TS-Aciclovir",
    iv_application         = "Events|IV 250mg 10min"
  )
  structure <- lapply(groups, function(g) list_under(sim0, g))

  run_cl <- function(label, mods) {
    tryCatch({
      sim <- loadSimulation(PKML_TEMPLATE, loadFromCache = FALSE)
      for (path in names(mods)) {
        setParameterValues(parameters = list(getParameter(path, sim)), values = mods[[path]])
      }
      dose_umol <- getParameter(DOSE_PATH, sim)$value /
                   getParameter(paste0(DRUG_PREFIX, "Molecular weight"), sim)$value
      clearOutputs(sim)
      addOutputs(quantitiesOrPaths = PLASMA_PATH, simulation = sim)
      res <- runSimulations(simulations = sim)[[1]]
      raw <- getOutputValues(simulationResults = res, quantitiesOrPaths = PLASMA_PATH)
      t_min <- raw$data$Time; c_um <- raw$data[[PLASMA_PATH]]
      auc_last <- trap_auc(t_min, c_um)
      thalf_h  <- terminal_thalf(t_min / 60, c_um)
      auc_inf  <- if (!is.na(thalf_h)) auc_last + tail(c_um, 1) / (log(2) / (thalf_h * 60)) else NA
      list(
        label                = jsonlite::unbox(label),
        t_half_h             = jsonlite::unbox(thalf_h),
        pct_auc_extrapolated = jsonlite::unbox(if (!is.na(auc_inf)) 100 * (auc_inf - auc_last) / auc_inf else NA),
        total_cl_l_h         = jsonlite::unbox(if (!is.na(auc_inf) && auc_inf > 0) dose_umol / auc_inf * 60 else NA),
        c_end_over_cmax      = jsonlite::unbox(tail(c_um, 1) / max(c_um))
      )
    }, error = function(e) list(label = jsonlite::unbox(label), error = jsonlite::unbox(e$message)))
  }

  runs <- list(
    run_cl("baseline (template as-is)", list()),
    run_cl("TS = 0", setNames(list(0), TS_PATH)),
    run_cl("TS = 0 + GFR fraction = 0 (expect ~0 L/h)", setNames(list(0, 0), c(TS_PATH, GFR_FRAC_PATH)))
  )

  list(structure = structure, functional_runs = runs)
}

#* Run a PBPK simulation for a drug described by its physicochemical
#* parameters. All parameters come from admet.py output.
#*
#* @post /simulate
#* @serializer json
function(req, res) {

  warnings_list <- c()

  # ── Parse body ─────────────────────────────────────────────────────
  body <- tryCatch(
    fromJSON(req$postBody, simplifyVector = TRUE),
    error = function(e) {
      res$status <- 400L
      return(list(error = paste("Invalid JSON:", e$message)))
    }
  )
  if (!is.null(body$error)) return(body)

  drug_name  <- as.character(body$drug_name  %||% "Drug")
  logp       <- as.numeric(body$logp        %||% 0.0)
  fup        <- as.numeric(body$fup         %||% 0.5)
  mw         <- as.numeric(body$mw          %||% 300.0)
  pka_acid   <- as.numeric(body$pka_acid    %||% 0.0)
  pka_base   <- as.numeric(body$pka_base    %||% 0.0)
  peff_cms   <- as.numeric(body$peff_cms    %||% 1e-5)
  rb         <- as.numeric(body$rb          %||% 1.0)
  dose_mg    <- as.numeric(body$dose_mg     %||% 250.0)
  t_end_h    <- as.numeric(body$t_end_h     %||% 24.0)
  # "neutral" | "acidic" | "basic" | "zwitterion" (sent by osp_client.py).
  # NA = old client that does not send it -> legacy pKa behaviour + warning.
  drug_type  <- if (!is.null(body$drug_type)) tolower(as.character(body$drug_type)) else NA_character_

  # New — passed through by osp_client.py but not yet fully mapped below.
  # See the /params diagnostic endpoint to find the real paths for these
  # in THIS template, then hardcode them once confirmed.
  clint_l_h   <- if (!is.null(body$clint_l_h))   as.numeric(body$clint_l_h)   else NA_real_
  clrenal_l_h <- if (!is.null(body$clrenal_l_h)) as.numeric(body$clrenal_l_h) else NA_real_
  cl_hepatic_l_h <- if (!is.null(body$cl_hepatic_l_h)) as.numeric(body$cl_hepatic_l_h) else NA_real_
  ka_h        <- if (!is.null(body$ka_h))        as.numeric(body$ka_h)        else NA_real_
  f_oral      <- if (!is.null(body$f_oral))      as.numeric(body$f_oral)      else NA_real_

  # ── Choose template: explicit "template", else "route", else legacy Aciclovir ──
  route_req <- if (!is.null(body$route)) tolower(as.character(body$route)) else NA_character_
  template_key <- if (!is.null(body$template)) tolower(as.character(body$template)) else
                  if (!is.na(route_req)) route_req else "aciclovir"
  if (!(template_key %in% names(TEMPLATES))) {
    res$status <- 400L
    return(list(status = jsonlite::unbox("error"), error = jsonlite::unbox(paste0(
      "Unknown template/route '", template_key, "'. Use one of: ",
      paste(names(TEMPLATES), collapse = ", ")))))
  }
  tpl <- TEMPLATES[[template_key]]
  if (!file.exists(tpl$file)) {
    res$status <- 500L
    return(list(status = jsonlite::unbox("error"), error = jsonlite::unbox(paste0(
      "Template file for '", template_key, "' not found: ", tpl$file,
      " (is BODYSIM_TEMPLATE_DIR set? osp_client.py sets it)"))))
  }
  if (!is.na(route_req) && route_req != tpl$route) {
    warnings_list[[length(warnings_list) + 1]] <- paste0(
      "[TEMPLATE] route='", route_req, "' requested but template '", template_key,
      "' doses by ", tpl$route, " — the template's route is what runs")
  }
  drug_prefix <- paste0(tpl$drug, "|")
  plasma_path <- plasma_path_for(tpl$drug)
  warnings_list[[length(warnings_list) + 1]] <- paste0(
    "[TEMPLATE] using '", template_key, "' (", basename(tpl$file), ", route=", tpl$route, ")")

  # ── Load template (fresh copy each call) ──────────────────────────
  sim <- tryCatch(
    loadSimulation(tpl$file, loadFromCache = FALSE),
    error = function(e) {
      res$status <- 500L
      return(list(error = paste("Failed to load template:", e$message)))
    }
  )
  if (!is.null(sim$error)) return(sim)

  # ── Apply physicochemical parameters (logp/fup/mw/peff/rb/pka) ─────
  param_paths <- c(
    paste0(drug_prefix, "Lipophilicity"),
    paste0(drug_prefix, "Fraction unbound (plasma, reference value)"),
    paste0(drug_prefix, "Molecular weight"),
    paste0(drug_prefix, "Specific intestinal permeability (transcellular)"),
    paste0(drug_prefix, "Blood/Plasma concentration ratio")
  )
  param_values <- c(
    logp, fup, mw_to_osp(mw), peff_to_osp(peff_cms), rb
  )
  # pKa values are NOT set here any more — see the IONISATION block below,
  # which sets each pKa together with its Compound type.
  tryCatch(
    setParameterValuesByPath(
      values         = param_values,
      parameterPaths = param_paths,
      simulation     = sim
    ),
    error = function(e) {
      res$status <- 500L
      stop(paste("Parameter error:", e$message))
    }
  )

  # ── Set-and-verify helper (used by every block below) ───────────────
  set_and_log <- function(path, value, tag) {
    p <- tryCatch(getParameter(path, sim), error = function(e) NULL)
    if (is.null(p)) {
      warnings_list[[length(warnings_list) + 1]] <<- paste0(
        "[", tag, "] PATH NOT FOUND '", path, "' — value ", value, " NOT applied")
      return(FALSE)
    }
    before <- p$value
    ok <- tryCatch({
      setParameterValues(parameters = list(p), values = value); TRUE
    }, error = function(e) {
      warnings_list[[length(warnings_list) + 1]] <<- paste0(
        "[", tag, "] could not set '", path, "': ", e$message); FALSE
    })
    after <- tryCatch(getParameter(path, sim)$value, error = function(e) NA)
    warnings_list[[length(warnings_list) + 1]] <<- paste0(
      "[", tag, "] '", path, "' unit='", p$unit, "' before=", signif(before, 6),
      " requested=", signif(value, 6), " read_back=", signif(after, 6))
    ok
  }
  read_val <- function(path) tryCatch(getParameter(path, sim)$value, error = function(e) NA_real_)

  # ── Ionisation: Compound type + pKa, set together per slot ──────────
  # /probe-compound showed the template compound has ONE acid slot (pKa 9.2)
  # and ONE base slot (pKa 2.2), encoded CT_ACID=-1, CT_NEUTRAL=0, CT_BASE=1.
  # The old code wrote pka_acid / pka_base into "pKa value 0/1" without
  # touching Compound type, so a neutral drug (pka_acid=0, pka_base=0) left
  # the template's ACID slot active with pKa 0, i.e. a fully ionised acid at
  # pH 7.4, and basic drugs got their pKa in whichever slot happened to be
  # typed. Now every slot's type and pKa are set explicitly.
  if (!is.na(drug_type)) {
    ion <- switch(drug_type,
      acidic     = list(ct = c(-1, 0, 0), pka = c(pka_acid, 0, 0)),
      basic      = list(ct = c( 1, 0, 0), pka = c(pka_base, 0, 0)),
      zwitterion = list(ct = c(-1, 1, 0), pka = c(pka_acid, pka_base, 0)),
      neutral    = list(ct = c( 0, 0, 0), pka = c(0, 0, 0)),
      NULL)
    if (is.null(ion)) {
      warnings_list[[length(warnings_list) + 1]] <- paste0(
        "[IONISATION] unknown drug_type '", drug_type, "' — treated as neutral")
      ion <- list(ct = c(0, 0, 0), pka = c(0, 0, 0))
    }
    for (i in 0:2) {
      set_and_log(paste0(drug_prefix, "Compound type ", i), ion$ct[i + 1],  "IONISATION")
      set_and_log(paste0(drug_prefix, "pKa value ", i),     ion$pka[i + 1], "IONISATION")
    }
    warnings_list[[length(warnings_list) + 1]] <- paste0(
      "[IONISATION] drug_type=", drug_type,
      " -> PK-Sim sees acids=", read_val(paste0(drug_prefix, "pKa_Acids_Count")),
      " (pKa ", read_val(paste0(drug_prefix, "pKa_Acid_0")), ")",
      " bases=", read_val(paste0(drug_prefix, "pKa_Bases_Count")),
      " (pKa ", read_val(paste0(drug_prefix, "pKa_Base_0")), ")")
  } else {
    # Legacy path for callers that don't send drug_type (unchanged behaviour).
    setParameterValuesByPath(
      values = c(pka_acid, pka_base),
      parameterPaths = paste0(drug_prefix, c("pKa value 0", "pKa value 1")),
      simulation = sim)
    warnings_list[[length(warnings_list) + 1]] <- paste0(
      "[IONISATION] no drug_type in request — legacy pKa mapping used; ",
      "compound types left at Aciclovir template values")
  }

  # ── Apply dose (FIX #2: target the ONE exact Dose parameter) ────────
  # Diagnostics (GET /params?keyword=Dose) showed the wildcard search
  # was matching THREE parameters on the same event:
  #   .../ProtocolSchemaItem|Dose
  #   .../ProtocolSchemaItem|DosePerBodySurfaceArea
  #   .../ProtocolSchemaItem|DosePerBodyWeight
  # Setting all three to the same absolute value is what caused the
  # multi-million-fold blowup — DosePerBodyWeight in particular gets
  # multiplied internally by the organism's body weight. We now target
  # ONLY the exact literal path, confirmed via diagnostics. Each template
  # has its own fixed dose path (see TEMPLATES at the top); only the VALUE
  # at that path changes. Unit is kg in all three templates (checked).
  # Route is chosen by template: Aciclovir and "iv" dose by IV infusion,
  # "oral" doses an oral solution (Oral dosing step 2).
  DOSE_PARAM_PATH <- tpl$dose_path   # per template (Aciclovir: IV 250mg 10min; BodySim: see TEMPLATES)

  dose_param <- tryCatch(getParameter(DOSE_PARAM_PATH, sim), error = function(e) NULL)

  if (!is.null(dose_param)) {
    unit <- tryCatch(dose_param$unit, error = function(e) NA_character_)
    # CONFIRMED via [DOSE DEBUG]: this parameter's real unit is "kg".
    # mg -> kg: divide by 1e6 (1 kg = 1,000,000 mg).
    dose_value <- if (!is.na(unit) && grepl("^kg$", unit, ignore.case = TRUE)) {
      dose_mg / 1e6
    } else if (!is.na(unit) && grepl("mg", unit, ignore.case = TRUE)) {
      dose_mg
    } else if (!is.na(unit) && grepl("^g$", unit, ignore.case = TRUE)) {
      dose_mg / 1000.0
    } else {
      # Fallback only if unit is something unexpected — still logged below.
      mg_to_umol(dose_mg, mw)
    }
    warnings_list[[length(warnings_list) + 1]] <- paste0(
      "[DOSE DEBUG] path='", DOSE_PARAM_PATH, "' reported_unit='",
      if (is.na(unit)) "UNKNOWN" else unit, "' dose_mg_requested=", dose_mg,
      " value_actually_set=", dose_value
    )
    tryCatch(
      setParameterValues(parameters = list(dose_param), values = dose_value),
      error = function(e) {
        warnings_list[[length(warnings_list) + 1]] <<- paste0(
          "Could not set dose on '", DOSE_PARAM_PATH, "': ", e$message
        )
      }
    )
  } else {
    warnings_list[[length(warnings_list) + 1]] <- paste0(
      "DOSE NOT APPLIED — exact path '", DOSE_PARAM_PATH, "' not found. ",
      "Simulation ran with the TEMPLATE'S BUILT-IN DOSE, not dose_mg=", dose_mg, ". ",
      "Re-run diagnose_bridge.py to check if the path changed."
    )
  }

  # ── Apply clearance / absorption overrides (best-effort) ────────────
  # NOTE: PK-Sim/OSP typically models hepatic clearance as enzyme
  # reactions (Vmax/Km per CYP) and absorption as permeability-limited
  # (already handled above via peff), not as flat CLint/ka scalars. A
  # flat override may not have a direct 1:1 parameter to write to in
  # this template — hence best-effort search + explicit warning rather
  # than silent no-op OR a guessed-wrong path.
  try_map_scalar <- function(value, label, patterns) {
    if (is.na(value)) return(invisible(NULL))
    matches <- find_params(sim, patterns)
    if (length(matches) == 0) {
      warnings_list[[length(warnings_list) + 1]] <<- paste0(
        label, "=", value, " NOT APPLIED — no matching parameter found in ",
        "template for patterns [", paste(patterns, collapse = ", "), "]. ",
        "Run GET /params?keyword=", strsplit(label, " ")[[1]][1],
        " to find the real path, then hardcode it in plumber.R."
      )
    } else {
      tryCatch(
        setParameterValues(parameters = matches, values = rep(value, length(matches))),
        error = function(e) {
          warnings_list[[length(warnings_list) + 1]] <<- paste0(
            label, " found but could not be set: ", e$message
          )
        }
      )
    }
  }

  # ── Renal + hepatic clearance (exact paths, from /probe-elimination) ──
  # Probe findings (Aciclovir template, IV, CL = Dose/AUCinf):
  #  * Template has a hidden Aciclovir-specific TUBULAR SECRETION process
  #    (constant 0.412 l/min) = ~13.8 L/h of the template's 16.4 L/h.
  #    It must be switched off for any other drug or it leaks into every run.
  #  * "Specific clearance" [1/min] is a PK-Sim FORMULA of "Plasma clearance"
  #    [l/min/kg] (inverse well-stirred inside PK-Sim). Plasma clearance is
  #    the real input; setting Specific clearance directly overwrites the
  #    formula. Plasma clearance 0.001 l/min/kg -> +5.7 L/h measured vs
  #    4.06 L/h nominal (~1.4x for Aciclovir; drug-dependent) — hence the
  #    clearance_check below, which reports target vs achieved every run.
  #  * GFR fraction is linear (0 / 0.5 / 1 -> +0 / +1.32 / +2.54 L/h with
  #    tubular secretion still on).
  #  * /probe-compound (TS and GFR both off -> 0.009 L/h) confirmed there is
  #    NO other elimination pathway: the "Undefined Liver" metabolite and
  #    CYP3A4 containers are inert (NaN compound properties). With TS off,
  #    GFR fraction 1 gives 4.97 L/h vs GFR*fup*60 = 5.54 L/h (0.90x).
  # Only applied when the caller sends the value, so test_bridge.py
  # (which sends neither) still runs the untouched template.
  TS_PATH        <- tpl$ts_path         # NA for BodySim templates (no tubular secretion at all)
  GFR_FRAC_PATH  <- tpl$gfr_frac_path
  GFR_PATH       <- "Organism|Kidney|GFR"
  HEP_PROC       <- tpl$hep_proc
  PLASMA_CL_PATH <- paste0(HEP_PROC, "|Plasma clearance")
  SPEC_CL_PATH   <- paste0(HEP_PROC, "|Specific clearance")

  body_weight_kg <- tryCatch(getParameter("Organism|Weight", sim)$value, error = function(e) NA_real_)
  gfr_l_min      <- tryCatch(getParameter(GFR_PATH, sim)$value,          error = function(e) NA_real_)

  # Renal: CLrenal [L/h] = GFR [l/min] * 60 * fup * GFR_fraction
  if (!is.na(clrenal_l_h)) {
    if (!is.na(TS_PATH)) {
      set_and_log(TS_PATH, 0, "RENAL")
    } else {
      warnings_list[[length(warnings_list) + 1]] <- "[RENAL] template has no tubular secretion process (nothing to switch off)"
    }
    if (!is.na(gfr_l_min) && gfr_l_min > 0 && fup > 0) {
      gfr_fraction <- clrenal_l_h / (gfr_l_min * 60 * fup)
      set_and_log(GFR_FRAC_PATH, gfr_fraction, "RENAL")
      warnings_list[[length(warnings_list) + 1]] <- paste0(
        "[RENAL] CLrenal=", clrenal_l_h, " L/h  GFR=", signif(gfr_l_min, 5),
        " l/min  fup=", fup, "  -> GFR fraction=", signif(gfr_fraction, 5),
        if (gfr_fraction > 1) "  (>1: net secretion lumped into filtration — check clearance_check)" else "")
    } else {
      warnings_list[[length(warnings_list) + 1]] <- "[RENAL] GFR or fup unusable — GFR fraction NOT set"
    }
  }

  # Hepatic: Plasma clearance [l/min/kg] = CL_hepatic [L/h] / 60 / BW_process [kg]
  # /probe-compound showed the hepatic process keeps its OWN copies of the
  # inputs to the Specific-clearance formula, frozen at Aciclovir's values:
  #   Fraction unbound (experiment) = 0.85, Lipophilicity (experiment) = -0.097
  #   (which drives its Blood/Plasma ratio formula), Body weight = 73 kg
  #   (the organism is 67.73 kg). So they are set to THIS drug's fu / logP,
  #   and Plasma clearance is converted with the process's own body weight,
  #   because that is the BW the formula multiplies back by.
  if (!is.na(cl_hepatic_l_h)) {
    set_and_log(paste0(HEP_PROC, "|Fraction unbound (experiment)"), fup,  "HEPATIC")
    set_and_log(paste0(HEP_PROC, "|Lipophilicity (experiment)"),    logp, "HEPATIC")
    hep_bw_kg <- read_val(paste0(HEP_PROC, "|Body weight"))
    if (is.na(hep_bw_kg) || hep_bw_kg <= 0) hep_bw_kg <- body_weight_kg
    if (!is.na(hep_bw_kg) && hep_bw_kg > 0) {
      set_and_log(PLASMA_CL_PATH, cl_hepatic_l_h / 60 / hep_bw_kg, "HEPATIC")
      warnings_list[[length(warnings_list) + 1]] <- paste0(
        "[HEPATIC] CL_hepatic=", signif(cl_hepatic_l_h, 5), " L/h  BW(process)=", signif(hep_bw_kg, 5),
        " kg  BW(organism)=", signif(body_weight_kg, 5),
        " kg  -> process B/P=", signif(read_val(paste0(HEP_PROC, "|Blood/Plasma concentration ratio")), 5),
        "  Specific clearance=", signif(read_val(SPEC_CL_PATH), 6), " 1/min")
    } else {
      warnings_list[[length(warnings_list) + 1]] <- "[HEPATIC] body weight unusable — Plasma clearance NOT set"
    }
  } else if (!is.na(clint_l_h)) {
    warnings_list[[length(warnings_list) + 1]] <- paste0(
      "[HEPATIC] clint_l_h=", clint_l_h, " received but no cl_hepatic_l_h — hepatic clearance NOT applied")
  }
  # ka / F are deliberately NOT auto-mapped: admet.py's own reference_pk.py
  # notes a double-count bug when ka/F and permeability-limited absorption
  # are both active for this template (see Aciclovir entry history). Until
  # that's resolved, ka/F are reported in warnings only, not applied.
  if (!is.na(ka_h) || !is.na(f_oral)) {
    warnings_list[[length(warnings_list) + 1]] <- paste0(
      "ka=", ka_h, " F=", f_oral, " NOT APPLIED — this template's absorption ",
      "is permeability-limited (peff), and admet.py's own reference data notes ",
      "ka/F conflict with that model. Needs a deliberate decision, not an ",
      "auto-map. See Step 4 in the validation plan."
    )
  }

  # ── Configure output ───────────────────────────────────────────────
  tryCatch({
    clearOutputs(sim)
    addOutputs(quantitiesOrPaths = plasma_path, simulation = sim)
    if (tpl$route == "oral") addOutputs(quantitiesOrPaths = absorbed_path_for(tpl$drug), simulation = sim)
  }, error = function(e) {
    res$status <- 500L
    stop(paste("Output config error:", e$message))
  })

  # ── Run ────────────────────────────────────────────────────────────
  sim_results <- tryCatch(
    runSimulations(simulations = sim)[[1]],
    error = function(e) {
      res$status <- 500L
      stop(paste("Simulation failed:", e$message))
    }
  )

  # ── Extract C(t) ───────────────────────────────────────────────────
  raw <- tryCatch(
    getOutputValues(simulationResults = sim_results,
                    quantitiesOrPaths = c(plasma_path, if (tpl$route == "oral") absorbed_path_for(tpl$drug))),
    error = function(e) {
      res$status <- 500L
      stop(paste("Result extraction failed:", e$message))
    }
  )

  t_min  <- raw$data$Time
  c_umol <- raw$data[[plasma_path]]
  t_h    <- min_to_h(t_min)
  c_mgl  <- umol_to_mgl(c_umol, mw)

  # ── NCA ────────────────────────────────────────────────────────────
  cmax   <- max(c_mgl, na.rm = TRUE)
  tmax   <- t_h[which.max(c_mgl)]
  auc    <- trap_auc(t_h, c_mgl)
  t_half <- terminal_thalf(t_h, c_mgl)

  # ── Clearance check ─────────────────────────────────────────────────
  # Dose / AUCinf is the true clearance only for IV. For oral it is the
  # APPARENT clearance CL/F (F = fraction reaching blood), so the
  # target-vs-achieved ratio is reported for IV runs only.
  auc_inf <- if (!is.na(t_half)) auc + tail(c_mgl, 1) / (log(2) / t_half) else NA_real_
  cl_apparent <- if (!is.na(auc_inf) && auc_inf > 0) dose_mg / auc_inf else NA_real_
  cl_target <- sum(c(if (!is.na(clrenal_l_h)) clrenal_l_h, if (!is.na(cl_hepatic_l_h)) cl_hepatic_l_h))
  is_iv <- tpl$route == "iv"
  clearance_check <- list(
    route           = jsonlite::unbox(tpl$route),
    cl_target_l_h   = jsonlite::unbox(if (!is.na(clrenal_l_h) || !is.na(cl_hepatic_l_h)) cl_target else NA),
    cl_achieved_l_h = jsonlite::unbox(if (is_iv && !is.na(cl_apparent)) round(cl_apparent, 4) else NA),
    cl_over_f_l_h   = jsonlite::unbox(if (!is_iv && !is.na(cl_apparent)) round(cl_apparent, 4) else NA),
    auc_inf_mg_l_h  = jsonlite::unbox(if (!is.na(auc_inf)) round(auc_inf, 4) else NA),
    ratio_achieved_over_target = jsonlite::unbox(
      if (is_iv && !is.na(cl_apparent) && cl_target > 0) round(cl_apparent / cl_target, 3) else NA)
  )

  # ── Absorption (oral only): fraction of the dose absorbed into the gut wall ──
  absorption <- NULL
  if (tpl$route == "oral") {
    fa <- tryCatch(tail(raw$data[[absorbed_path_for(tpl$drug)]], 1), error = function(e) NA_real_)
    absorption <- list(
      fraction_absorbed_into_mucosa = jsonlite::unbox(if (length(fa) == 1 && !is.na(fa)) round(fa, 4) else NA),
      note = jsonlite::unbox("Absorbed into gut wall by end of simulation; not yet corrected for first-pass loss in gut/liver.")
    )
  }

  # ── Response ──────────────────────────────────────────────────────
  list(
    drug_name = jsonlite::unbox(drug_name),
    status    = jsonlite::unbox("success"),
    template  = jsonlite::unbox(template_key),
    route     = jsonlite::unbox(tpl$route),
    nca = list(
      cmax_mg_l  = jsonlite::unbox(round(cmax,   6)),
      tmax_h     = jsonlite::unbox(round(tmax,   3)),
      auc_mg_l_h = jsonlite::unbox(round(auc,    4)),
      t_half_h   = if (!is.na(t_half)) jsonlite::unbox(round(t_half, 3)) else NULL
    ),
    clearance_check = clearance_check,
    absorption = absorption,
    time_h    = round(t_h,   3),
    conc_mg_l = round(c_mgl, 8),
    warnings  = if (length(warnings_list) > 0) as.list(warnings_list) else list()
  )
}