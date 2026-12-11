# build_templates.R — builds BodySim's own PK-Sim templates from the snapshot
# and prints what is inside them (read-only probe; /simulate is untouched).
#
#   1. bodysim_template.json  --PK-Sim-->  bodysim_iv.pkml + bodysim_oral.pkml
#   2. loads each .pkml and reports, with real values and units:
#        - top-level containers (proves nothing Aciclovir-like is left)
#        - every dosing parameter under Events (dose path + unit!)
#        - the clearance knobs plumber.R will need (paths + units)
#        - compound-type / pKa slots
#        - a default run: Cmax, Tmax, AUC, CL = Dose/AUCinf, fraction absorbed
#
# Run in Codespaces from this folder:
#   cd bodysim_engine/osp_service/templates
#   python make_template_snapshot.py      # (re)writes bodysim_template.json
#   Rscript build_templates.R 2>&1 | tee build_templates.log

suppressPackageStartupMessages(library(ospsuite))

SNAPSHOT <- "bodysim_template.json"
BUILD    <- "build"
DRUG     <- "BodySimDrug"
PLASMA   <- paste0("Organism|PeripheralVenousBlood|", DRUG, "|Plasma (Peripheral Venous Blood)")

stopifnot(file.exists(SNAPSHOT))
unlink(BUILD, recursive = TRUE); dir.create(BUILD)

cat("=== 1. Building templates from", SNAPSHOT, "===\n")
runSimulationsFromSnapshot(SNAPSHOT, output = BUILD, exportCSV = FALSE, exportPKML = TRUE)
built <- list.files(BUILD, pattern = "\\.pkml$", recursive = TRUE, full.names = TRUE)
cat("PK-Sim produced:", if (length(built)) paste(built, collapse = ", ") else "NOTHING", "\n")
if (length(built) == 0) stop("No .pkml produced — paste the full output above.")

for (f in built) {
  target <- if (grepl("oral", basename(f), ignore.case = TRUE)) "bodysim_oral.pkml" else "bodysim_iv.pkml"
  file.copy(f, target, overwrite = TRUE)
  cat("  saved", f, "->", target, "\n")
}

fmt <- function(x) if (is.numeric(x)) format(signif(x, 6)) else as.character(x)
show_param <- function(p) {
  cat(sprintf("  %s\n    value=%s  unit=%s  formula=%s\n", p$path, fmt(p$value), p$unit,
              if (isTRUE(p$isFormula)) p$formulaString else "no"))
}
show_matching <- function(sim, pattern) {
  ps <- tryCatch(getAllParametersMatching(pattern, sim), error = function(e) list())
  if (length(ps) == 0) cat("  (none for", pattern, ")\n")
  for (p in ps) show_param(p)
}

probe <- function(pkml) {
  cat("\n\n############", pkml, "############\n")
  sim <- loadSimulation(pkml, loadFromCache = FALSE)

  cat("\n--- top-level containers ---\n")
  print(vapply(getAllContainersMatching("*", sim), function(c) c$path, character(1)))

  cat("\n--- dosing (all Events parameters) ---\n")
  show_matching(sim, "Events|**|*")

  cat("\n--- hepatic clearance process ---\n")
  show_matching(sim, paste0(DRUG, "-Total Hepatic Clearance-BodySim|*"))

  cat("\n--- renal processes (expect GFR only, NO tubular secretion) ---\n")
  show_matching(sim, "Neighborhoods|Kidney_pls_Kidney_ur|**|*")

  cat("\n--- compound ionisation slots + key properties ---\n")
  for (n in c("Compound type 0", "pKa value 0", "Compound type 1", "pKa value 1",
              "Lipophilicity", "Fraction unbound (plasma, reference value)",
              "Molecular weight", "Specific intestinal permeability (transcellular)",
              "Blood/Plasma concentration ratio", "Solubility at reference pH")) {
    p <- tryCatch(getParameter(paste0(DRUG, "|", n), sim), error = function(e) NULL)
    if (is.null(p)) cat("  ", DRUG, "|", n, " NOT FOUND\n", sep = "") else show_param(p)
  }

  cat("\n--- default run ---\n")
  tryCatch({
    clearOutputs(sim)
    addOutputs(PLASMA, sim)
    fa <- tryCatch(getAllQuantitiesMatching("**|*Fraction of oral drug mass absorbed*", sim),
                   error = function(e) list())
    fa <- Filter(function(q) !grepl("segment", q$path, ignore.case = TRUE), fa)
    if (length(fa)) addOutputs(fa[[1]]$path, sim)
    res <- runSimulations(sim)[[1]]
    out <- getOutputValues(res, quantitiesOrPaths = c(PLASMA, if (length(fa)) fa[[1]]$path))
    t_h <- out$data$Time / 60
    c_um <- out$data[[PLASMA]]
    mw_g <- getParameter(paste0(DRUG, "|Molecular weight"), sim)$value * 1e9
    c_mg <- c_um * mw_g / 1000
    auc <- sum(diff(t_h) * (head(c_mg, -1) + tail(c_mg, -1)) / 2)
    idx <- seq(as.integer(0.7 * length(t_h)), length(t_h))
    k <- -coef(lm(log(pmax(c_mg[idx], 1e-12)) ~ t_h[idx]))[[2]]
    auc_inf <- auc + tail(c_mg, 1) / k
    dose_mg <- NA
    dp <- tryCatch(getAllParametersMatching("Events|**|ProtocolSchemaItem|Dose", sim), error = function(e) list())
    if (length(dp)) dose_mg <- dp[[1]]$value * 1e6   # kg -> mg (unit checked in the dosing list above)
    cat(sprintf("  points=%d  end=%.1f h  Cmax=%.4g mg/L  Tmax=%.2f h  AUC0-t=%.4g mg*h/L  t1/2=%.3g h\n",
                length(t_h), max(t_h), max(c_mg), t_h[which.max(c_mg)], auc, log(2) / k))
    cat(sprintf("  dose=%s mg  CL=Dose/AUCinf=%.4g L/h  (GFR only, fu=0.5: expect ~ GFR*fu*60)\n",
                fmt(dose_mg), dose_mg / auc_inf))
    if (length(fa)) cat(sprintf("  %s at end = %.4g\n", fa[[1]]$path, tail(out$data[[fa[[1]]$path]], 1)))
  }, error = function(e) cat("  RUN ERROR:", conditionMessage(e), "\n"))
}

for (pk in c("bodysim_iv.pkml", "bodysim_oral.pkml")) {
  if (file.exists(pk)) tryCatch(probe(pk), error = function(e) cat("PROBE ERROR for", pk, ":", conditionMessage(e), "\n"))
  else cat("\n", pk, "was not produced\n")
}
cat("\nDone. Paste this whole output back.\n")
