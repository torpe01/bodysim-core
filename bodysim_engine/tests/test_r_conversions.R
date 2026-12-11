# test_r_conversions.R — fast CI check (C) of plumber.R's unit conversions.
#
# Needs only base R: it does NOT load ospsuite or start the service. It reads
# plumber.R, pulls out the small helper functions, and checks them against
# answers worked out by hand. One answer is also confirmed by the real
# simulator: /probe-compound showed the template's 250 mg Aciclovir dose as
# DrugMass = 1110 µmol, which must equal Dose[kg] / MW[kg/µmol].
#
# Run from the repo root:
#   Rscript bodysim_engine/tests/test_r_conversions.R

args <- commandArgs(trailingOnly = TRUE)
plumber_path <- if (length(args) > 0) args[[1]] else "bodysim_engine/osp_service/plumber.R"

wanted <- c("%||%", "min_to_h", "umol_to_mgl", "mw_to_osp", "peff_to_osp",
            "mg_to_umol", "trap_auc", "terminal_thalf")

env <- new.env()
for (e in parse(plumber_path, keep.source = FALSE)) {
  if (is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]]) &&
      as.character(e[[2]]) %in% wanted) {
    eval(e, envir = env)
  }
}
missing <- setdiff(wanted, ls(env, all.names = TRUE))
if (length(missing) > 0) stop("plumber.R no longer defines: ", paste(missing, collapse = ", "))

failures <- 0L
check <- function(label, got, expected, tol = 1e-9) {
  ok <- length(got) == 1 && !is.na(got) && abs(got - expected) <= tol * max(1, abs(expected))
  cat(sprintf("  [%s] %-58s got=%-12s expected=%s\n",
              if (ok) "PASS" else "FAIL", label, format(got, digits = 6), format(expected, digits = 6)))
  if (!ok) failures <<- failures + 1L
}

with(env, {
  cat("C. Unit conversions in plumber.R\n")
  check("MW 225.2 g/mol -> 2.252e-7 kg/umol",            mw_to_osp(225.2), 2.252e-7)
  check("250 mg dose: 0.00025 kg / MW = 1110 umol (simulator)", 0.00025 / mw_to_osp(225.2), 1110.1243, tol = 1e-6)
  check("mg -> umol: 250 mg Aciclovir = 1110 umol",       mg_to_umol(250, 225.2), 1110.1243, tol = 1e-6)
  check("Peff 1e-4 cm/s -> 6e-4 dm/min",                  peff_to_osp(1e-4), 6e-4)
  check("1 umol/L Aciclovir -> 0.2252 mg/L",              umol_to_mgl(1, 225.2), 0.2252)
  check("90 min -> 1.5 h",                                min_to_h(90), 1.5)
  check("AUC of straight line c=t over 0..2 = 2",         trap_auc(c(0, 1, 2), c(0, 1, 2)), 2)
  tt <- seq(0, 24, by = 0.1)
  check("half-life of a 3 h exponential decay = 3 h",     terminal_thalf(tt, 10 * exp(-log(2) / 3 * tt)), 3, tol = 1e-6)
  check("NULL %||% 5 = 5 (missing JSON field default)",   NULL %||% 5, 5)
  check("7 %||% 5 = 7 (present JSON field kept)",         7 %||% 5, 7)
})

if (failures > 0) {
  cat(sprintf("\n%d conversion check(s) FAILED\n", failures))
  quit(status = 1)
}
cat("\nAll conversion checks passed\n")
