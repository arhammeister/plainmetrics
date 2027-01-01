# Reference numbers for tests/test_reserving.py (plainmetrics.reserving).
# Run with: Rscript tests/reference/reserving.R
# Produced with R 4.3.3 and ChainLadder (packageVersion prints below).
suppressMessages(library(ChainLadder))
options(digits = 15)
cat("ChainLadder", as.character(packageVersion("ChainLadder")), "\n")

show_mack <- function(label, M) {
  cat("\n====", label, "====\n")
  s <- summary(M)
  print(s$Totals)
  print(s$ByOrigin)
  cat("f:\n"); print(unname(M$f))
  cat("sigma:\n"); print(unname(M$sigma))
  cat("f.se:\n"); print(unname(M$f.se))
  n <- ncol(M$Mack.ProcessRisk)
  cat("process risk by origin:\n"); print(unname(M$Mack.ProcessRisk[, n]))
  cat("parameter risk by origin:\n"); print(unname(M$Mack.ParameterRisk[, n]))
  cat("total process, parameter:\n")
  print(c(unname(M$Total.ProcessRisk[n]), unname(M$Total.ParameterRisk[n])))
}

# 1. RAA, volume-weighted, Mack's rule for the last sigma.
show_mack("RAA Mack", MackChainLadder(RAA, est.sigma = "Mack"))
# 2. GenIns (Taylor & Ashe), same settings.
show_mack("GenIns Mack", MackChainLadder(GenIns, est.sigma = "Mack"))
# 3. Tail factors.
show_mack("RAA tail 1.05", MackChainLadder(RAA, est.sigma = "Mack", tail = 1.05))
show_mack("GenIns tail 1.02", MackChainLadder(GenIns, est.sigma = "Mack", tail = 1.02))
# 4. Simple average of link ratios (alpha = 0).
show_mack("RAA simple (alpha = 0)", MackChainLadder(RAA, est.sigma = "Mack", alpha = 0))

# 4b. More origin years than development periods: RAA cut to its first 6 development periods
#     (1981-1985 fully developed). MackChainLadder handles it; BootChainLadder refuses it.
show_mack("RAA[, 1:6] Mack", MackChainLadder(RAA[, 1:6], est.sigma = "Mack"))

# 5. Bornhuetter-Ferguson and Cape Cod by plain arithmetic on a small Friedland-style example
#    (R's ChainLadder has no BF or Stanard-Buhlmann function), as a cross-check of the hand values.
tri <- matrix(c(1000, 1500, 1650, 1700,
                1100, 1700, 1850, NA,
                1250, 1900, NA, NA,
                1400, NA, NA, NA), nrow = 4, byrow = TRUE)
tri <- as.triangle(tri)
prem <- c(2500, 2600, 2800, 3000)
f <- MackChainLadder(tri, est.sigma = "Mack")$f[1:3]
cdf <- rev(cumprod(rev(c(f, 1))))   # factor to ultimate from each development column
latest <- getLatestCumulative(tri)
cdf_o <- cdf[c(4, 3, 2, 1)]          # each origin's latest column is 4, 3, 2, 1
cat("\n==== BF / Cape Cod example ====\n")
cat("f:\n"); print(f)
cat("cdf by origin:\n"); print(cdf_o)
bf_ibnr <- prem * 0.65 * (1 - 1 / cdf_o)
cat("BF IBNR (ELR 0.65):\n"); print(bf_ibnr); print(sum(bf_ibnr))
elr_cc <- sum(latest) / sum(prem / cdf_o)
cat("Cape Cod ELR:\n"); print(elr_cc)
cc_ibnr <- prem * elr_cc * (1 - 1 / cdf_o)
cat("Cape Cod IBNR:\n"); print(cc_ibnr); print(sum(cc_ibnr))

# 6. England & Verrall ODP bootstrap (gamma process). Random numbers differ from numpy's, so
#    the tests compare the distribution summary with a tolerance, not digit for digit.
for (s in 1:3) {
  B <- BootChainLadder(RAA, R = 20000, process.distr = "gamma", seed = s)
  cat("\n==== RAA BootChainLadder gamma, R = 20000, seed =", s, "====\n")
  print(summary(B, probs = c(0.75, 0.9, 0.95, 0.995))$Totals)
}
B <- BootChainLadder(RAA, R = 20000, process.distr = "gamma", seed = 1)
print(summary(B, probs = c(0.75, 0.9, 0.95, 0.995))$ByOrigin)
B <- BootChainLadder(RAA, R = 20000, process.distr = "od.pois", seed = 1)
cat("\n==== RAA BootChainLadder od.pois, R = 20000, seed = 1 ====\n")
print(summary(B, probs = c(0.75, 0.9, 0.95, 0.995))$Totals)
# Pearson scale parameter phi = sum(unscaled residual^2) / (N - p); adjusted residuals are
# unscaled * sqrt(N / (N - p)), N = 55, p = 19.
# The residual array is NA below the diagonal, so na.rm = TRUE.
cat("phi:\n"); print(sum(B$ChainLadder.Residuals^2, na.rm = TRUE) * (55 - 19) / 55 / 36)
cat("residuals in the pool (not NA):\n"); print(sum(!is.na(B$ChainLadder.Residuals)))
