# Reference numbers for tests/test_efficiency.py and tests/test_nls.py. Run from the repository root:
#   Rscript tests/reference/efficiency.R
# DEA is solved with lpSolve (an independent LP solver); the stochastic frontier likelihoods are written out
# by hand (Aigner, Lovell and Schmidt, 1977; Meeusen and van den Broeck, 1977) and maximised with optim().
options(digits = 10)
suppressMessages(library(lpSolve))
h <- read.csv("tests/data/hospitals.csv"); X <- as.matrix(h[, 2:3]); Y <- as.matrix(h[, 4:5]); n <- nrow(h)
dea_in <- function(o, vrs = FALSE) {
  obj <- c(1, rep(0, n))
  A <- rbind(cbind(-X[o, ], t(X)), cbind(0, t(Y)))
  dir <- c(rep("<=", 2), rep(">=", 2)); rhs <- c(0, 0, Y[o, ])
  if (vrs) { A <- rbind(A, c(0, rep(1, n))); dir <- c(dir, "="); rhs <- c(rhs, 1) }
  lp("min", obj, A, dir, rhs)$objval
}
dea_out <- function(o) {
  obj <- c(1, rep(0, n))
  A <- rbind(cbind(0, t(X)), cbind(-Y[o, ], t(Y)))
  lp("max", obj, A, c("<=", "<=", ">=", ">="), c(X[o, ], 0, 0))$objval
}
cat("CRS-in", sapply(1:n, dea_in), "\n")
cat("VRS-in", sapply(1:n, dea_in, vrs = TRUE), "\n")
cat("CRS-out phi", sapply(1:n, dea_out), "\n")
d <- read.csv("tests/data/sfa_sim.csv"); y <- d$lny; Xs <- cbind(1, d$lnk, d$lnl)
hn <- function(t) { b <- t[1:3]; sv <- exp(t[4]); su <- exp(t[5]); e <- y - Xs %*% b; s <- sqrt(su^2 + sv^2)
  -sum(log(2) - log(s) + dnorm(e / s, log = TRUE) + pnorm(-e * (su / sv) / s, log.p = TRUE)) }
ex <- function(t) { b <- t[1:3]; sv <- exp(t[4]); su <- exp(t[5]); e <- y - Xs %*% b
  -sum(-log(su) + sv^2 / (2 * su^2) + e / su + pnorm(-e / sv - sv / su, log.p = TRUE)) }
st <- c(coef(lm(y ~ d$lnk + d$lnl)), log(0.15), log(0.3))
o1 <- optim(st, hn, method = "BFGS", control = list(reltol = 1e-14, maxit = 10000))
o1 <- optim(o1$par, hn, method = "Nelder-Mead", control = list(reltol = 1e-14, maxit = 20000))
o1 <- optim(o1$par, hn, method = "BFGS", control = list(reltol = 1e-14, maxit = 10000), hessian = TRUE)
cat("HN par", o1$par[1:3], exp(o1$par[4:5]), "llf", -o1$value, "\n")
b <- o1$par[1:3]; sv <- exp(o1$par[4]); su <- exp(o1$par[5]); e <- as.vector(y - Xs %*% b)
s2 <- su^2 + sv^2; ms <- -e * su^2 / s2; ss <- su * sv / sqrt(s2)
bc <- exp(-ms + ss^2 / 2) * pnorm(ms / ss - ss) / pnorm(ms / ss); cat("HN BC eff[1:3]", bc[1:3], "mean", mean(bc), "\n")
o2 <- optim(o1$par, ex, method = "Nelder-Mead", control = list(reltol = 1e-14, maxit = 20000))
o2 <- optim(o2$par, ex, method = "Nelder-Mead", control = list(reltol = 1e-14, maxit = 20000))
o2 <- optim(o2$par, ex, method = "BFGS", control = list(reltol = 1e-14, maxit = 10000))
cat("EXP par", o2$par[1:3], exp(o2$par[4:5]), "llf", -o2$value, "\n")
P <- subset(read.csv("tests/data/puromycin.csv"), state == "treated")
m <- nls(rate ~ Vm * conc / (K + conc), data = P, start = list(Vm = 200, K = 0.05))
cat("NLS", coef(m), sqrt(diag(vcov(m))), summary(m)$sigma, "\n")
