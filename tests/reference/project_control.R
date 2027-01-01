# Reference numbers for tests/test_projects.py and tests/test_project_control.py (plainmetrics 0.5.0).
# Run: Rscript tests/reference/project_control.R   (R 4.3.3, lpSolve from the R library)
options(digits = 12)
suppressMessages(library(lpSolve))
cat("R", R.version.string, " lpSolve", as.character(packageVersion("lpSolve")), "\n")

# ---- Milwaukee Paper Manufacturing (Heizer, Render & Munson, Operations Management, ch. 3) ----------
act  <- c("A", "B", "C", "D", "E", "F", "G", "H")
pred <- list(c(), c(), c("A"), c("A", "B"), c("C"), c("C"), c("D", "E"), c("F", "G"))
dur  <- c(2, 3, 2, 4, 4, 3, 5, 2)
names(dur) <- act
es <- ef <- setNames(numeric(8), act)
for (i in seq_along(act)) {                      # activities are already in a safe order
  es[i] <- if (length(pred[[i]])) max(ef[pred[[i]]]) else 0
  ef[i] <- es[i] + dur[i]
}
len <- max(ef)
succ <- lapply(act, function(a) act[sapply(pred, function(p) a %in% p)])
ls <- lf <- setNames(numeric(8), act)
for (i in rev(seq_along(act))) {
  lf[i] <- if (length(succ[[i]])) min(ls[succ[[i]]]) else len
  ls[i] <- lf[i] - dur[i]
}
cat("CPM length", len, "\n"); print(rbind(ES = es, EF = ef, LS = ls, LF = lf, slack = ls - es))

a <- c(1, 2, 1, 2, 1, 1, 3, 1); m <- c(2, 3, 2, 4, 4, 2, 4, 2); b <- c(3, 4, 3, 6, 7, 9, 11, 3)
te <- (a + 4 * m + b) / 6; v <- ((b - a) / 6)^2
crit <- c(1, 3, 5, 7, 8)                          # A C E G H
cat("PERT variance", sum(v[crit]), " sd", sqrt(sum(v[crit])), " P(T<=16)", pnorm((16 - 15) / sqrt(sum(v[crit]))), "\n")

# Crashing as a linear programme with lpSolve: variables y1..y8 (cuts), s1..s8 (starts).
crash_cost <- function(target) {
  cd <- c(1, 1, 1, 3, 2, 2, 2, 1); nc <- c(22000, 30000, 26000, 48000, 56000, 30000, 80000, 15000)
  cc <- c(22750, 34000, 27000, 49000, 58000, 30500, 84500, 19000)
  slope <- (cc - nc) / (dur - cd)
  rows <- list(); rhs <- c()
  for (j in 1:8) for (p in pred[[j]]) {           # s_p + d_p - y_p <= s_j
    i <- match(p, act); r <- numeric(16); r[i] <- -1; r[8 + i] <- 1; r[8 + j] <- -1
    rows[[length(rows) + 1]] <- r; rhs <- c(rhs, -dur[i])
  }
  for (i in c(8)) { r <- numeric(16); r[i] <- -1; r[8 + i] <- 1; rows[[length(rows) + 1]] <- r; rhs <- c(rhs, target - dur[i]) }
  for (i in 1:8) { r <- numeric(16); r[i] <- 1; rows[[length(rows) + 1]] <- r; rhs <- c(rhs, dur[i] - cd[i]) }
  sol <- lp("min", c(slope, rep(0, 8)), do.call(rbind, rows), rep("<=", length(rhs)), rhs)
  sol$objval
}
cat("crash to 14:", crash_cost(14), " to 13:", crash_cost(13), " to 7:", crash_cost(7), "\n")

# ---- NPV and IRR ------------------------------------------------------------------------------------
npv <- function(rate, cf) sum(cf / (1 + rate)^(seq_along(cf) - 1))
irr <- function(cf) uniroot(function(r) npv(r, cf), c(-0.5, 1), tol = 1e-14)$root
cat("npv(0.08, numpy-financial example)", sprintf("%.10f", npv(0.08, c(-40000, 5000, 8000, 12000, 30000))), "\n")
cat("irr(numpy-financial example)", sprintf("%.12f", irr(c(-100, 39, 59, 55, 20))), "\n")
cafe <- c(-50000, 15000, 18000, 20000, 20000)     # the campus cafe project in the tests and docs
cat("cafe npv(0.1)", sprintf("%.10f", npv(0.1, cafe)), " irr", sprintf("%.12f", irr(cafe)), "\n")
kiosk <- c(-20000, 9000, 9000, 9000)
cat("kiosk npv(0.1)", sprintf("%.10f", npv(0.1, kiosk)), " irr", sprintf("%.12f", irr(kiosk)), "\n")

# ---- Earned value (hand formulas, as a second check) ------------------------------------------------
pv <- c(5, 15, 30, 45, 60, 72, 82, 90, 96, 100) * 1000
ev <- c(4, 12, 25, 38, 50) * 1000; ac <- c(5, 14, 28, 42, 56) * 1000
PV <- pv[5]; EV <- ev[5]; AC <- ac[5]; BAC <- 100000
cpi <- EV / AC; spi <- EV / PV
C <- sum(pv <= EV); ES <- C + (EV - pv[C]) / (pv[C + 1] - pv[C])
cat("EVM SV", EV - PV, "CV", EV - AC, "SPI", spi, "CPI", cpi, "EAC", BAC / cpi, "EAC2", AC + BAC - EV,
    "EAC3", AC + (BAC - EV) / (cpi * spi), "TCPI", (BAC - EV) / (BAC - AC), "ES", ES, "SPIt", ES / 5,
    "IEACt", 10 / (ES / 5), "\n")

# ---- Parametric cost estimate: lm(log(cost) ~ log(size)) and an 80% prediction interval -------------
past <- data.frame(size = c(40, 55, 60, 75, 90, 110, 130, 150),
                   cost = c(120, 150, 168, 190, 228, 262, 300, 335))
fit <- lm(log(cost) ~ log(size), data = past)
print(coef(fit)); cat("a", exp(coef(fit)[1]), " b", coef(fit)[2], " R2", summary(fit)$r.squared, "\n")
p <- predict(fit, newdata = data.frame(size = 100), interval = "prediction", level = 0.8)
cat(sprintf("estimate %.10f low %.10f high %.10f smear %.12f\n", exp(p[1]), exp(p[2]), exp(p[3]),
            mean(exp(residuals(fit)))))
