# Reference numbers for tests/test_loss_models.py (plainmetrics 0.5.0, part m).
# R 4.3.3, actuar 3.3-4, MASS 7.3-60. Run: Rscript tests/reference/loss_models.R
suppressMessages({library(actuar); library(MASS)})
options(digits = 15)
show <- function(label, x) cat(label, ":", format(x, digits = 15), "\n")

# ---------------------------------------------------------------------------------------------
# 1. Limited expected values E[min(X, c)^k] (actuar lev* functions)
# ---------------------------------------------------------------------------------------------
cs <- c(0.5, 100, 2500, 1e5)
show("levexp k1", levexp(cs, rate = 1/1000)); show("levexp k2", levexp(cs, rate = 1/1000, order = 2))
show("levgamma k1", levgamma(cs, 2.5, scale = 800)); show("levgamma k2", levgamma(cs, 2.5, scale = 800, order = 2))
show("levlnorm k1", levlnorm(cs, 6.5, 1.2)); show("levlnorm k2", levlnorm(cs, 6.5, 1.2, order = 2))
show("levweibull k1", levweibull(cs, 0.8, 900)); show("levweibull k2", levweibull(cs, 0.8, 900, order = 2))
show("levpareto k1", levpareto(cs, 3, 2000)); show("levpareto k2", levpareto(cs, 3, 2000, order = 2))
show("levpareto a1.5 k2", levpareto(cs, 1.5, 2000, order = 2))
show("levllogis k1", levllogis(cs, 3, scale = 1000)); show("levllogis k2", levllogis(cs, 3, scale = 1000, order = 2))
show("levllogis g1.5 k2", levllogis(cs, 1.5, scale = 1000, order = 2))
show("levllogis g0.8 k1", levllogis(cs, 0.8, scale = 1000))
# actuar's levpareto returns NaN at shape = 1 (order 1) and shape = 2 (order 2): integrate S(x) instead.
lev_int <- function(c, k, S) integrate(function(x) k * x^(k - 1) * S(x), 0, c, rel.tol = 1e-13)$value
show("pareto a1 k1 (integrate)", sapply(cs, lev_int, k = 1, S = function(x) ppareto(x, 1, 2000, lower.tail = FALSE)))
show("pareto a2 k2 (integrate)", sapply(cs, lev_int, k = 2, S = function(x) ppareto(x, 2, 2000, lower.tail = FALSE)))

# ---------------------------------------------------------------------------------------------
# 2. Maximum likelihood fits
# ---------------------------------------------------------------------------------------------
claims80 <- c(347, 2213, 727, 5272, 2636, 247, 1103, 494, 3709, 6226, 1768, 3176, 2907, 2120, 346, 1451,
              6345, 3578, 1695, 1746, 172, 3634, 3642, 4689, 878, 2464, 5531, 3662, 1183, 4823, 3609, 2148,
              717, 1719, 1305, 585, 1000, 1800, 1456, 1353, 6302, 2593, 4310, 1412, 449, 738, 211, 793,
              1956, 2293, 1774, 68, 2792, 5135, 1146, 1348, 17, 2513, 4389, 4813, 2381, 1717, 2309, 3943,
              636, 290, 1059, 578, 2328, 1732, 602, 573, 208, 59, 1337, 2739, 632, 4153, 1622, 2349)
# (generated once with set.seed(2027); round(rgamma(80, shape = 1.4, scale = 1500)))

# MASS::fitdistr (untruncated) with careful starting values and a tight tolerance.
f_exp <- fitdistr(claims80, "exponential")
f_gam <- fitdistr(claims80 / 1000, "gamma", control = list(reltol = 1e-14))  # rescaled: rate * 1000
f_lno <- fitdistr(claims80, "lognormal")
f_wei <- fitdistr(claims80 / 1000, "weibull", control = list(reltol = 1e-14))
show("fitdistr exp rate", f_exp$estimate); show("fitdistr exp loglik", f_exp$loglik)
show("fitdistr gamma shape, rate/1000", f_gam$estimate)
show("fitdistr gamma loglik (data/1000)", f_gam$loglik)
show("fitdistr lnorm", f_lno$estimate); show("fitdistr lnorm loglik", f_lno$loglik)
show("fitdistr weibull shape, scale/1000", f_wei$estimate)

# One general likelihood with truncation at d (scalar) and censoring flags, maximised by optim on
# log-parameters with a very tight tolerance.
dens <- list(
  exponential = function(x, p) dexp(x, 1/p[1], log = TRUE),
  gamma = function(x, p) dgamma(x, p[1], scale = p[2], log = TRUE),
  lognormal = function(x, p) dlnorm(x, p[1], p[2], log = TRUE),
  weibull = function(x, p) dweibull(x, p[1], p[2], log = TRUE),
  pareto = function(x, p) dpareto(x, p[1], p[2], log = TRUE),
  loglogistic = function(x, p) dllogis(x, p[1], scale = p[2], log = TRUE))
surv <- list(
  exponential = function(x, p) pexp(x, 1/p[1], lower.tail = FALSE, log.p = TRUE),
  gamma = function(x, p) pgamma(x, p[1], scale = p[2], lower.tail = FALSE, log.p = TRUE),
  lognormal = function(x, p) plnorm(x, p[1], p[2], lower.tail = FALSE, log.p = TRUE),
  weibull = function(x, p) pweibull(x, p[1], p[2], lower.tail = FALSE, log.p = TRUE),
  pareto = function(x, p) ppareto(x, p[1], p[2], lower.tail = FALSE, log.p = TRUE),
  loglogistic = function(x, p) pllogis(x, p[1], scale = p[2], lower.tail = FALSE, log.p = TRUE))
tr <- function(name, v) if (name == "lognormal") c(v[1], exp(v[2])) else exp(v)
loglik <- function(name, p, x, cens, d) {
  ll <- sum(dens[[name]](x[!cens], p))
  if (any(cens)) ll <- ll + sum(surv[[name]](x[cens], p))
  if (d > 0) ll <- ll - length(x) * surv[[name]](d, p)
  ll
}
fit_ml <- function(name, x, cens, d, start) {
  nll <- function(v) -loglik(name, tr(name, v), x, cens, d)
  o <- optim(start, nll, control = list(reltol = 1e-15, maxit = 50000))
  for (i in 1:5) o <- optim(o$par, nll, method = "BFGS", control = list(reltol = 1e-16, maxit = 10000))
  list(par = tr(name, o$par), loglik = -o$value)
}
starts <- list(exponential = log(2000), gamma = c(log(1.4), log(1500)), lognormal = c(7.3, log(1)),
               weibull = c(log(1.2), log(2300)), pareto = c(log(5), log(8000)), loglogistic = c(log(2), log(1700)))
run_fits <- function(label, x, cens, d) {
  for (nm in names(dens)) {
    st <- if (nm == "exponential") starts[[nm]] else starts[[nm]]
    if (nm == "exponential") {
      nll <- function(v) -loglik(nm, exp(v), x, cens, d)
      o <- optimize(nll, c(log(10), log(1e6)), tol = 1e-14)
      r <- list(par = exp(o$minimum), loglik = -o$objective)
    } else r <- fit_ml(nm, x, cens, d, st)
    show(paste(label, nm, "par"), r$par); show(paste(label, nm, "loglik"), r$loglik)
  }
}
run_fits("plain", claims80, rep(FALSE, 80), 0)
xt <- claims80[claims80 > 500]
run_fits("trunc500", xt, rep(FALSE, length(xt)), 500)
xc <- pmin(claims80, 5000); cc <- claims80 >= 5000
run_fits("cens5000", xc, cc, 0)
xtc <- pmin(xt, 5000); ctc <- xt >= 5000
run_fits("trunc500cens5000", xtc, ctc, 500)
# actuar's dental data (KPW): untruncated fits.
starts <- list(exponential = log(300), gamma = c(log(1), log(300)), lognormal = c(5, log(1)),
               weibull = c(log(1), log(300)), pareto = c(log(3), log(700)), loglogistic = c(log(1.3), log(160)))
run_fits("dental", dental, rep(FALSE, 10), 0)

# ---------------------------------------------------------------------------------------------
# 3. Kolmogorov-Smirnov and Anderson-Darling statistics (KPW 16.4)
# ---------------------------------------------------------------------------------------------
# Untruncated: KS from ks.test, AD from the classical formula, at the lognormal MLE of claims80.
lx <- log(claims80); mu <- mean(lx); sg <- sqrt(mean((lx - mu)^2))
show("ks plain lognormal", ks.test(claims80, "plnorm", mu, sg)$statistic)
u <- sort(plnorm(claims80, mu, sg)); n <- 80
show("ad plain lognormal", -n - mean((2 * (1:n) - 1) * (log(u) + log(1 - rev(u)))))
# Truncated at 500 and censored at 5000: integrate the definition directly,
# A^2 = n * int_t^u (Fn - F*)^2 / (F* (1 - F*)) dF*, and KS on a fine grid, at the gamma MLE.
pg <- fit_ml("gamma", xtc, ctc, 500, c(log(1.4), log(1500)))$par
show("trunc500cens5000 gamma par (again)", pg)
Fs <- function(z) (pgamma(z, pg[1], scale = pg[2]) - pgamma(500, pg[1], scale = pg[2])) /
  pgamma(500, pg[1], scale = pg[2], lower.tail = FALSE)
n <- length(xtc); obs <- sort(xtc[!ctc])
Fn <- function(z) sapply(z, function(zz) sum(obs <= zz) / n)
brk <- c(500, unique(obs), 5000)
ad <- 0
for (j in seq_len(length(brk) - 1)) {
  a <- brk[j]; b <- brk[j + 1]; fn <- Fn(a)
  g <- function(z) (fn - Fs(z))^2 / (Fs(z) * (1 - Fs(z))) * dgamma(z, pg[1], scale = pg[2]) /
    pgamma(500, pg[1], scale = pg[2], lower.tail = FALSE)
  ad <- ad + integrate(g, a, b, rel.tol = 1e-12, subdivisions = 1000)$value
}
show("ad trunc500cens5000 gamma (integrate)", n * ad)
zs <- sort(unique(obs)); ks <- max(abs(Fn(zs) - Fs(zs)), abs(c(0, Fn(zs)[-length(zs)]) - Fs(zs)), abs(Fn(5000) - Fs(5000)))
show("ks trunc500cens5000 gamma", ks)

# ---------------------------------------------------------------------------------------------
# 4. Coverage modifications (KPW Theorems 8.7-8.8) and actuar::coverage
# ---------------------------------------------------------------------------------------------
cov_check <- function(label, pfun, levfun, d, u, a, r, franchise, ...) {
  ds <- d / (1 + r); us <- u / (1 + r)
  S <- function(x) pfun(x, ..., lower.tail = FALSE)
  e1 <- function(x) levfun(x, ..., order = 1)
  pl <- a * (1 + r) * (e1(us) - e1(ds)) + if (franchise) a * d * S(ds) else 0
  show(paste(label, "per loss (lev)"), pl); show(paste(label, "per payment (lev)"), pl / S(ds))
  # Same numbers by integrating the survival function of actuar::coverage's cdf.
  top <- if (is.finite(u)) a * u else Inf
  for (pl_flag in c(TRUE, FALSE)) {
    Fy <- coverage(cdf = pfun, deductible = d, limit = u, coinsurance = a, inflation = r,
                   franchise = franchise, per.loss = pl_flag)
    val <- integrate(function(y) 1 - Fy(y, ...), 0, top, rel.tol = 1e-12, subdivisions = 2000)$value
    show(paste(label, if (pl_flag) "per loss (coverage)" else "per payment (coverage)"), val)
  }
  # Second moment per loss by integrating 2 y (1 - F(y)).
  Fy <- coverage(cdf = pfun, deductible = d, limit = u, coinsurance = a, inflation = r,
                 franchise = franchise, per.loss = TRUE)
  m2 <- integrate(function(y) 2 * y * (1 - Fy(y, ...)), 0, top, rel.tol = 1e-12, subdivisions = 2000)$value
  show(paste(label, "variance per loss (coverage)"), m2 - pl^2)
  show(paste(label, "variance per payment (coverage)"), m2 / S(ds) - (pl / S(ds))^2)
  show(paste(label, "LER"), e1(ds) / levfun(Inf, ..., order = 1))
}
cov_check("pareto", ppareto, levpareto, 500, 3000, 0.8, 0.1, FALSE, shape = 3, scale = 2000)
cov_check("pareto franchise", ppareto, levpareto, 500, 3000, 0.8, 0.1, TRUE, shape = 3, scale = 2000)
cov_check("gamma", pgamma, levgamma, 1, 7, 1, 0, FALSE, shape = 3, rate = 1)
cov_check("lnorm", plnorm, levlnorm, 1000, 25000, 0.9, 0.05, FALSE, meanlog = 7, sdlog = 1.5)
cov_check("weibull franchise", pweibull, levweibull, 200, 5000, 1, 0.03, TRUE, shape = 0.9, scale = 1500)
show("pareto per loss no inflation", 0.8 * (levpareto(3000, 3, 2000) - levpareto(500, 3, 2000)))

# ---------------------------------------------------------------------------------------------
# 5. Aggregate losses: actuar::discretize + aggregateDist(recursive), VaR, CTE
# ---------------------------------------------------------------------------------------------
agg <- function(label, method, h, pfun, levfun, qup, freq, ...) {
  m <- ceiling(qup / h)
  if (method == "unbiased") {
    fx <- discretize(pfun(x), from = 0, to = m * h, step = h, method = "unbiased", lev = levfun(x))
    fx[length(fx)] <- fx[length(fx)] + (1 - pfun(m * h))      # keep the tail mass (as plainmetrics)
  } else {
    fx <- discretize(pfun(x), from = 0, to = m * h, step = h, method = "rounding")
    fx[length(fx)] <- fx[length(fx)] + (1 - pfun((m - 0.5) * h))
  }
  Fs <- aggregateDist("recursive", model.freq = freq, model.sev = fx, x.scale = h, ..., tol = 1e-10, maxit = 1e5)
  xs <- knots(Fs); fs <- diff(c(0, Fs(xs)))
  show(paste(label, "n severity points"), length(fx))
  show(paste(label, "first pmf"), fs[1:6])
  show(paste(label, "mean"), mean(Fs))
  show(paste(label, "VaR"), VaR(Fs, c(0.9, 0.95, 0.99, 0.995)))
  show(paste(label, "CTE"), CTE(Fs, c(0.9, 0.95, 0.99, 0.995)))
  show(paste(label, "stop loss d=20,30"), c(sum(pmax(xs - 20, 0) * fs), sum(pmax(xs - 30, 0) * fs)))
}
qg <- qgamma(1e-12, 2, 1, lower.tail = FALSE)
agg("pois-gamma unbiased", "unbiased", 0.5, function(x) pgamma(x, 2, 1), function(x) levgamma(x, 2, 1), qg,
    "poisson", lambda = 10)
agg("pois-gamma rounding", "rounding", 0.5, function(x) pgamma(x, 2, 1), function(x) levgamma(x, 2, 1), qg,
    "poisson", lambda = 10)
agg("negbin-gamma unbiased", "unbiased", 0.25, function(x) pgamma(x, 2, 1), function(x) levgamma(x, 2, 1), qg,
    "negative binomial", size = 4, prob = 0.3)
agg("binom-gamma rounding", "rounding", 0.25, function(x) pgamma(x, 2, 1), function(x) levgamma(x, 2, 1), qg,
    "binomial", size = 20, prob = 0.4)
ql <- qlnorm(1e-12, 0, 0.8, lower.tail = FALSE)
agg("pois-lnorm unbiased", "unbiased", 0.05, function(x) plnorm(x, 0, 0.8), function(x) levlnorm(x, 0, 0.8), ql,
    "poisson", lambda = 12)

# Simulation (sanity only: R's and numpy's random numbers differ).
set.seed(1)
Fsim <- aggregateDist("simulation", model.freq = expression(y = rpois(10)),
                      model.sev = expression(y = rgamma(2, 1)), nb.simul = 200000)
show("simulation mean (exact 20)", mean(Fsim))
show("simulation VaR", VaR(Fsim, c(0.9, 0.95, 0.99, 0.995)))
show("simulation CTE", CTE(Fsim, c(0.9, 0.95, 0.99, 0.995)))

# ---------------------------------------------------------------------------------------------
# 6. Grouped losses: actuar::gdental (KPW), direct optim of sum n_j log[F(c_j) - F(c_j-1)]
# ---------------------------------------------------------------------------------------------
cj <- c(0, 25, 50, 100, 150, 250, 500, 1000, 1500, 2500, 4000)
nj <- c(30, 31, 57, 42, 65, 84, 45, 10, 11, 3)
stopifnot(all(nj == gdental$nj))
cdfs <- list(
  exponential = function(x, p) pexp(x, 1/p[1], lower.tail = FALSE),
  gamma = function(x, p) pgamma(x, p[1], scale = p[2], lower.tail = FALSE),
  lognormal = function(x, p) plnorm(x, p[1], p[2], lower.tail = FALSE),
  weibull = function(x, p) pweibull(x, p[1], p[2], lower.tail = FALSE),
  pareto = function(x, p) ppareto(x, p[1], p[2], lower.tail = FALSE),
  loglogistic = function(x, p) pllogis(x, p[1], scale = p[2], lower.tail = FALSE))
gll <- function(name, p, cj, nj, d) {
  s <- cdfs[[name]](cj, p)
  sum(nj * log(s[-length(s)] - s[-1])) - (if (d > 0) sum(nj) * log(cdfs[[name]](d, p)) else 0)
}
chisq_open <- function(name, p, cj, nj, d) {
  s <- cdfs[[name]](cj, p); s[length(s)] <- 0
  e <- sum(nj) * (s[-length(s)] - s[-1]) / (if (d > 0) cdfs[[name]](d, p) else 1)
  x2 <- sum((nj - e)^2 / e); df <- length(nj) - 1 - length(p)
  c(x2, pchisq(x2, df, lower.tail = FALSE))
}
gstarts <- list(exponential = log(300), gamma = c(log(1), log(300)), lognormal = c(5, log(1)),
                weibull = c(log(1), log(300)), pareto = c(log(3), log(700)), loglogistic = c(log(1.3), log(160)))
run_grouped <- function(label, cj, nj, d) {
  for (nm in names(cdfs)) {
    if (nm == "exponential") {
      o <- optimize(function(v) -gll(nm, exp(v), cj, nj, d), c(log(1), log(1e5)), tol = 1e-14)
      r <- list(par = exp(o$minimum), loglik = -o$objective)
    } else {
      nll <- function(v) -gll(nm, tr(nm, v), cj, nj, d)
      o <- optim(gstarts[[nm]], nll, control = list(reltol = 1e-15, maxit = 50000))
      for (i in 1:5) o <- optim(o$par, nll, method = "BFGS", control = list(reltol = 1e-16, maxit = 10000))
      r <- list(par = tr(nm, o$par), loglik = -o$value)
    }
    show(paste(label, nm, "par"), r$par); show(paste(label, nm, "loglik"), r$loglik)
    show(paste(label, nm, "chi-square, p"), chisq_open(nm, r$par, cj, nj, d))
  }
}
run_grouped("gdental", cj, nj, 0)
# The same groups with an open last group (above 2500) and the first two groups left out, truncated at 50.
run_grouped("gdental open trunc50", c(50, 100, 150, 250, 500, 1000, 1500, 2500, Inf), nj[3:10], 50)
