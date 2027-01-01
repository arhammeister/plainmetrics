# Reference numbers for tests/test_risk_theory.py (plainmetrics 0.5.0, part m).
# R 4.3.3, actuar 3.3-4. No copula package is installed, so the copula formulas are checked against
# textbook identities (Nelsen) evaluated by numerical integration. Run: Rscript tests/reference/risk_theory.R
suppressMessages(library(actuar))
options(digits = 15)
show <- function(label, x) cat(label, ":", format(x, digits = 15), "\n")
lv <- c(0.9, 0.95, 0.99, 0.995)

# ---------------------------------------------------------------------------------------------
# 1. VaR and TVaR
# ---------------------------------------------------------------------------------------------
claims80 <- c(347, 2213, 727, 5272, 2636, 247, 1103, 494, 3709, 6226, 1768, 3176, 2907, 2120, 346, 1451,
              6345, 3578, 1695, 1746, 172, 3634, 3642, 4689, 878, 2464, 5531, 3662, 1183, 4823, 3609, 2148,
              717, 1719, 1305, 585, 1000, 1800, 1456, 1353, 6302, 2593, 4310, 1412, 449, 738, 211, 793,
              1956, 2293, 1774, 68, 2792, 5135, 1146, 1348, 17, 2513, 4389, 4813, 2381, 1717, 2309, 3943,
              636, 290, 1059, 578, 2328, 1732, 602, 573, 208, 59, 1337, 2739, 632, 4153, 1622, 2349)
lv_data <- c(0.5, 0.9, 0.95, 0.975)
v <- quantile(claims80, lv_data, type = 1, names = FALSE)
show("empirical VaR (type 1)", v)
show("empirical TVaR E[X | X > VaR]", sapply(v, function(q) mean(claims80[claims80 > q])))

# Closed forms against numerical integration of E[X | X > VaR] = int_VaR^inf x f(x) dx / (1 - p).
tv <- function(q, d, ...) sapply(seq_along(q), function(i)
  integrate(function(x) x * d(x, ...), q[i], Inf, rel.tol = 1e-13)$value / (1 - lv[i]))
q <- qnorm(lv, 100, 15); show("normal VaR", q); show("normal TVaR (integrate)", tv(q, dnorm, 100, 15))
q <- qlnorm(lv, 7, 0.9); show("lognormal VaR", q); show("lognormal TVaR (integrate)", tv(q, dlnorm, 7, 0.9))
q <- qexp(lv, 1/1000); show("exponential VaR", q); show("exponential TVaR (integrate)", tv(q, dexp, 1/1000))
q <- qpareto(lv, 3, 2000); show("pareto VaR", q); show("pareto TVaR (integrate)", tv(q, dpareto, 3, 2000))
q <- qgamma(lv, 2.5, scale = 800); show("gamma VaR", q); show("gamma TVaR (integrate)", tv(q, dgamma, 2.5, scale = 800))
q <- qweibull(lv, 0.8, 900); show("weibull VaR", q); show("weibull TVaR (integrate)", tv(q, dweibull, 0.8, 900))
q <- qllogis(lv, 3, scale = 1000); show("llogis VaR", q); show("llogis TVaR (integrate)", tv(q, dllogis, 3, scale = 1000))

# actuar::VaR and actuar::CTE on an aggregateDist (Poisson(10) x gamma(2, 1), step 0.5, unbiased; the
# tail mass of the severity is kept at the last point, as plainmetrics does).
h <- 0.5; m <- ceiling(qgamma(1e-12, 2, 1, lower.tail = FALSE) / h)
fx <- discretize(pgamma(x, 2, 1), from = 0, to = m * h, step = h, method = "unbiased", lev = levgamma(x, 2, 1))
fx[length(fx)] <- fx[length(fx)] + pgamma(m * h, 2, 1, lower.tail = FALSE)
Fs <- aggregateDist("recursive", model.freq = "poisson", model.sev = fx, lambda = 10, x.scale = h,
                    tol = 1e-10, maxit = 1e5)
show("aggregate VaR", VaR(Fs, lv)); show("aggregate CTE", CTE(Fs, lv))
# Same with lambda = 3 and step 0.25 (a second check).
h <- 0.25; m <- ceiling(qgamma(1e-12, 2, 1, lower.tail = FALSE) / h)
fx <- discretize(pgamma(x, 2, 1), from = 0, to = m * h, step = h, method = "unbiased", lev = levgamma(x, 2, 1))
fx[length(fx)] <- fx[length(fx)] + pgamma(m * h, 2, 1, lower.tail = FALSE)
Fs <- aggregateDist("recursive", model.freq = "poisson", model.sev = fx, lambda = 3, x.scale = h,
                    tol = 1e-10, maxit = 1e5)
show("aggregate2 VaR", VaR(Fs, lv)); show("aggregate2 CTE", CTE(Fs, lv))

# ---------------------------------------------------------------------------------------------
# 2. Copulas: Kendall's tau and the tau-theta relations
# ---------------------------------------------------------------------------------------------
x40 <- c(3260, 291, 472, 604, 364, 373, 1412, 767, 940, 3114, 1088, 3951, 3251, 1063, 2699, 1174, 392, 659,
         836, 1638, 1495, 1373, 1972, 237, 1935, 962, 1415, 1275, 360, 676, 401, 1385, 912, 790, 600, 531,
         1647, 319, 752, 1056)
y40 <- c(2913, 138, 232, 151, 187, 189, 1327, 530, 465, 2341, 424, 1839, 1785, 1283, 1764, 690, 100, 407, 442,
         420, 674, 656, 1144, 277, 987, 843, 954, 1086, 478, 516, 317, 356, 302, 235, 125, 138, 424, 158, 359,
         1921)
# (generated once with set.seed(7) from a Gaussian copula with gamma and lognormal margins)
show("kendall tau (tau-b)", cor(x40, y40, method = "kendall"))
# Archimedean copulas: tau = 1 + 4 int_0^1 phi(t) / phi'(t) dt (Genest and MacKay; Nelsen Cor. 5.1.4).
tau_arch <- function(phi, dphi) 1 + 4 * integrate(function(t) phi(t) / dphi(t), 0, 1, rel.tol = 1e-12,
                                                 subdivisions = 5000)$value
th <- 2; show("clayton tau(theta=2)", tau_arch(function(t) (t^-th - 1) / th, function(t) -t^(-th - 1)))
th <- 0.8571428571428572
show("clayton tau(theta=6/7)", tau_arch(function(t) (t^-th - 1) / th, function(t) -t^(-th - 1)))
th <- 2.5; show("gumbel tau(theta=2.5)", tau_arch(function(t) (-log(t))^th, function(t) -th * (-log(t))^(th - 1) / t))
# Frank: phi(t) / phi'(t) = log((exp(-th t) - 1) / (exp(-th) - 1)) (exp(th t) - 1) / th, integrated in
# two pieces so that integrate() reaches its tolerance.
fr <- function(th) {
  g <- if (th > 0) function(t) (expm1(th * t) / th) * (log1p(-exp(-th * t)) - log1p(-exp(-th)))
       else function(t) (log(expm1(-th * t)) - log(expm1(-th))) * expm1(th * t) / th
  1 + 4 * (integrate(g, 0, 0.5, rel.tol = 1e-12)$value + integrate(g, 0.5, 1, rel.tol = 1e-12)$value)
}
show("frank tau(theta = 5, -5, 0.5, 30)", c(fr(5), fr(-5), fr(0.5), fr(30)))
show("frank theta for tau = 0.5 (uniroot)", uniroot(function(th) fr(th) - 0.5, c(1, 20), tol = 1e-13)$root)
show("frank theta for tau = -0.3 (uniroot)", uniroot(function(th) fr(th) + 0.3, c(-20, -0.1), tol = 1e-13)$root)
# Elliptical copulas: tau = 2 asin(rho) / pi, so rho = sin(pi tau / 2).
show("gaussian rho for tau = 0.6136077", sin(pi * cor(x40, y40, method = "kendall") / 2))
# t copula tail dependence 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho))) at rho = 0.5, nu = 4.
show("t tail dependence rho=0.5 nu=4", 2 * pt(-sqrt(5 * 0.5 / 1.5), 5))

# ---------------------------------------------------------------------------------------------
# 3. Ruin theory: actuar::adjCoef and actuar::ruin
# ---------------------------------------------------------------------------------------------
# adjCoef minimises (h(x) - 1)^2, so it is accurate to about 1e-6; uniroot gives the root to 1e-13.
show("adjCoef exponential mean 1, loading 0.2", adjCoef(mgfexp, premium.rate = 1.2, upper = 1))
show("exact theta/((1+theta) mu)", 0.2 / 1.2)
show("adjCoef gamma(2, rate 2), loading 0.25",
     adjCoef(mgfgamma(x, 2, 2), premium.rate = 1.25, upper = 2))
show("uniroot gamma", uniroot(function(r) mgfgamma(r, 2, 2) - 1 - 1.25 * r, c(1e-8, 2 - 1e-10), tol = 1e-15)$root)
mw <- function(r) sapply(r, function(rr) integrate(function(x) exp(rr * x + dweibull(x, 1.5, 1, log = TRUE)), 0, Inf,
                                                   rel.tol = 1e-13)$value)
muw <- gamma(1 + 1/1.5)
show("adjCoef weibull(1.5, 1), loading 0.3", adjCoef(mw(x), premium.rate = 1.3 * muw, upper = 5))
show("uniroot weibull", uniroot(function(r) mw(r) - 1 - 1.3 * muw * r, c(1e-6, 3), tol = 1e-15)$root)
# Ruin probabilities, Cramer-Lundberg: exponential claims mean 1, rate 1, premium 1.2.
psi <- ruin(claims = "e", par.claims = list(rate = 1), wait = "e", par.wait = list(rate = 1), premium.rate = 1.2)
show("ruin exponential u = 0, 1, 5, 10", psi(c(0, 1, 5, 10)))
# Erlang(2, rate 2) claims (mean 1), claim rate 2, loading 0.25: premium 2.5.
psi <- ruin(claims = "Erlang", par.claims = list(shape = 2, rate = 2), wait = "e", par.wait = list(rate = 2),
            premium.rate = 2.5)
show("ruin Erlang(2) u = 0, 2, 5", psi(c(0, 2, 5)))
# Erlang(3, rate 0.003) claims (mean 1000), claim rate 5, loading 0.1.
psi <- ruin(claims = "Erlang", par.claims = list(shape = 3, rate = 0.003), wait = "e",
            par.wait = list(rate = 5), premium.rate = 1.1 * 5 * 1000)
show("ruin Erlang(3) u = 0, 1000, 10000", psi(c(0, 1000, 10000)))

# Finite-horizon simulation (sanity only: R's and numpy's random numbers differ).
set.seed(11)
sim_ruin <- function(nsim, lam, Tt, c, u, rclaim) {
  lowest <- numeric(nsim)
  for (i in 1:nsim) {
    k <- rpois(1, lam * Tt)
    if (k == 0) { lowest[i] <- Inf; next }
    t <- sort(runif(k, 0, Tt)); s <- cumsum(rclaim(k))
    lowest[i] <- min(c * t - s)
  }
  sapply(u, function(uu) mean(lowest < -uu))
}
show("simulated ruin exp, T = 50, u = 0, 1, 5, 10", sim_ruin(20000, 1, 50, 1.2, c(0, 1, 5, 10), function(k) rexp(k, 1)))

# ---------------------------------------------------------------------------------------------
# 4. Copula sums by simulation in R (base R and MASS; checks plainmetrics' own simulation)
# ---------------------------------------------------------------------------------------------
set.seed(2027)
nn <- 2e6
q1 <- function(u) qgamma(u, 2, scale = 1000)
q2 <- function(u) qlnorm(u, 7, 0.9)
risk <- function(s, p) { v <- quantile(s, p, type = 1, names = FALSE); c(v, sapply(v, function(q) mean(s[s > q]))) }
# Gaussian copula, tau = 0.5 (rho = sin(pi/4)).
rho <- sin(pi * 0.5 / 2)
z <- MASS::mvrnorm(nn, c(0, 0), matrix(c(1, rho, rho, 1), 2))
s <- q1(pnorm(z[, 1])) + q2(pnorm(z[, 2]))
show("gaussian tau 0.5: VaR 95, 99, TVaR 95, 99", risk(s, c(0.95, 0.99)))
show("gaussian tau 0.5: sample Kendall tau (first 4000)", cor(z[1:4000, 1], z[1:4000, 2], method = "kendall"))
# Clayton copula, tau = 0.5 (theta = 2), Marshall-Olkin with a gamma frailty.
th <- 2; v <- rgamma(nn, 1 / th); e1 <- rexp(nn); e2 <- rexp(nn)
s <- q1((1 + e1 / v)^(-1 / th)) + q2((1 + e2 / v)^(-1 / th))
show("clayton tau 0.5: VaR 95, 99, TVaR 95, 99", risk(s, c(0.95, 0.99)))
# Independence and comonotonic sums, exact: Exp(1000) + Exp(1000) is gamma(2, scale 1000) when independent,
# and 2 Exp(1000) when comonotonic.
p <- c(0.95, 0.99)
qi <- qgamma(p, 2, scale = 1000)
show("independent exp+exp: VaR", qi)
show("independent exp+exp: TVaR (integrate)", sapply(seq_along(p), function(i)
  integrate(function(x) x * dgamma(x, 2, scale = 1000), qi[i], Inf, rel.tol = 1e-13)$value / (1 - p[i])))
show("comonotonic exp+exp: VaR, TVaR", c(2 * qexp(p, 1/1000), 2 * (qexp(p, 1/1000) + 1000)))
