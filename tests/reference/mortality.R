# Reference numbers for tests/test_mortality.py (plainmetrics 0.5.0).
# Run with: Rscript tests/reference/mortality.R
# R 4.3.3, lifecontingencies 1.7.0, stats (base R). Every data set below is deterministic and is
# rebuilt with the same formulas in the Python tests.
suppressMessages(library(lifecontingencies))
options(digits = 15)
cat("lifecontingencies", as.character(packageVersion("lifecontingencies")), "\n")

## 1. Life table from qx (probs2lifetable closes the table with q = 1 at the next age).
q <- c(0.02, 0.005, 0.004, 0.006, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5)
lt <- probs2lifetable(q, radix = 100000, type = "qx")
cat("\n[1] lx:", lt@lx, "\n")
cat("curtate e0, e3, e9, e10:", exn(lt, 0), exn(lt, 3), exn(lt, 9), exn(lt, 10), "\n")
cat("complete e0, e3, e10:", exn(lt, 0, type = "complete"), exn(lt, 3, type = "complete"),
    exn(lt, 10, type = "complete"), "\n")
cat("T0, T5, L4:", Tx(lt, 0), Tx(lt, 5), Lxt(lt, 4, 1), "\n")
cat("m4 (mxt):", mxt(lt, 4, 1), "\n")

## 2. Illustrative Life Table (Makeham A = 0.0007, B = 0.00005, c = 10^0.04), ages 13 to 140.
A <- 0.0007; B <- 0.00005; cc <- 10^0.04
sp <- function(x) exp(-A * x - B / log(cc) * (cc^x - 1))
x <- 13:140
ilt <- new("lifetable", x = x, lx = 100000 * sp(x) / sp(13), name = "ILT")
cat("\n[2] ILT curtate e50, complete e50:", exn(ilt, 50), exn(ilt, 50, type = "complete"), "\n")
data(soa08Act)
cat("soa08Act curtate e50, complete e50:", exn(soa08Act, 50), exn(soa08Act, 50, type = "complete"), "\n")
cat("10p50, 10q50:", pxt(ilt, 50, 10), qxt(ilt, 50, 10), "\n")
cat("2.6 q 50.3 (linear):", qxt(ilt, 50.3, 2.6, fractional = "linear"), "\n")
cat("0.25 p 50.5 (linear):", pxt(ilt, 50.5, 0.25, fractional = "linear"), "\n")
cat("5|10 q50:", pxt(ilt, 50, 5) - pxt(ilt, 50, 15), "\n")
cat("2.5|1.5 q 60.25:", pxt(ilt, 60.25, 2.5) - pxt(ilt, 60.25, 4), "\n")
cat("soa08Act 10p50, 5|10 q50:", pxt(soa08Act, 50, 10), pxt(soa08Act, 50, 5) - pxt(soa08Act, 50, 15), "\n")

## 3. Mortality data for graduation: ages 40..89, deterministic deaths and central exposures.
age <- 40:89
E <- round(10000 * exp(-0.03 * (age - 40)))
D <- round(E * (0.0007 + 0.00005 * 1.1^(age + 0.5)) * (1 + 0.15 * sin(age)))
cat("\n[3] sum E, sum D:", sum(E), sum(D), "\n")
y <- age + 0.5
g <- glm(D ~ y, family = poisson, offset = log(E))
cat("Gompertz glm coef:", coef(g), "\n")
cat("Gompertz glm se:", sqrt(diag(vcov(g))), "\n")
cat("Gompertz B, c:", exp(coef(g)[1]), exp(coef(g)[2]), "\n")
mu_g <- fitted(g) / E
cat("Gompertz chi2 sum((D-E mu)^2/(E mu)):", sum((D - fitted(g))^2 / fitted(g)), " deviance:", deviance(g), "\n")
nll <- function(p) { mu <- p[1] + exp(p[2] + p[3] * y); if (any(mu <= 0)) return(1e100); -sum(D * log(E * mu) - E * mu) }
grad <- function(p) { e <- exp(p[2] + p[3] * y); mu <- p[1] + e; r <- D / mu - E; -c(sum(r), sum(r * e), sum(r * e * y)) }
st <- c(5e-4, coef(g)[1], coef(g)[2])
o <- optim(st, nll, grad, method = "BFGS", control = list(reltol = 1e-16, maxit = 10000, parscale = c(1e-4, 1, 0.01)))
o <- optim(o$par, nll, grad, method = "BFGS", control = list(reltol = 1e-16, maxit = 10000, parscale = c(1e-4, 1, 0.01)))
cat("Makeham optim A, logB, logc:", o$par, " conv:", o$convergence, " nll:", o$value, "\n")
cat("Makeham A, B, c:", o$par[1], exp(o$par[2]), exp(o$par[3]), "\n")
mu_m <- o$par[1] + exp(o$par[2] + o$par[3] * y)
cat("Makeham chi2:", sum((D - E * mu_m)^2 / (E * mu_m)), "\n")

## 4. Whittaker-Henderson on log crude rates, weights = deaths rescaled to mean 1.
u <- log(D / E)
w <- D / mean(D)
for (z in 2:3) for (h in c(10, 1000)) {
  K <- diff(diag(length(u)), differences = z)
  v <- solve(diag(w) + h * t(K) %*% K, w * u)
  S <- solve(diag(w) + h * t(K) %*% K, diag(w))
  cat(sprintf("\n[4] WH z=%d h=%g: v[1], v[25], v[50] = ", z, h), v[1], v[25], v[50],
      " edf =", sum(diag(S)), "\n")
  ed <- E * exp(v)
  cat("   chi2:", sum((D - ed)^2 / ed), "\n")
}

## 5. Lee-Carter on a deterministic noisy surface: ages 60..69, years 2000..2014.
ages <- 60:69; years <- 2000:2014
a0 <- -5 + 0.09 * (ages - 60)
b0 <- (1 + 0.1 * (ages - 60)) / sum(1 + 0.1 * (ages - 60))
k0 <- -2 * (years - 2007) + 1.5 * sin(years)
k0 <- k0 - mean(k0)
logm <- outer(a0, rep(1, 15)) + outer(b0, k0) + 0.02 * sin(outer(1.3 * seq_along(ages), rep(1, 15)) + outer(rep(1, 10), 0.7 * seq_along(years)))
ax <- rowMeans(logm)
Z <- logm - ax
s <- svd(Z)
bx <- s$u[, 1] / sum(s$u[, 1]); kt <- s$d[1] * s$v[, 1] * sum(s$u[, 1])
cat("\n[5] LC a:", ax, "\n LC b:", bx, "\n LC k:", kt, "\n")
dk <- diff(kt); drift <- mean(dk); sig <- sd(dk)
cat(" drift, sigma:", drift, sig, "\n")
hz <- 1:10
kf <- kt[15] + hz * drift
se <- sig * sqrt(hz + hz^2 / 14)
cat(" k forecast h=1,10:", kf[1], kf[10], " lower95 h=10:", kf[10] - qnorm(0.975) * se[10],
    " upper95 h=10:", kf[10] + qnorm(0.975) * se[10], "\n")
cat(" share of variance explained:", s$d[1]^2 / sum(s$d^2), "\n")
cat(" forecast log m age 65 h=10:", ax[6] + bx[6] * kf[10], "\n")

## 6. CBD on a deterministic noisy logit surface: ages 60..89, years 2000..2014.
ages2 <- 60:89; xbar <- mean(ages2)
k1 <- -3.2 - 0.02 * (years - 2000) + 0.01 * cos(years)
k2 <- 0.1 + 0.0005 * (years - 2000) + 0.0003 * sin(2 * years)
lq <- outer(rep(1, 30), k1) + outer(ages2 - xbar, k2) + 0.01 * sin(outer(0.9 * seq_along(ages2), rep(1, 15)) + outer(rep(1, 30), 1.1 * seq_along(years)))
qq <- 1 / (1 + exp(-lq))
K1 <- K2 <- numeric(15)
for (j in 1:15) { f <- lm(log(qq[, j] / (1 - qq[, j])) ~ I(ages2 - xbar)); K1[j] <- coef(f)[1]; K2[j] <- coef(f)[2] }
cat("\n[6] CBD k1:", K1, "\n CBD k2:", K2, "\n")
dK <- cbind(diff(K1), diff(K2))
mu <- colMeans(dK); Sig <- cov(dK)
cat(" drift:", mu, "\n cov:", Sig, "\n")
k1f <- K1[15] + 10 * mu[1]; k2f <- K2[15] + 10 * mu[2]
se1 <- sqrt(Sig[1, 1] * (10 + 100 / 14))
cat(" k1 h=10:", k1f, " lower95:", k1f - qnorm(0.975) * se1, " k2 h=10:", k2f, "\n")
cat(" forecast q age 75 h=10:", 1 / (1 + exp(-(k1f + k2f * (75 - xbar)))), "\n")

## 7. Multiple decrement table (counts) and associated single-decrement rates under UDD.
tab <- data.frame(x = 30:34, lx = c(10000, 9700, 9405, 9110, 8810),
                  death = c(20, 21, 23, 26, 30), disability = c(30, 34, 37, 41, 44),
                  withdrawal = c(250, 240, 235, 233, 230))
tab$lx <- c(10000, 10000 - cumsum(tab$death + tab$disability + tab$withdrawal)[1:4])
cat("\n[7] lx:", tab$lx, "\n")
md <- new("mdt", name = "example", table = tab)
for (cause in c("death", "disability", "withdrawal"))
  cat(" q' ", cause, ":", sapply(30:34, function(a) qxt.prime.fromMdt(md, x = a, decrement = cause)), "\n")
cat(" q_tau:", sapply(30:34, function(a) qxt(md, a, 1)), "\n")

## 8. A/E with exact Poisson (Garwood) intervals: poisson.test(x, T = expected).
for (case in list(c(37, 29.4, 0.95), c(0, 5, 0.95), c(120, 100, 0.90), c(8, 12.5, 0.95), c(60, 60, 0.95))) {
  pt <- poisson.test(case[1], T = case[2], conf.level = case[3])
  cat(sprintf("\n[8] x=%g T=%g conf=%g: ", case[1], case[2], case[3]), pt$estimate, pt$conf.int, pt$p.value, "\n")
}
