# Reference values for tests/test_normality_more.py and tests/test_mvnormality.py.
# Run with: Rscript tests/reference/normality_more.R  (R 4.3.3; nortest 1.0-4,
# fBasics 4022.94, psych 2.4.1, from Ubuntu 24.04's r-cran-* packages).
# Writes the data to normality_data.csv and iris.csv and prints the expected numbers.
# The multivariate references are MVN's published iris setosa example (see
# tests/test_mvnormality.py); MVN itself is not packaged for Ubuntu.
suppressMessages({library(nortest); library(fBasics); library(psych)})
set.seed(20261231)
vars <- list(
  norm60 = rnorm(60, 10, 2),
  exp80 = rexp(80),
  t200 = rt(200, 3),
  unif40 = runif(40),
  mpg = mtcars$mpg,
  eruptions = faithful$eruptions
)
long <- do.call(rbind, lapply(names(vars), function(v) data.frame(name = v, value = vars[[v]])))
write.csv(long, "tests/reference/normality_data.csv", row.names = FALSE)
write.csv(iris, "tests/reference/iris.csv", row.names = FALSE)

# Bonett and Seier (2002), as in moments::bonett.test (two-sided):
bonett <- function(x) {
  n <- length(x); rho <- sqrt(sum((x - mean(x))^2) / n); tau <- sum(abs(x - mean(x))) / n
  omega <- 13.29 * (log(rho) - log(tau)); z <- sqrt(n + 2) * (omega - 3) / 3.54
  c(z = z, p = 2 * pnorm(-abs(z)), omega = omega)
}
# Ryan and Joiner (1976): correlation with Blom scores.
rj <- function(x) cor(sort(x), qnorm(ppoints(length(x), a = 3/8)))

fmt <- function(v) formatC(v, digits = 15, format = "g")
for (v in names(vars)) {
  x <- vars[[v]]
  ks <- ks.test(x, "pnorm", 10, 2, exact = TRUE)
  li <- lillie.test(x)
  cv <- cvm.test(x)
  pe <- pearson.test(x)
  pe0 <- pearson.test(x, adjust = FALSE)
  dg <- dagoTest(x)@test
  b <- bonett(x)
  cat(sprintf('"%s": dict(ks_d=%s, ks_p=%s, lillie_d=%s, cvm_w=%s, cvm_p=%s, pearson=%s, pearson_p=%s, pearson_p0=%s,\n    skew_z=%s, skew_p=%s, kurt_z=%s, kurt_p=%s, bonett_z=%s, bonett_p=%s, bonett_omega=%s, rj=%s),\n',
    v, fmt(ks$statistic), fmt(ks$p.value), fmt(li$statistic), fmt(cv$statistic), fmt(cv$p.value),
    fmt(pe$statistic), fmt(pe$p.value), fmt(pe0$p.value),
    fmt(dg$statistic[[2]]), fmt(dg$p.value[[2]]),
    fmt(dg$statistic[[3]]), fmt(dg$p.value[[3]]),
    fmt(b[["z"]]), fmt(b[["p"]]), fmt(b[["omega"]]), fmt(rj(x))))
}

# Multivariate: psych::mardia on the iris setosa data (MVN's published example).
m <- mardia(iris[1:50, 1:4], plot = FALSE)
cat(sprintf("mardia setosa: b1p=%s b2p=%s skew=%s p.skew=%s small.skew=%s kurtosis=%s p.kurt=%s\n",
  fmt(m$b1p), fmt(m$b2p), fmt(m$skew), fmt(m$p.skew), fmt(m$small.skew), fmt(m$kurtosis), fmt(m$p.kurt)))
m <- mardia(iris[1:15, 1:3], plot = FALSE)
cat(sprintf("mardia setosa15: small.skew=%s p.small=%s kurtosis=%s p.kurt=%s\n",
  fmt(m$small.skew), fmt(m$p.small), fmt(m$kurtosis), fmt(m$p.kurt)))
