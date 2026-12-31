# Reference numbers for tests/test_filters.py. Run from the repository root:
#   Rscript tests/reference/filters.R
options(digits = 10)
y <- read.csv("tests/data/macro_lgdp.csv")$lgdp; n <- length(y)
# Hodrick-Prescott, two-sided, lambda 1600: trend = (I + lambda D'D)^-1 y
D <- diff(diag(n), differences = 2); tr <- solve(diag(n) + 1600 * crossprod(D), y)
cat("HP trend[1,100,203]", tr[c(1, 100, 203)], "\n")
# one-sided HP: the last point of the two-sided filter on y[1:t]
one <- sapply(3:n, function(t) { Dt <- diff(diag(t), differences = 2); solve(diag(t) + 1600 * crossprod(Dt), y[1:t])[t] })
cat("HP1 trend[10,100,203]", one[c(10, 100, 203) - 2], "\n")
# Hamilton (2018): y[t+8] on 1, y[t], y[t-1], y[t-2], y[t-3]
h <- 8; p <- 4; tt <- p:(n - h)
X <- cbind(1, sapply(0:(p - 1), function(j) y[tt - j])); Y <- y[tt + h]
b <- solve(crossprod(X), crossprod(X, Y)); cyc <- Y - X %*% b
cat("HAM coef", b, "\n"); cat("HAM cycle[1,50,last]", cyc[c(1, 50, length(cyc))], "\n")
# Beveridge-Nelson with AR(2) on growth (OLS, demeaned), Morley (2002) formula
dy <- diff(y); mu <- mean(dy); x <- dy - mu; m <- length(x)
Z <- cbind(x[2:(m - 1)], x[1:(m - 2)]); phi <- solve(crossprod(Z), crossprod(Z, x[3:m]))
Fm <- rbind(t(phi), c(1, 0)); K <- Fm %*% solve(diag(2) - Fm)
bn <- sapply(2:m, function(t) -(K %*% c(x[t], x[t - 1]))[1])
cat("BN phi", phi, "cycle[1,100,last]", bn[c(1, 100, length(bn))], "\n")
# Baxter-King, 6 to 32 periods, K = 12
K12 <- 12; w1 <- 2 * pi / 32; w2 <- 2 * pi / 6
B <- c((w2 - w1) / pi, (sin(w2 * (1:K12)) - sin(w1 * (1:K12))) / (pi * (1:K12)))
wts <- c(rev(B[-1]), B); wts <- wts - mean(wts)
bk <- sapply((K12 + 1):(n - K12), function(t) sum(wts * y[(t - K12):(t + K12)]))
cat("BK cycle[1,100,last]", bk[c(1, 100, length(bk))], "\n")
ap <- ts(read.csv("tests/data/airpassengers.csv")$passengers, frequency = 12)
s <- stl(log(ap), s.window = 7, s.degree = 1)
cat("STL seasonal[1:3]", s$time.series[1:3, "seasonal"], "trend[100]", s$time.series[100, "trend"], "\n")
dcp <- decompose(ap, type = "multiplicative"); cat("DECOMP figure", dcp$figure[1:3], "trend[7]", dcp$trend[7], "\n")
dca <- decompose(ap); cat("DECOMPA figure", dca$figure[1:3], "\n")
nile <- ts(read.csv("tests/data/nile.csv")$flow)
st <- StructTS(nile, "level"); cat("NILE coef", st$coef, "loglik", st$loglik, "\n")
hw <- HoltWinters(ap, alpha = 0.3, beta = 0.1, gamma = 0.2, seasonal = "multiplicative",
                  l.start = 120, b.start = 1, s.start = rep(1, 12))
cat("HW fitted level[1,50]", hw$fitted[c(1, 50), "level"], "SSE", hw$SSE, "\n")
ses <- HoltWinters(nile, alpha = 0.25, beta = FALSE, gamma = FALSE, l.start = 1120)
cat("SES fitted[1,10]", ses$fitted[c(1, 10), "xhat"], "SSE", ses$SSE, "\n")
ma <- stats::filter(nile, rep(1 / 5, 5), sides = 2); cat("MA5[3,50]", ma[c(3, 50)], "\n")
