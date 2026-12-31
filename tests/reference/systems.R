# Reference numbers for tests/test_systems.py. Run from the repository root:
#   Rscript tests/reference/systems.R
options(digits = 10)
suppressMessages({library(systemfit); library(plm); library(AER)})
k <- read.csv("tests/data/kmenta.csv")
eqD <- consump ~ price + income; eqS <- consump ~ price + farmPrice + trend
sur <- systemfit(list(demand = eqD, supply = eqS), "SUR", data = k, methodResidCov = "noDfCor")
cat("SUR coef\n"); print(coef(sur)); cat("SUR se\n"); print(sqrt(diag(vcov(sur))))
t3 <- systemfit(list(demand = eqD, supply = eqS), "3SLS", inst = ~ income + farmPrice + trend, data = k,
                methodResidCov = "noDfCor")
cat("3SLS coef\n"); print(coef(t3)); cat("3SLS se\n"); print(sqrt(diag(vcov(t3))))
ols <- systemfit(list(demand = eqD, supply = eqS), "OLS", data = k)
r <- residuals(ols); cat("BP LM (Breusch-Pagan 1980)", nrow(r) * cor(r)[1, 2]^2, "\n")
# LIML by hand (k-class): demand equation, price endogenous, instruments farmPrice + trend
y <- k$consump; X <- cbind(1, k$price, k$income); Z <- cbind(1, k$income, k$farmPrice, k$trend)
W1 <- cbind(y, k$price); Xex <- cbind(1, k$income)
M <- function(A) diag(nrow(A)) - A %*% solve(crossprod(A)) %*% t(A)
kap <- min(Re(eigen(solve(t(W1) %*% M(Z) %*% W1) %*% (t(W1) %*% M(Xex) %*% W1))$values))
P <- diag(length(y)) - kap * M(Z)
b <- solve(t(X) %*% P %*% X, t(X) %*% P %*% y); cat("LIML kappa", kap, "\n"); print(b)
e <- y - X %*% b; s2 <- sum(e^2) / length(y); cat("LIML se", sqrt(diag(s2 * solve(t(X) %*% P %*% X))), "\n")
g <- read.csv("tests/data/grunfeld.csv")
pg <- pdata.frame(g, index = c("firm", "year"))
fd <- plm(inv ~ value + capital - 1, data = pg, model = "fd")
cat("FD coef\n"); print(coef(fd)); print(sqrt(diag(vcov(fd))))
fd1 <- plm(inv ~ value + capital, data = pg, model = "fd")
print(pwfdtest(fd1))
cat("PWFD no intercept\n"); print(pwfdtest(fd)); print(pwfdtest(fd, h0 = "fe"))
