# Reference numbers for tests/test_tsmodels.py (VAR, Granger, portmanteau, ARCH LM, Ljung-Box, ARDL,
# bounds F test, Breusch-Godfrey, Johansen). Run from the repository root:
#   Rscript tests/reference/time_series.R
options(digits=10)
suppressMessages({library(urca); library(lmtest); library(dynlm)})
d <- read.csv("tests/data/macro_growth.csv"); T <- nrow(d); p <- 2
L <- function(x,k) c(rep(NA,k), head(x, -k))
X <- cbind(1, L(d[,1],1), L(d[,2],1), L(d[,3],1), L(d[,1],2), L(d[,2],2), L(d[,3],2))[-(1:2),]
Y <- as.matrix(d[-(1:2),])
B <- solve(crossprod(X), crossprod(X, Y)); cat("VARB\n"); print(B)
E <- Y - X %*% B; n <- nrow(Y); k <- ncol(X)
S <- crossprod(E)/(n-k); SE <- sqrt(outer(diag(solve(crossprod(X))), diag(S))); cat("VARSE\n"); print(SE)
# Granger realcons -> realgdp: restricted system F test (vars::causality style): Wald on coefficients, F = W/q, df2 = K*(T-K*p-1)
V <- kronecker(S, solve(crossprod(X)))  # vec(B) by columns: eq1 coefs, eq2 ...
b <- as.vector(B)
idx <- c(3, 6)  # realcons lags in eq 1 (realgdp)
W <- t(b[idx]) %*% solve(V[idx,idx]) %*% b[idx]; q <- 2
cat("GRANGER cons->gdp F", W/q, "p", pf(W/q, q, 3*(n-k), lower.tail=FALSE), "df2", 3*(n-k), "\n")
idx <- c(4,7) + 7  # realinv lags in eq2 (realcons)
W <- t(b[idx]) %*% solve(V[idx,idx]) %*% b[idx]
cat("GRANGER inv->cons F", W/q, "p", pf(W/q, q, 3*(n-k), lower.tail=FALSE), "\n")
# companion eigen
A1 <- t(B[2:4,]); A2 <- t(B[5:7,]); C <- rbind(cbind(A1,A2), cbind(diag(3), matrix(0,3,3))); cat("EIG", sort(Mod(eigen(C)$values), decreasing=TRUE), "\n")
# Portmanteau adjusted h=10, df = K^2 (h-p)
h <- 10; C0 <- crossprod(E)/n; Q <- 0; Qa <- 0
for (j in 1:h) { Cj <- crossprod(E[(j+1):n,], E[1:(n-j),])/n; tr <- sum(diag(t(Cj) %*% solve(C0) %*% Cj %*% solve(C0))); Q <- Q + tr; Qa <- Qa + tr/(n-j) }
cat("PORT Q", n*Q, "Qadj", n^2*Qa, "df", 9*(h-p), "p", pchisq(n^2*Qa, 9*(h-p), lower.tail=FALSE), "\n")
# ARCH LM on residual of eq 1, lags 10
e <- E[,1] - mean(E[,1]); e2 <- e^2; m <- 10
Z <- embed(e2, m+1); fit <- lm(Z[,1] ~ Z[,-1]); lm1 <- nrow(Z)*summary(fit)$r.squared
cat("ARCHLM", lm1, pchisq(lm1, m, lower.tail=FALSE), "\n")
cat("MCLEOD", Box.test(E[,1]^2, lag=10, type="Ljung")$statistic, "\n")
cat("LB fitdf", Box.test(E[,1], lag=10, type="Ljung", fitdf=2)$statistic, Box.test(E[,1], lag=10, type="Ljung", fitdf=2)$p.value, "\n")
# ARDL(2,2,2) on denmark with lm
dk <- read.csv("tests/data/denmark.csv")
y <- dk$LRM; x1 <- dk$LRY; x2 <- dk$IBO
A <- data.frame(y=y, y1=L(y,1), y2=L(y,2), x1=x1, x11=L(x1,1), x12=L(x1,2), x2=x2, x21=L(x2,1), x22=L(x2,2))[-(1:2),]
fa <- lm(y ~ ., data=A); cat("ARDL\n"); print(coef(fa)); print(sqrt(diag(vcov(fa))))
lr1 <- (coef(fa)["x1"]+coef(fa)["x11"]+coef(fa)["x12"])/(1-coef(fa)["y1"]-coef(fa)["y2"]); cat("LR1", lr1, "\n")
# UECM: dy ~ y_{t-1} + x1_{t-1} + x2_{t-1} + dy_{t-1} + dx1 + dx1_{t-1} + dx2 + dx2_{t-1}
D <- function(v) c(NA, diff(v))
U <- data.frame(dy=D(y), y1=L(y,1), x11=L(x1,1), x21=L(x2,1), dy1=L(D(y),1), dx1=D(x1), dx11=L(D(x1),1), dx2=D(x2), dx21=L(D(x2),1))[-(1:2),]
fu <- lm(dy ~ ., data=U); cat("UECM\n"); print(coef(fu))
R <- matrix(0, 3, length(coef(fu))); R[1,2] <- 1; R[2,3] <- 1; R[3,4] <- 1
bb <- coef(fu); Fb <- t(R %*% bb) %*% solve(R %*% vcov(fu) %*% t(R)) %*% (R %*% bb) / 3; cat("BOUNDSF", Fb, "\n")
# BG test on ARDL with order 4
cat("BG", bgtest(fa, order=4)$statistic, bgtest(fa, order=4)$p.value, "\n")
# Johansen
data(denmark); sj <- denmark[, c("LRM","LRY","IBO","IDE")]
j <- ca.jo(sj, ecdet="const", type="trace", K=2, spec="transitory"); print(summary(j)@teststat); print(j@cval)
cr <- cajorls(j, r=1); print(cr$beta); print(coef(cr$rlm))

# ARIMA (airline model) and GARCH(1,1) on dem2gbp
suppressMessages({library(forecast); library(fGarch)})
ap <- ts(read.csv("tests/data/airpassengers.csv")$passengers, frequency = 12)
f <- Arima(log(ap), order = c(0, 1, 1), seasonal = c(0, 1, 1)); print(coef(f)); print(f$loglik)
x <- read.csv("tests/data/dem2gbp.csv")[, 1]
g <- garchFit(~garch(1, 1), data = x, trace = FALSE); print(g@fit$matcoef); print(g@fit$llh)
z <- residuals(g, standardize = TRUE); n <- length(z)
zl <- z[-n]; z2 <- z[-1]^2; sn <- as.numeric(zl < 0); sp <- 1 - sn
fsb <- lm(z2 ~ sn + I(sn * zl) + I(sp * zl)); a <- anova(lm(z2 ~ 1), fsb)
cat("SIGNBIAS F", a$F[2], "p", a$`Pr(>F)`[2], "t", summary(fsb)$coef[2, 3], "\n")
cat("MCLEOD", Box.test(z^2, lag = 10, type = "Ljung")$statistic, "\n")
ez <- z - mean(z); Zz <- embed(ez^2, 11); cat("ARCHZ", nrow(Zz) * summary(lm(Zz[, 1] ~ Zz[, -1]))$r.squared, "\n")
# Markov switching: compared with Stata 14's mswitch manual (fedfunds), not with R.
