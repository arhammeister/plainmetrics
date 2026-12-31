# Reference values for tests/test_collinearity.py.
# Run with: Rscript tests/reference/collinearity.R  (R 4.3.3; car 3.1-2, psych 2.4.1).
# Belsley's condition indices and variance proportions follow perturb::colldiag
# (columns scaled to unit length, constant kept), written out in base R.
suppressMessages({library(car); library(psych)})
write.csv(mtcars, "tests/reference/mtcars.csv")
write.csv(longley, "tests/reference/longley.csv", row.names = FALSE)
fmt <- function(v) paste0("[", paste(formatC(v, digits = 15, format = "g"), collapse = ", "), "]")

belsley <- function(fit) {
  X <- model.matrix(fit)
  X <- scale(X, center = FALSE, scale = sqrt(colSums(X^2)))
  s <- svd(X)
  phi <- t((s$v %*% diag(1 / s$d))^2)
  list(eigen = s$d^2, ci = max(s$d) / s$d, pi = prop.table(phi, 2), kappa = kappa(X, exact = TRUE))
}
partial <- function(df) {  # partial correlations by residual regressions
  v <- names(df); out <- c()
  for (i in 1:(length(v) - 1)) for (j in (i + 1):length(v)) {
    rest <- setdiff(v, c(v[i], v[j]))
    ri <- resid(lm(reformulate(rest, v[i]), df)); rj <- resid(lm(reformulate(rest, v[j]), df))
    out <- c(out, cor(ri, rj))
  }
  out
}
theil <- function(fit, df, y, xs) {
  r2 <- summary(fit)$r.squared
  drops <- sapply(xs, function(x) r2 - summary(lm(reformulate(setdiff(xs, x), y), df))$r.squared)
  r2 - sum(drops)
}
report <- function(label, fit, df, y, xs) {
  b <- belsley(fit); P <- df[, xs]
  aux <- sapply(xs, function(x) summary(lm(reformulate(setdiff(xs, x), x), df))$r.squared)
  cat(label, "\n")
  cat("  vif =", fmt(vif(fit)), "\n")
  cat("  eigen =", fmt(b$eigen), "\n  ci =", fmt(b$ci), "\n  kappa =", fmt(b$kappa), "\n")
  cat("  pi (rows = dimensions) =", fmt(t(b$pi)), "\n")
  bt <- cortest.bartlett(cor(P), n = nrow(P))
  cat("  bartlett chisq =", fmt(bt$chisq), " p =", fmt(bt$p.value), " df =", bt$df, "\n")
  cat("  det =", fmt(det(cor(P))), "\n  partial =", fmt(partial(P)), "\n")
  cat("  aux r2 =", fmt(aux), " model r2 =", fmt(summary(fit)$r.squared), "\n")
  cat("  theil =", fmt(theil(fit, df, y, xs)), "\n")
}
xs <- c("disp", "hp", "wt", "qsec")
report("mtcars", lm(mpg ~ disp + hp + wt + qsec, mtcars), mtcars, "mpg", xs)
xs <- c("GNP.deflator", "GNP", "Unemployed", "Armed.Forces", "Population", "Year")
report("longley", lm(Employed ~ ., longley), longley, "Employed", xs)
g <- vif(lm(mpg ~ disp + hp + wt + factor(cyl) + factor(gear), mtcars))
cat("gvif\n"); print(g, digits = 15)
