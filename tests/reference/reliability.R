suppressMessages({library(lavaan); library(psych); library(semTools)})
options(digits=10)
d <- HolzingerSwineford1939
for (s in list(c("x1","x2","x3"), c("x4","x5","x6"), c("x7","x8","x9"), c("x1","x2","x3","x4"))) {
  a <- psych::alpha(d[,s], warnings=FALSE)
  ci <- psych::alpha.ci(a$total$raw_alpha, n.obs=nrow(d), n.var=length(s), digits=8)
  m <- paste("f =~", paste(s, collapse=" + "))
  fit <- cfa(m, data=d, std.lv=TRUE)
  st <- standardizedSolution(fit); l <- st[st$op=="=~", "est.std"]
  cat(paste(s,collapse=","), "| lam", sprintf("%.6f", l), "| omega", sprintf("%.6f", compRelSEM(fit, obs.var=FALSE)), "| ci", sprintf("%.6f", c(ci$lower, ci$upper)), "\n")
}
m3 <- 'visual =~ x1+x2+x3
textual =~ x4+x5+x6
speed =~ x7+x8+x9'
print(htmt(m3, data=d, htmt2=FALSE))
print(htmt(m3, data=d, htmt2=TRUE))
