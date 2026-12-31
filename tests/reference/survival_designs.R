# R code that produced the reference numbers in tests/test_survival_designs.py
# R 4.3.3; survival 3.5-8, sandwich, lmtest, MatchIt, spdep, spatialreg, spData.
# Run from the repository root: Rscript tests/reference/survival_designs.R

## Survival
library(survival)
d <- read.csv("tests/data/survival_trial.csv")
f <- survfit(Surv(time,status)~arm, d)
print(summary(f)$table[,c("median","0.95LCL","0.95UCL")])
s <- summary(f, times=c(5,10))
print(cbind(s$surv, s$lower, s$upper))
f2 <- survfit(Surv(time,status)~arm, d, conf.type="log-log"); print(summary(f2)$table[,c("median","0.95LCL","0.95UCL")])
sm <- summary(survfit(Surv(time,status)~1,d)); print(head(cbind(sm$time,sm$n.risk,sm$surv,sm$std.err,sm$lower,sm$upper),4),digits=10)
print(survdiff(Surv(time,status)~arm, d)$chisq, digits=12)
print(survdiff(Surv(time,status)~arm, d, rho=1)$chisq, digits=12)
for (ties in c("efron","breslow")) {
 m <- coxph(Surv(time,status)~age+sex+arm, d, ties=ties)
 print(coef(m),digits=12); print(sqrt(diag(vcov(m))),digits=12); print(m$loglik,digits=12)
 print(cox.zph(m)$table, digits=10)
 print(cox.zph(m, transform="rank")$table, digits=10)
 print(concordance(m)$concordance, digits=10)
}
m <- coxph(Surv(time,status)~age+sex+arm+strata(site), d)
print(coef(m),digits=12); print(cox.zph(m)$table, digits=10)
for (dist in c("weibull","exponential","lognormal","loglogistic")) {
 r <- survreg(Surv(time,status)~age+sex+arm, d, dist=dist)
 cat(dist,"\n"); print(coef(r),digits=10); print(sqrt(diag(vcov(r))),digits=10); print(r$loglik,digits=12); print(r$scale,digits=10)
}

## Difference-in-differences and event study
library(sandwich); library(lmtest)
d <- read.csv("tests/data/did_panel.csv")
d$D <- d$treated*d$post
cr <- function(m, cl, nested) { G <- length(unique(cl)); n <- nobs(m); k <- length(coef(m))-nested
  vcovCL(m, cluster=cl, type="HC0", cadjust=TRUE)*(n-1)/(n-k) }
m <- lm(y ~ D + x + factor(unit) + factor(year), d)
v <- cr(m, d$unit, length(unique(d$unit))-1)
print(c(coef(m)["D"], sqrt(v["D","D"]), 2*pt(-abs(coef(m)["D"]/sqrt(v["D","D"])), 59)), digits=12)
m2 <- lm(y ~ treated*after, d); v2 <- cr(m2, d$unit, 0)
print(c(coef(m2)["treated:after"], sqrt(v2["treated:after","treated:after"])), digits=12)
# cluster on region (units not nested? units nested in region -> nested FE count = units-1? no: unit FE nested in region clusters)
v3 <- cr(m, d$region, length(unique(d$unit))-1); print(sqrt(v3["D","D"]), digits=12)
# pre-trend: pre rows only, treated*trend
p <- d[d$post==0,]; p$tc <- p$year-mean(p$year); p$tt <- p$treated*p$tc
mp <- lm(y ~ tt + factor(unit)+factor(year), p); vp <- cr(mp, p$unit, length(unique(p$unit))-1)
print(c(coef(mp)["tt"], (coef(mp)["tt"]^2/vp["tt","tt"])), digits=12)
# event study
d$rel <- d$year - d$start; d$rel <- pmin(pmax(d$rel,-4),4)
for (k in c(-4,-3,-2,0,1,2,3,4)) d[[paste0("r",k+10)]] <- as.numeric(!is.na(d$rel) & d$rel==k)
me <- lm(y ~ r6+r7+r8+r10+r11+r12+r13+r14 + factor(unit)+factor(year), d)
ve <- cr(me, d$unit, length(unique(d$unit))-1)
nm <- c("r6","r7","r8","r10","r11","r12","r13","r14")
print(rbind(coef(me)[nm], sqrt(diag(ve)[nm])), digits=10)
b <- coef(me)[c("r6","r7","r8")]; W <- t(b)%*%solve(ve[c("r6","r7","r8"),c("r6","r7","r8")])%*%b
print(c(W/3, pf(W/3,3,59,lower.tail=FALSE)), digits=10)
# TWFE with 'after' x treated (single timing subset: units u20-u29 start 2018 -> use only u00-u19 + controls)
s <- d[!(d$treated==1 & d$start==2018),]; s$D2 <- s$treated*s$after
ms <- lm(y ~ D2 + factor(unit)+factor(year), s); vs <- cr(ms, s$unit, length(unique(s$unit))-1)
print(c(coef(ms)["D2"], sqrt(vs["D2","D2"])), digits=12)

## Matching and weighting
library(MatchIt); library(sandwich); library(lmtest)
data(lalonde, package="MatchIt")
m <- matchit(treat ~ age + educ + race + married + nodegree + re74 + re75, data=lalonde, method="nearest")
s <- summary(m); print(s$sum.all[,c(1,2,3,4)], digits=10); print(s$sum.matched[,c(1,2,3,4)], digits=10)
md <- match.data(m)
f <- lm(re78 ~ treat, md, weights=weights); print(coeftest(f, vcov=vcovCL, cluster=~subclass), digits=10)
print(head(sort(m$distance),3), digits=10)
m2 <- matchit(treat ~ age + educ + race + married + nodegree + re74 + re75, data=lalonde, method="nearest", caliper=0.1)
print(summary(m2)$nn, digits=10); s2<-summary(m2); print(s2$sum.matched[,3], digits=10)
md2 <- match.data(m2); f2 <- lm(re78 ~ treat, md2, weights=weights); print(coeftest(f2, vcov=vcovCL, cluster=~subclass)[2,], digits=10)
# weighting ATT and ATE by hand
ps <- glm(treat ~ age + educ + race + married + nodegree + re74 + re75, data=lalonde, family=binomial)$fitted.values
for (est in c("ATT","ATE")) {
 w <- if (est=="ATT") ifelse(lalonde$treat==1,1,ps/(1-ps)) else ifelse(lalonde$treat==1,1/ps,1/(1-ps))
 f <- lm(re78 ~ treat, lalonde, weights=w); print(coeftest(f, vcov=vcovHC(f, type="HC1"))[2,], digits=10)
 print(sum(w[lalonde$treat==0])^2/sum(w[lalonde$treat==0]^2), digits=10)
}
mw <- matchit(treat ~ age + educ + race + married + nodegree + re74 + re75, data=lalonde, method=NULL, distance="glm")

## Spatial (columbus data from spData)
library(spdep); library(spatialreg)
data(columbus, package="spData")
W <- nb2mat(col.gal.nb, style="B")
lw <- nb2listw(col.gal.nb, style="W")
print(moran.test(columbus$CRIME, lw), digits=10)
print(moran.test(columbus$CRIME, lw, randomisation=FALSE), digits=10)
m <- lm(CRIME ~ INC + HOVAL, columbus)
print(lm.morantest(m, lw), digits=10)
print(summary(lm.LMtests(m, lw, test="all")), digits=10)
lag <- lagsarlm(CRIME ~ INC + HOVAL, columbus, lw); print(summary(lag), digits=10)
print(impacts(lag, listw=lw), digits=10)
err <- errorsarlm(CRIME ~ INC + HOVAL, columbus, lw); print(summary(err), digits=10)
lwB <- nb2listw(col.gal.nb, style="B"); print(moran.test(columbus$CRIME, lwB)$estimate, digits=10)

## PPML
suppressMessages(library(sandwich))
d <- read.csv("tests/data/gravity.csv")
d <- d[d$exp_year!="c3_2020",]
X <- model.matrix(~ log(distance) + rta + contig + factor(exp_year) + factor(imp_year), d)
q <- qr(X); X <- X[, q$pivot[1:q$rank]]
m <- glm(d$trade ~ X - 1, family=quasipoisson, control=glm.control(epsilon=1e-12, maxit=1000))
cat("conv", m$converged, "\n")
n <- nobs(m); k <- ncol(X); nested <- 0
v <- vcovCL(m, cluster=d$pair, type="HC0", cadjust=TRUE)*(n-1)/(n-k)
nm <- c("Xlog(distance)","Xrta","Xcontig"); print(rbind(coef(m)[nm], sqrt(diag(v)[nm])), digits=10)
vh <- vcovHC(m, type="HC0")*n/(n-k); print(sqrt(diag(vh)[nm]), digits=10)
eta2 <- predict(m, type="link")^2; X2 <- cbind(X, eta2)
m2 <- glm(d$trade ~ X2 - 1, family=quasipoisson, control=glm.control(epsilon=1e-12, maxit=1000))
v2 <- vcovCL(m2, cluster=d$pair, type="HC0", cadjust=TRUE)*(n-1)/(n-ncol(X2))
print(coef(m2)["X2eta2"]^2/v2["X2eta2","X2eta2"], digits=10)
