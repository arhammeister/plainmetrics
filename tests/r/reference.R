# Reference numbers for the plainmetrics 0.4.0 model tests.
#
# Fits every data set in tests/data with the R package that is the usual
# reference for that model, and writes tests/data/r_reference.json. The
# Python tests compare plainmetrics with these numbers, so CI does not need R.
#
# Run from the repository root:  Rscript tests/r/reference.R
# Packages: MASS, nnet, survival, AER, truncreg, sampleSelection, betareg,
# sandwich, lmtest, pscl, geepack, lme4, brant, mlogit, micsr, jsonlite.

suppressPackageStartupMessages({
  library(MASS); library(nnet); library(survival); library(AER); library(truncreg)
  library(sampleSelection); library(betareg); library(sandwich); library(lmtest)
  library(pscl); library(geepack); library(lme4); library(brant); library(mlogit)
  library(micsr); library(jsonlite)
})

d <- function(name) read.csv(file.path("tests", "data", name))
out <- list()
tab <- function(m, se = sqrt(diag(vcov(m)))) list(coef = as.list(coef(m)), se = as.list(se))
versions <- sapply(c("MASS", "nnet", "survival", "AER", "truncreg", "sampleSelection", "betareg",
                     "sandwich", "pscl", "geepack", "lme4", "brant", "mlogit", "micsr"),
                   function(p) as.character(packageVersion(p)))
out$versions <- c(R = paste(R.version$major, R.version$minor, sep = "."), as.list(versions))

# ---- Ordered logit and probit (MASS::polr), Brant test (brant) --------------------------
ord <- d("ordinal.csv"); ord$y <- factor(ord$y, ordered = TRUE)
for (link in c("logistic", "probit")) {
  m <- polr(y ~ x1 + x2 + d, data = ord, method = link, Hess = TRUE)
  v <- vcov(m)
  out[[paste0("polr_", link)]] <- list(
    coef = as.list(coef(m)), zeta = as.list(m$zeta), se = as.list(sqrt(diag(v))),
    loglik = as.numeric(logLik(m)))
}
m <- polr(y ~ x1 + x2 + d, data = ord, method = "logistic", Hess = TRUE)
b <- suppressWarnings(brant(m)); out$brant <- list(X2 = as.numeric(b[, 1]), df = as.numeric(b[, 2]), p = as.numeric(b[, 3]))
np <- d("ordinal_nonparallel.csv"); np$y <- factor(np$y, ordered = TRUE)
m2 <- polr(y ~ x1 + x2, data = np, method = "logistic", Hess = TRUE)
b2 <- suppressWarnings(brant(m2)); out$brant_nonparallel <- list(X2 = as.numeric(b2[, 1]), df = as.numeric(b2[, 2]), p = as.numeric(b2[, 3]))
# brant() fills the lower off-diagonal blocks of the covariance with the upper blocks
# without transposing them. Brant (1990) needs Cov(b_l, b_m) = t(Cov(b_m, b_l)). This is the
# omnibus statistic with that one change; the per-variable statistics are unaffected.
brant_omnibus_symmetric <- function(data, formula, J) {
  X <- model.matrix(formula, data); y <- as.numeric(data$y); K <- ncol(X) - 1
  fits <- lapply(1:(J - 1), function(m) glm(I(y > m) ~ X[, -1], family = binomial, control = glm.control(epsilon = 1e-12, maxit = 100)))
  b <- unlist(lapply(fits, function(f) coef(f)[-1])); pis <- sapply(fits, fitted)
  V <- matrix(0, (J - 1) * K, (J - 1) * K)
  for (m in 1:(J - 1)) V[((m - 1) * K + 1):(m * K), ((m - 1) * K + 1):(m * K)] <- vcov(fits[[m]])[-1, -1]
  for (m in 1:(J - 2)) for (l in (m + 1):(J - 1)) {
    Wm <- pis[, m] * (1 - pis[, m]); Wl <- pis[, l] * (1 - pis[, l]); Wml <- pis[, l] - pis[, m] * pis[, l]
    B <- (solve(t(X) %*% (X * Wm)) %*% (t(X) %*% (X * Wml)) %*% solve(t(X) %*% (X * Wl)))[-1, -1]
    V[((m - 1) * K + 1):(m * K), ((l - 1) * K + 1):(l * K)] <- B
    V[((l - 1) * K + 1):(l * K), ((m - 1) * K + 1):(m * K)] <- t(B)
  }
  D <- do.call(rbind, lapply(1:(J - 2), function(i) { r <- matrix(0, K, (J - 1) * K); r[, 1:K] <- diag(K); r[, (i * K + 1):((i + 1) * K)] <- -diag(K); r }))
  as.numeric(t(D %*% b) %*% solve(D %*% V %*% t(D)) %*% (D %*% b))
}
out$brant_omnibus_symmetric <- list(ordinal = brant_omnibus_symmetric(ord, ~ x1 + x2 + d, 4),
                                    nonparallel = brant_omnibus_symmetric(np, ~ x1 + x2, 4))

# ---- Multinomial logit (nnet::multinom), Hausman-McFadden IIA test (mlogit::hmftest) -----
mn <- d("multinom.csv"); mn$choice <- factor(mn$choice)
m <- multinom(choice ~ x1 + x2, data = mn, trace = FALSE, reltol = 1e-12, maxit = 1000)
cf <- coef(m); se <- summary(m)$standard.errors
out$multinom <- list(coef = lapply(split(cf, rownames(cf)), function(r) setNames(as.list(r), colnames(cf))),
                     se = lapply(split(se, rownames(se)), function(r) setNames(as.list(r), colnames(se))),
                     rows = rownames(cf), cols = colnames(cf), loglik = as.numeric(logLik(m)))
mn$id <- seq_len(nrow(mn))
long <- dfidx(mn, choice = "choice", shape = "wide", idx = "id")
full <- mlogit(choice ~ 0 | x1 + x2, data = long)
hm <- list()
for (drop in levels(mn$choice)) {
  keep <- setdiff(levels(mn$choice), drop)
  sub <- update(full, alt.subset = keep)
  h <- hmftest(full, sub)
  hm[[drop]] <- list(stat = as.numeric(h$statistic), df = as.numeric(h$parameter), p = as.numeric(h$p.value))
}
out$hmftest <- hm
# Dropping the base option: re-express the full model against "car" first, so both models
# compare the same coefficients (hmftest compares mismatched ones if the base is dropped).
long2 <- dfidx(mn, choice = "choice", shape = "wide", idx = "id")
full2 <- mlogit(choice ~ 0 | x1 + x2, data = long2, reflevel = "car")
h <- hmftest(full2, update(full2, alt.subset = c("car", "train")))
out$hmftest_base <- list(stat = as.numeric(h$statistic), df = as.numeric(h$parameter), p = as.numeric(h$p.value))

# ---- Conditional logit (survival::clogit) ------------------------------------------------
cl <- d("clogit.csv")
m <- clogit(case ~ x1 + x2 + strata(set), data = cl)
out$clogit <- c(tab(m), loglik = as.numeric(m$loglik[2]), loglik0 = as.numeric(m$loglik[1]))

# ---- Tobit (AER::tobit), conditional moment tests (micsr::cmtest) -----------------------
tb <- d("tobit.csv")
m <- tobit(y ~ x1 + x2, left = 0, data = tb)
out$tobit <- c(tab(m, sqrt(diag(vcov(m)))[1:3]), scale = m$scale, logLik = as.numeric(logLik(m)),
               se_logscale = sqrt(vcov(m)[4, 4]))
out$cmtest <- list(
  normality = list(stat = as.numeric(cmtest(m, "normality")$statistic), p = cmtest(m, "normality")$p.value),
  heterosc = list(stat = as.numeric(cmtest(m, "heterosc")$statistic), p = cmtest(m, "heterosc")$p.value),
  reset = list(stat = as.numeric(cmtest(m, "reset")$statistic), p = cmtest(m, "reset")$p.value))
m2 <- tobit(y ~ x1 + x2, left = 0, right = 3, data = tb)
out$tobit_two_limit <- c(tab(m2, sqrt(diag(vcov(m2)))[1:3]), scale = m2$scale, logLik = as.numeric(logLik(m2)))

# ---- Truncated regression (truncreg) -----------------------------------------------------
tr <- d("truncreg.csv")
m <- truncreg(y ~ x1 + x2, data = tr, point = 0, direction = "left", iterlim = 500, tol = 1e-12, gradtol = 1e-12, reltol = 1e-14)
out$truncreg <- c(tab(m), logLik = as.numeric(logLik(m)))

# ---- Heckman selection (sampleSelection::heckit and selection) --------------------------
hk <- d("heckman.csv")
m <- heckit(s ~ z + x1 + x2, wage ~ x1 + x2, data = hk)
cf <- coef(summary(m))
out$heckit <- list(coef = as.list(cf[, 1]), se = as.list(cf[, 2]), names = rownames(cf))
m <- selection(s ~ z + x1 + x2, wage ~ x1 + x2, data = hk, method = "ml")
cf <- coef(summary(m))
out$heckman_ml <- list(coef = as.list(cf[, 1]), se = as.list(cf[, 2]), names = rownames(cf),
                       loglik = as.numeric(logLik(m)))

# ---- Beta regression (betareg) and fractional logit (glm + sandwich) -------------------
bt <- d("beta.csv")
m <- betareg(y ~ x1 + x2, data = bt)
out$betareg <- c(tab(m), loglik = as.numeric(logLik(m)), pseudo_r2 = m$pseudo.r.squared)
m2 <- betareg(y ~ x1 + x2 | x2, data = bt)
out$betareg_var <- c(tab(m2), loglik = as.numeric(logLik(m2)))
lr <- lrtest(m, m2); out$betareg_lr <- list(stat = lr$Chisq[2], p = lr$`Pr(>Chisq)`[2])
fr <- d("fractional.csv")
m <- glm(y ~ x1 + x2, family = quasibinomial, data = fr)
out$fractional <- tab(m, sqrt(diag(vcovHC(m, type = "HC0"))))
mp <- glm(y ~ x1 + x2, family = quasibinomial(link = "probit"), data = fr)
out$fractional_probit <- tab(mp, sqrt(diag(vcovHC(mp, type = "HC0"))))
fr$xb <- predict(m, type = "link")
ma <- glm(y ~ x1 + x2 + I(xb^2) + I(xb^3), family = quasibinomial, data = fr)
w <- waldtest(ma, m, vcov = vcovHC(ma, type = "HC0"), test = "Chisq")
out$fractional_reset <- list(stat = w$Chisq[2], df = abs(w$Df[2]), p = w$`Pr(>Chisq)`[2])
# AME of x1 in the fractional logit: mean of dmu/dx1
b <- coef(m); mu <- fitted(m)
out$fractional_ame <- list(x1 = mean(mu * (1 - mu)) * b[["x1"]], x2 = mean(mu * (1 - mu)) * b[["x2"]])

# ---- Zero-inflated and hurdle counts (pscl) ----------------------------------------------
zi <- d("zeroinfl.csv")
get_zi <- function(m) {
  s <- summary(m)$coefficients
  list(count = as.list(s$count[, 1]), count_se = as.list(s$count[, 2]),
       zero = as.list(s$zero[, 1]), zero_se = as.list(s$zero[, 2]), loglik = as.numeric(logLik(m)),
       theta = if (is.null(m$theta)) NULL else m$theta)
}
zip <- zeroinfl(y ~ x1 + x2 | z, data = zi, dist = "poisson")
zinb <- zeroinfl(y ~ x1 + x2 | z, data = zi, dist = "negbin")
hp <- hurdle(y ~ x1 + x2 | z, data = zi, dist = "poisson")
hnb <- hurdle(y ~ x1 + x2 | z, data = zi, dist = "negbin")
out$zip <- get_zi(zip); out$zinb <- get_zi(zinb); out$hurdle_pois <- get_zi(hp); out$hurdle_nb <- get_zi(hnb)
pois <- glm(y ~ x1 + x2, family = poisson, data = zi)
nb <- glm.nb(y ~ x1 + x2, data = zi)
vu <- function(a, b) {
  # The statistic that pscl::vuong prints (raw, AIC- and BIC-corrected).
  p1 <- predprob(a); p2 <- predprob(b); y <- zi$y
  m <- log(p1[cbind(seq_along(y), y + 1)]) - log(p2[cbind(seq_along(y), y + 1)])
  k1 <- length(coef(a)); k2 <- length(coef(b)); n <- length(y)
  if (!is.null(a$theta)) k1 <- k1 + 1
  if (!is.null(b$theta)) k2 <- k2 + 1
  raw <- sqrt(n) * mean(m) / sd(m)
  aic <- (sum(m) - (k1 - k2)) / (sqrt(n) * sd(m))
  bic <- (sum(m) - (k1 - k2) * log(n) / 2) / (sqrt(n) * sd(m))
  list(raw = raw, aic = aic, bic = bic)
}
invisible(capture.output(v1 <- vuong(zip, pois)))
out$vuong_zip_pois <- vu(zip, pois)
out$vuong_zinb_nb <- vu(zinb, nb)

# ---- GEE (geepack) -----------------------------------------------------------------------
pb <- d("panel_binary.csv")
gee <- list()
for (cs in c("independence", "exchangeable", "ar1")) {
  g <- geeglm(y ~ x + female + time, id = id, waves = time, family = binomial, corstr = cs, data = pb)
  s <- summary(g)
  gee[[cs]] <- list(coef = as.list(coef(g)), se = as.list(s$coefficients[, 2]),
                    alpha = if (cs == "independence") NULL else as.numeric(s$corr[1, 1]),
                    qic = as.list(QIC(g)))
}
out$gee_logit <- gee
g <- geeglm(count ~ x + female, id = id, waves = time, family = poisson, corstr = "exchangeable", data = pb)
out$gee_poisson <- list(coef = as.list(coef(g)), se = as.list(summary(g)$coefficients[, 2]),
                        alpha = as.numeric(summary(g)$corr[1, 1]))

# ---- Random effects logit and probit (lme4::glmer), fixed effects logit (clogit) --------
for (lk in c("logit", "probit")) {
  m <- glmer(y ~ x + female + time + (1 | id), data = pb, family = binomial(link = lk), nAGQ = 25,
             control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
  out[[paste0("re_", lk)]] <- list(coef = as.list(fixef(m)), se = as.list(sqrt(diag(as.matrix(vcov(m))))),
                                    sigma_u = as.numeric(attr(VarCorr(m)$id, "stddev")),
                                    loglik = as.numeric(logLik(m)))
}
m0 <- glm(y ~ x + female + time, data = pb, family = binomial)
out$pooled_logit_loglik <- as.numeric(logLik(m0))
m <- clogit(y ~ x + time + strata(id), data = pb)
out$fe_logit <- c(tab(m), loglik = as.numeric(m$loglik[2]))

writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
           file.path("tests", "data", "r_reference.json"))
cat("wrote tests/data/r_reference.json\n")
