# Reference numbers for tests/test_insurance_pricing.py (plainmetrics 0.5.0, insurance_pricing.py).
# Run from the repository root:  Rscript tests/reference/insurance_pricing.R
# R 4.3.3, actuar 3.3.4, statmod 1.5.0, tweedie 3.3.2 (versions printed at the end).
suppressPackageStartupMessages({library(actuar); library(statmod)})
options(digits = 15)

# ---- 1. Pricing GLMs on tests/data/motor_policies.csv (generated in the tests with a fixed seed) ----
d <- read.csv("tests/data/motor_policies.csv")
d$age_group <- relevel(factor(d$age_group), ref = "25_39")
d$region <- relevel(factor(d$region), ref = "urban")
d$use <- relevel(factor(d$use), ref = "private")
ctl <- glm.control(epsilon = 1e-15, maxit = 1000)  # tight, so both programs reach the same optimum

cat("\n== Frequency: Poisson, log link, offset log(exposure) ==\n")
f <- glm(claims ~ age_group + region + use + offset(log(exposure)), family = poisson, data = d, control = ctl)
print(coef(f)); print(sqrt(diag(vcov(f))))
print(exp(confint.default(f)))
cat("deviance", deviance(f), "null", f$null.deviance, "aic", AIC(f), "df", df.residual(f), "\n")

cat("\n== Severity: Gamma, log link, weights = claim counts, rows with claims ==\n")
s <- d[d$claims > 0, ]
s$sev <- s$amount / s$claims
g <- glm(sev ~ age_group + region + use, family = Gamma(link = "log"), weights = claims, data = s, control = ctl)
print(coef(g)); print(sqrt(diag(vcov(g))))
print(exp(confint.default(g)))
cat("deviance", deviance(g), "null", g$null.deviance, "aic", AIC(g), "dispersion", summary(g)$dispersion, "\n")

cat("\n== Pure premium: Tweedie p = 1.5, log link, weights = exposure ==\n")
d$pp <- d$amount / d$exposure
tw <- glm(pp ~ age_group + region + use, family = tweedie(var.power = 1.5, link.power = 0),
          weights = exposure, data = d, control = ctl)
print(coef(tw)); print(sqrt(diag(vcov(tw))))
print(exp(confint.default(tw)))
cat("deviance", deviance(tw), "null", tw$null.deviance, "dispersion", summary(tw)$dispersion, "\n")
tw2 <- glm(pp ~ age_group + region + use, family = tweedie(var.power = 1.7, link.power = 0),
           weights = exposure, data = d, control = ctl)
cat("p = 1.7 coefficients\n"); print(coef(tw2))

# ---- 2. Buhlmann-Straub on Hachemeister's data (actuar) ----
cat("\n== Buhlmann-Straub: cm(~state, hachemeister, ratios, weights) ==\n")
bs <- cm(~state, hachemeister, ratios = ratio.1:ratio.12, weights = weight.1:weight.12)
print(summary(bs))
cat("collective", bs$means$portfolio, "\n"); print(bs$means$state)
cat("a, s2", bs$unbiased, "\n"); print(bs$cred); print(predict(bs))
bsi <- cm(~state, hachemeister, ratios = ratio.1:ratio.12, weights = weight.1:weight.12, method = "iterative")
cat("iterative a, s2", bsi$iterative, "\n"); print(bsi$cred); print(predict(bsi))

cat("\n== Buhlmann (equal weights): cm(~state, hachemeister, ratios) ==\n")
bu <- cm(~state, hachemeister, ratios = ratio.1:ratio.12)
cat("collective", bu$means$portfolio, " a, s2", bu$unbiased, "\n"); print(bu$cred); print(predict(bu))

cat("\n== Small Buhlmann example (3 groups x 4 years), checked by hand in the tests ==\n")
small <- data.frame(group = 1:3, y1 = c(3, 5, 8), y2 = c(5, 4, 9), y3 = c(4, 6, 7), y4 = c(4, 5, 8))
sm <- cm(~group, small, ratios = y1:y4)
cat("collective", sm$means$portfolio, " a, s2", sm$unbiased, "\n"); print(sm$cred); print(predict(sm))

cat("\n== Negative between variance: a <= 0 gives Z = 0 ==\n")
flat <- data.frame(group = 1:3, y1 = c(5, 6, 4), y2 = c(6, 4, 5), y3 = c(4, 5, 6))
fl <- cm(~group, flat, ratios = y1:y3)
cat("collective", fl$means$portfolio, " a, s2", fl$unbiased, "\n"); print(fl$cred); print(predict(fl))
flw <- cbind(flat, w1 = c(1, 2, 3), w2 = c(2, 2, 1), w3 = c(3, 2, 1))
fli <- cm(~group, flw, ratios = y1:y3, weights = w1:w3, method = "iterative")
cat("iterative, unequal weights: collective", fli$means$portfolio, " a, s2", fli$iterative, "\n"); print(fli$cred)

cat("\n== Docs example (docs/how-to/insurance-pricing.md), 3 groups x 4 years ==\n")
dx <- data.frame(group = c("A", "B", "C"),
                 v1 = c(0.62, 0.55, 0.81), v2 = c(0.70, 0.52, 0.95), v3 = c(0.66, 0.60, 0.70), v4 = c(0.74, 0.57, 0.88),
                 w1 = c(120, 900, 40), w2 = c(130, 950, 35), w3 = c(125, 980, 45), w4 = c(140, 1000, 50))
dbs <- cm(~group, dx, ratios = v1:v4, weights = w1:w4)
cat("B-S collective", dbs$means$portfolio, "\n"); print(dbs$cred); print(predict(dbs))
dbu <- cm(~group, dx, ratios = v1:v4)
cat("Buhlmann collective", dbu$means$portfolio, "\n"); print(dbu$cred); print(predict(dbu))

# ---- 3. Limited fluctuation standard ----
cat("\n== Limited fluctuation: n = (z/k)^2, p = 0.90, k = 0.05 ==\n")
z <- qnorm(0.95); cat("z", z, " n_full", (z / 0.05)^2, "\n")
cat("p = 0.95 k = 0.05:", (qnorm(0.975) / 0.05)^2, "\n")
cat("with CV = 2 (pure premium):", (z / 0.05)^2 * (1 + 4), " severity:", (z / 0.05)^2 * 4, "\n")

cat("\n"); print(R.version.string)
print(packageVersion("actuar")); print(packageVersion("statmod")); print(packageVersion("tweedie"))
