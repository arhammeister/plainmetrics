# Reference numbers for the 0.5.0 engineering-field, geology and geophysics tests.
# Run from the repository root:  Rscript tests/reference/fields_geo.R
# Writes tests/data/fieldgeo/r_reference.json (with the R and package versions used).
suppressMessages({
  library(evd); library(gstat); library(sp); library(circular); library(pROC)
  library(vegan); library(waveslim); library(survival); library(jsonlite)
})
D <- "tests/data/fieldgeo"
rd <- function(f) read.csv(file.path(D, f))
out <- list()
out$versions <- list(R = R.version.string, evd = as.character(packageVersion("evd")),
  gstat = as.character(packageVersion("gstat")), circular = as.character(packageVersion("circular")),
  pROC = as.character(packageVersion("pROC")), vegan = as.character(packageVersion("vegan")),
  waveslim = as.character(packageVersion("waveslim")), survival = as.character(packageVersion("survival")))

# Extremes (Coles 2001, Example 3.4.1: Port Pirie)
x <- rd("portpirie.csv")$sea_level
f <- fgev(x); out$gev <- list(est = unname(f$estimate), se = unname(f$std.err))
f10 <- fgev(x, prob = 0.1); f100 <- fgev(x, prob = 0.01)
out$gev$rl10 <- c(unname(f10$estimate[1]), unname(f10$std.err[1]))
out$gev$rl100 <- c(unname(f100$estimate[1]), unname(f100$std.err[1]))
g <- fgev(x, shape = 0); out$gumbel <- list(est = unname(g$estimate), se = unname(g$std.err))
g100 <- fgev(x, shape = 0, prob = 0.01); out$gumbel$rl100 <- c(unname(g100$estimate[1]), unname(g100$std.err[1]))
r <- rd("daily_rain.csv")$rain
p <- fpot(r, threshold = 25, npp = 365.25); out$gpd <- list(est = unname(p$estimate), se = unname(p$std.err))
p100 <- fpot(r, threshold = 25, npp = 365.25, mper = 100)
out$gpd$rl100 <- c(unname(p100$estimate[1]), unname(p100$std.err[1]))

# Geostatistics
d <- rd("ore_grades.csv")
# One third of the bounding-box diagonal, as plainmetrics (gstat's own default differs in the 6th digit).
co <- sqrt(diff(range(d$x))^2 + diff(range(d$y))^2) / 3
coordinates(d) <- ~x + y
v <- variogram(grade ~ 1, d, cutoff = co)
out$variogram <- list(np = v$np, dist = v$dist, gamma = v$gamma)
fe <- fit.variogram(v, vgm(2, "Exp", 300, 0.5))
out$fit_exp <- list(nugget = fe$psill[1], psill = fe$psill[2], range = fe$range[2], sserr = attr(fe, "SSErr"))
for (m in c("Sph", "Gau")) {
  fm <- fit.variogram(v, vgm(2, m, 300, 0.5)); out[[paste0("fit_", m)]] <- list(sserr = attr(fm, "SSErr"))
}
vm <- vgm(0.6802843, "Exp", 195.9672, 0.2314993)
new <- data.frame(x = c(100, 500, 900, 250), y = c(100, 400, 700, 650)); coordinates(new) <- ~x + y
ok <- as.data.frame(krige(grade ~ 1, d, new, model = vm, debug.level = 0))
uk <- as.data.frame(krige(grade ~ x + y, d, new, model = vm, debug.level = 0))
sk <- as.data.frame(krige(grade ~ 1, d, new, model = vm, beta = 2.5, debug.level = 0))
u <- ((0:3) + 0.5) / 4 - 0.5
bk <- as.data.frame(krige(grade ~ 1, d, new, model = vm, block = expand.grid(x = u * 50, y = u * 40), debug.level = 0))
iw <- as.data.frame(idw(grade ~ 1, d, new, idp = 2, debug.level = 0))
cv <- krige.cv(grade ~ 1, d, model = vm, verbose = FALSE)
out$krige <- list(ok_pred = ok$var1.pred, ok_var = ok$var1.var, uk_pred = uk$var1.pred, uk_var = uk$var1.var,
  sk_pred = sk$var1.pred, sk_var = sk$var1.var, block_pred = bk$var1.pred, block_var = bk$var1.var,
  idw = iw$var1.pred, cv_me = mean(cv$residual), cv_rmse = sqrt(mean(cv$residual^2)), cv_msz = mean(cv$zscore^2))

# Signals
s <- rd("signal.csv")$x
out$acf <- acf(s[1:200], lag.max = 5, plot = FALSE)$acf[, 1, 1]
pg <- spec.pgram(s, taper = 0, detrend = FALSE, demean = TRUE, fast = FALSE, plot = FALSE)
i <- which.max(pg$spec); out$specpgram <- list(freq = pg$freq[i], spec = pg$spec[i])
s2 <- rd("signal256.csv")$x; w <- dwt(s2 - mean(s2), "haar", n.levels = 3)
out$haar <- list(d1 = head(w$d1, 4), energy = unname(sapply(w, function(v) sum(v^2))))

# Diagnostics
ro <- rd("roc.csv"); r1 <- roc(ro$y, ro$s1, quiet = TRUE); r2 <- roc(ro$y, ro$s2, quiet = TRUE)
cb <- coords(r1, "best", best.method = "youden")
rt <- roc.test(r1, r2)
out$roc <- list(auc = as.numeric(auc(r1)), ci = as.numeric(ci.auc(r1))[c(1, 3)], se = sqrt(var(r1)),
  best = c(cb$threshold, cb$sensitivity, cb$specificity), z = unname(rt$statistic), p = rt$p.value)
out$binom <- as.numeric(binom.test(45, 50)$conf.int)
a <- rd("bench_a.csv")$x; b <- rd("bench_b.csv")$z
tt <- t.test(log(b), log(a)); out$bench <- c(exp(tt$estimate[1] - tt$estimate[2]), exp(tt$conf.int), tt$p.value)

# Censored (Kaplan-Meier on flipped data, as NADA::cenfit)
for (nm in c("censored", "censored2")) {
  cd <- rd(paste0(nm, ".csv")); fl <- max(cd$v) + 1
  sf <- survfit(Surv(fl - cd$v, cd$d) ~ 1)
  out[[nm]] <- unname(fl - summary(sf)$table[c("rmean", "median")])
}

# Circular
ca <- circular(rd("circ_a.csv")$a, units = "degrees", template = "geographics")
cbb <- circular(rd("circ_b.csv")$b, units = "degrees", template = "geographics")
cu <- circular(rd("circ_u.csv")$u, units = "degrees", template = "geographics")
ww <- suppressWarnings(watson.williams.test(list(ca, cbb)))
out$circular <- list(mean = as.numeric(mean(ca)) %% 360, rho = rho.circular(ca), sd = sd.circular(ca) * 180 / pi,
  rayleigh_u = rayleigh.test(cu)$p.value, kappa = mle.vonmises(ca)$kappa,
  kuiper_a = kuiper.test(ca)$statistic, kuiper_u = kuiper.test(cu)$statistic,
  ww_f = unname(ww$statistic), ww_p = ww$p.value)

# Diversity
sp <- c(25, 10, 8, 5, 3, 2, 1, 1); rr <- rarefy(sp, 50, se = TRUE)
out$diversity <- list(shannon = diversity(sp), simpson = diversity(sp, "simpson"), inv = diversity(sp, "invsimpson"),
  fisher = fisher.alpha(sp), rare = rr[1, 1], rare_se = rr[2, 1])

# Markov chains (loglin; quasi-independence via structural zeros)
me <- as.matrix(rd("markov_embedded.csv")[, -1]); fq <- loglin(me, list(1, 2), start = 1 - diag(3), fit = TRUE, print = FALSE, eps = 1e-10, iter = 1000)
mo <- as.matrix(rd("markov_ordinary.csv")[, -1]); fo <- loglin(mo, list(1, 2), fit = TRUE, print = FALSE)
out$markov <- list(emb = c(fq$pearson, fq$lrt), ord = c(fo$pearson, fo$lrt))

# Geochemistry thresholds (R's default quantile type 7 and mad)
gv <- rd("geochem.csv")$v; ly <- log10(gv)
out$thresholds <- unname(c(10^(mean(ly) + 2 * sd(ly)), 10^(median(ly) + 2 * mad(ly)), 10^(quantile(ly, .75) + 1.5 * IQR(ly)), quantile(gv, c(.95, .975))))

# S-N regression and prediction interval
S <- c(400, 400, 350, 350, 300, 300, 250, 250); N <- c(1.2e4, 1.8e4, 4e4, 5.5e4, 1.3e5, 1.6e5, 6e5, 9e5)
fm <- lm(log10(N) ~ log10(S)); pi <- predict(fm, data.frame(S = 275), interval = "prediction")
out$sn <- list(coef = unname(coef(fm)), sigma = summary(fm)$sigma, band = 10^unname(pi[1, 2:3]))

write(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), file.path(D, "r_reference.json"))
