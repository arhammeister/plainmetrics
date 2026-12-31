# plainmetrics 0.5.0 references: PLS-SEM SRMR/d_ULS (cSEM), Q2 blindfolding (semPLS), BCa (boot).
.libPaths(c("/home/user/rlib", .libPaths()))
suppressMessages({library(cSEM); library(semPLS); library(boot); library(jsonlite)})
out <- list(R = R.version.string, cSEM = as.character(packageVersion("cSEM")),
            semPLS = as.character(packageVersion("semPLS")), boot = as.character(packageVersion("boot")))
meanrep_df <- function(x) { for (j in names(x)) x[is.na(x[, j]), j] <- mean(x[, j], na.rm = TRUE); x }
corp <- read.csv("/home/user/work/pm/src/plainmetrics/data/corp_rep.csv")
mobi <- read.csv("/home/user/work/pm/src/plainmetrics/data/mobi.csv")
CORP_SIMPLE <- "
COMP =~ comp_1 + comp_2 + comp_3
LIKE =~ like_1 + like_2 + like_3
CUSA =~ cusa
CUSL =~ cusl_1 + cusl_2 + cusl_3
CUSA ~ COMP + LIKE
CUSL ~ COMP + LIKE + CUSA
"
CORP_EXT <- paste0("
QUAL <~ qual_1 + qual_2 + qual_3 + qual_4 + qual_5 + qual_6 + qual_7 + qual_8
PERF <~ perf_1 + perf_2 + perf_3 + perf_4 + perf_5
CSOR <~ csor_1 + csor_2 + csor_3 + csor_4 + csor_5
ATTR <~ attr_1 + attr_2 + attr_3
", CORP_SIMPLE, "
COMP ~ QUAL + PERF + CSOR + ATTR
LIKE ~ QUAL + PERF + CSOR + ATTR
")
MOBI <- "
Image =~ IMAG1 + IMAG2 + IMAG3 + IMAG4 + IMAG5
Expectation =~ CUEX1 + CUEX2 + CUEX3
Quality =~ PERQ1 + PERQ2 + PERQ3 + PERQ4 + PERQ5 + PERQ6 + PERQ7
Value =~ PERV1 + PERV2
Satisfaction =~ CUSA1 + CUSA2 + CUSA3
Complaints =~ CUSCO
Loyalty =~ CUSL1 + CUSL2 + CUSL3
Expectation ~ Image
Quality ~ Expectation
Value ~ Expectation + Quality
Satisfaction ~ Image + Expectation + Quality + Value
Complaints ~ Satisfaction
Loyalty ~ Image + Satisfaction + Complaints
"
fitref <- function(x, model) {
  f <- csem(x, model, .disattenuate = FALSE, .PLS_weight_scheme_inner = "path", .tolerance = 1e-12,
            .iter_max = 1000)
  list(srmr_estimated = calculateSRMR(f), srmr_saturated = calculateSRMR(f, .saturated = TRUE),
       duls_estimated = calculateDL(f), duls_saturated = calculateDL(f, .saturated = TRUE),
       paths = f$Estimates$Path_estimates)
}
cs <- fitref(meanrep_df(corp[, c("comp_1","comp_2","comp_3","like_1","like_2","like_3","cusa","cusl_1","cusl_2","cusl_3")]), CORP_SIMPLE)
extitems <- c(paste0("qual_",1:8), paste0("perf_",1:5), paste0("csor_",1:5), paste0("attr_",1:3),
              "comp_1","comp_2","comp_3","like_1","like_2","like_3","cusa","cusl_1","cusl_2","cusl_3")
ce <- fitref(meanrep_df(corp[, extitems]), CORP_EXT)
mo <- fitref(mobi, MOBI)
out$fit <- list(corp_simple = cs[1:4], corp_ext = ce[1:4], mobi = mo[1:4])
out$fit_check_paths <- list(corp_ext_CUSA_CUSL = ce$paths["CUSL","CUSA"], mobi_Image_Expectation = mo$paths["Expectation","Image"])

# --- semPLS blindfolding --------------------------------------------------------------------
q2 <- function(x, struc, meas, d, dlines) {
  m <- plsm(x, strucmod = struc, measuremod = meas)
  s <- sempls(m, x, wscheme = "pathWeighting", maxit = 1000, tol = 1e-12, verbose = FALSE)
  q <- qSquared(s, d = d, impfun = semPLS:::meanrep, dlines = dlines, wscheme = "pathWeighting", maxit = 1000, tol = 1e-12)
  r <- as.numeric(q); names(r) <- rownames(q); r[!is.na(r)]
}
meas_of <- function(lst) do.call(rbind, lapply(names(lst), function(k) cbind(k, lst[[k]])))
cmeas <- meas_of(list(COMP = c("comp_1","comp_2","comp_3"), LIKE = c("like_1","like_2","like_3"), CUSA = "cusa",
                      CUSL = c("cusl_1","cusl_2","cusl_3")))
cstruc <- rbind(c("COMP","CUSA"), c("LIKE","CUSA"), c("COMP","CUSL"), c("LIKE","CUSL"), c("CUSA","CUSL"))
cx <- meanrep_df(corp[, c("comp_1","comp_2","comp_3","like_1","like_2","like_3","cusa","cusl_1","cusl_2","cusl_3")])
mmeas <- meas_of(list(Image = paste0("IMAG",1:5), Expectation = paste0("CUEX",1:3), Quality = paste0("PERQ",1:7),
                      Value = paste0("PERV",1:2), Satisfaction = paste0("CUSA",1:3), Complaints = "CUSCO",
                      Loyalty = paste0("CUSL",1:3)))
mstruc <- rbind(c("Image","Expectation"), c("Expectation","Quality"), c("Expectation","Value"), c("Quality","Value"),
                c("Image","Satisfaction"), c("Expectation","Satisfaction"), c("Quality","Satisfaction"),
                c("Value","Satisfaction"), c("Satisfaction","Complaints"), c("Image","Loyalty"),
                c("Satisfaction","Loyalty"), c("Complaints","Loyalty"))
mx <- mobi[, unique(mmeas[,2])]
out$q2 <- list(
  corp_simple_d7_points = as.list(q2(cx, cstruc, cmeas, 7, FALSE)),
  corp_simple_d7_cases = as.list(q2(cx, cstruc, cmeas, 7, TRUE)),
  mobi_d7_points = as.list(q2(mx, mstruc, mmeas, 7, FALSE)),
  mobi_d9_points = as.list(q2(mx, mstruc, mmeas, 9, FALSE))
)

# --- BCa interval from boot::boot.ci with jackknife influence values -----------------------------
set.seed(20270101)
y <- round(rexp(40, 1/3), 3)
b <- boot(y, function(d, i) mean(d[i]) / sd(d[i]), R = 1999)
L <- empinf(b, type = "jack")
ci <- boot.ci(b, conf = c(0.90, 0.95), type = "bca", L = L)
write.csv(data.frame(t = b$t[, 1]), "bca_t.csv", row.names = FALSE)
out$bca <- list(y = y, t0 = b$t0, L = as.numeric(L), ci90 = ci$bca[1, 4:5], ci95 = ci$bca[2, 4:5])
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), "pls_extras_reference.json")
cat("written\n")
