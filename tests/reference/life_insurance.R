# Reference numbers for tests/test_life_insurance.py (plainmetrics 0.5.0).
# Run with: Rscript tests/reference/life_insurance.R
# R 4.3.3, lifecontingencies 1.7.0.
# Table 1: the Illustrative Life Table (Bowers et al. 1997): Makeham A = 0.0007, B = 0.00005,
# c = 10^0.04, built from age 13 to 140 (the Python tests rebuild it with the same formula).
# Table 2: lifecontingencies' soa08Act (the SOA's published Illustrative Life Table at 6%).
suppressMessages(library(lifecontingencies))
options(digits = 15)
cat("lifecontingencies", as.character(packageVersion("lifecontingencies")), "\n")
A <- 0.0007; B <- 0.00005; cc <- 10^0.04
sp <- function(x) exp(-A * x - B / log(cc) * (cc^x - 1))
x <- 13:140
ilt <- new("actuarialtable", x = x, lx = 100000 * sp(x) / sp(13), interest = 0.06, name = "ILT")
data(soa08Act)

cat("\n[annuities, ILT, 6%]\n")
cat("a-due 50:", axn(ilt, 50), " soa08Act:", axn(soa08Act, 50), "\n")
cat("a-due 50:20:", axn(ilt, 50, n = 20), "\n")
cat("a-immediate 50:", axn(ilt, 50, payment = "arrears"), "\n")
cat("a-immediate 50:20:", axn(ilt, 50, n = 20, payment = "arrears"), "\n")
cat("15| a-due 50:", axn(ilt, 50, m = 15), "\n")
cat("15| a-due 50:10:", axn(ilt, 50, m = 15, n = 10), "\n")
cat("monthly a-due 50 (k=12, exact sum, linear):", axn(ilt, 50, k = 12), "\n")
cat("monthly a-due 50:20:", axn(ilt, 50, n = 20, k = 12), "\n")
cat("monthly a-immediate 50:", axn(ilt, 50, k = 12, payment = "arrears"), "\n")
cat("monthly 15| a-due 50:", axn(ilt, 50, m = 15, k = 12), "\n")
cat("quarterly a-immediate 65:10:", axn(ilt, 65, n = 10, k = 4, payment = "arrears"), "\n")
cat("Woolhouse monthly a-due 50:", axn(ilt, 50, k = 12, woolhouse = TRUE), "\n")
cat("Woolhouse monthly a-due 50:20:", axn(ilt, 50, n = 20, k = 12, woolhouse = TRUE), "\n")
cat("Woolhouse monthly a-immediate 50:", axn(ilt, 50, k = 12, woolhouse = TRUE, payment = "arrears"), "\n")
cat("Woolhouse monthly 15| a-due 50:", axn(ilt, 50, m = 15, k = 12, woolhouse = TRUE), "\n")
cat("Woolhouse monthly a-due 13:", axn(ilt, 13, k = 12, woolhouse = TRUE), "\n")
cat("a-due 50 at 4%:", axn(ilt, 50, i = 0.04), "\n")

cat("\n[insurance, ILT, 6%]\n")
cat("A 50:", Axn(ilt, 50), " soa08Act:", Axn(soa08Act, 50), "\n")
cat("A1 50:20:", Axn(ilt, 50, n = 20), "\n")
cat("20E50:", Exn(ilt, 50, n = 20), "\n")
cat("A 50:20 endowment:", AExn(ilt, 50, n = 20), "\n")
cat("A-bar 50 (k = Inf, UDD):", Axn(ilt, 50, k = Inf), "\n")
cat("A-bar1 50:20:", Axn(ilt, 50, n = 20, k = Inf), "\n")
cat("A 30 at 5%:", Axn(ilt, 30, i = 0.05), "\n")

cat("\n[premiums]\n")
cat("P whole life 50:", premium(ilt, "wholeLife", x = 50), "\n")
cat("P term 50:20:", premium(ilt, "term", x = 50, n = 20), "\n")
cat("P endowment 50:20:", premium(ilt, "endowment", x = 50, n = 20), "\n")
cat("P pure endowment 50:20:", premium(ilt, "pureEndowment", x = 50, n = 20), "\n")
cat("P whole life 50, 20 premiums:", premium(ilt, "wholeLife", x = 50, premiumTerm = 20), "\n")
cat("P endowment 40:25, 10 premiums, benefit 1e5:", premium(ilt, "endowment", x = 40, n = 25, premiumTerm = 10, benefit = 1e5), "\n")

cat("\n[reserves]\n")
cat("whole life 50, t = 0,1,5,10,20,40:", reserve(ilt, "wholeLife", x = 50, t = c(0, 1, 5, 10, 20, 40)), "\n")
cat("  retrospective:", reserve(ilt, "wholeLife", x = 50, t = c(0, 1, 5, 10, 20, 40), method = "retrospective"), "\n")
cat("endowment 50:20, t = 0,5,10,19,20:", reserve(ilt, "endowment", x = 50, n = 20, t = c(0, 5, 10, 19, 20)), "\n")
cat("term 50:20, t = 0,5,10,19,20:", reserve(ilt, "term", x = 50, n = 20, t = c(0, 5, 10, 19, 20)), "\n")
cat("whole life 50, 20 premiums, t = 10,20,30:", reserve(ilt, "wholeLife", x = 50, premiumTerm = 20, t = c(10, 20, 30)), "\n")
cat("pure endowment 50:20, t = 10:", reserve(ilt, "pureEndowment", x = 50, n = 20, t = 10), "\n")

cat("\n[pension: deferred annuity from 65, age 40, 12000 a year]\n")
cat("yearly: value now", 12000 * axn(ilt, 40, m = 25), " premium", premium(ilt, "annuity", x = 40, m = 25, benefit = 12000), "\n")
cat("monthly: value now", 12000 * axn(ilt, 40, m = 25, k = 12), " premium",
    premium(ilt, "annuity", x = 40, m = 25, benefit = 12000, k = 12), "\n")
cat("a-due 65 monthly:", axn(ilt, 65, k = 12), "\n")

cat("\n[soa08Act, the published table: 20-year values at 50]\n")
cat("axn n=20:", axn(soa08Act, 50, n = 20), " Axn n=20:", Axn(soa08Act, 50, n = 20),
    " Exn n=20:", Exn(soa08Act, 50, n = 20), " AExn n=20:", AExn(soa08Act, 50, n = 20), "\n")
cat("1000 A50 (Bowers et al. 1997, Illustrative Life Table):", 1000 * Axn(soa08Act, 50), "\n")
