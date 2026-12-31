# Reference numbers for tests/test_dynpanel.py: plm::pgmm on the Arellano and Bond (1991) data.
#   Rscript tests/reference/dynamic_panel.R
options(digits = 10)
suppressMessages(library(plm))
e <- read.csv("tests/data/emplUK.csv")
f <- log(emp) ~ lag(log(emp), 1:2) + lag(log(wage), 0:1) + log(capital) + lag(log(output), 0:1) | lag(log(emp), 2:99)
print(summary(pgmm(f, data = e, index = c("firm", "year"), effect = "twoways", model = "twosteps"), robust = TRUE))
print(summary(pgmm(f, data = e, index = c("firm", "year"), effect = "twoways", model = "onestep"), robust = TRUE))
