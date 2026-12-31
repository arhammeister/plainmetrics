suppressMessages(library(lavaan))
options(digits=10)
d <- read.csv("tests/data/process_sim.csv")
p <- function(...) cat(sprintf("%s %.8f\n", paste0(...), 0)[0], ...)
show <- function(name, v) cat(name, sprintf("%.8f", v), "\n")
# Model 4 parallel with covariate
a1 <- lm(m1 ~ x + cov, d); a2 <- lm(m2 ~ x + cov, d); yy <- lm(y ~ x + m1 + m2 + cov, d)
show("m4 ind1", coef(a1)["x"]*coef(yy)["m1"]); show("m4 ind2", coef(a2)["x"]*coef(yy)["m2"])
se1 <- sqrt(coef(yy)["m1"]^2*vcov(a1)["x","x"] + coef(a1)["x"]^2*vcov(yy)["m1","m1"]); show("m4 sobel_se1", se1)
show("m4 direct", coef(yy)["x"]); show("m4 total", coef(lm(y ~ x + cov, d))["x"])
# lavaan check of the same model
mod <- 'm1 ~ a1*x + cov
m2 ~ a2*x + cov
y ~ c*x + b1*m1 + b2*m2 + cov
m1 ~~ m2
ind1 := a1*b1
ind2 := a2*b2
diff := a1*b1 - a2*b2'
fit <- sem(mod, data=d)
pe <- parameterEstimates(fit); print(pe[pe$op==":=", c("label","est","se")], digits=8)
set.seed(1); fitb <- sem(mod, data=d, se="bootstrap", bootstrap=2000)
pb <- parameterEstimates(fitb, boot.ci.type="perc"); print(pb[pb$op==":=", c("label","est","ci.lower","ci.upper")], digits=6)
# Model 6 serial
s1 <- lm(m1 ~ x, d); s2 <- lm(m2 ~ x + m1, d); sy <- lm(y ~ x + m1 + m2, d)
show("m6 x-m1-y", coef(s1)["x"]*coef(sy)["m1"]); show("m6 x-m2-y", coef(s2)["x"]*coef(sy)["m2"]); show("m6 x-m1-m2-y", coef(s1)["x"]*coef(s2)["m1"]*coef(sy)["m2"])
# Model 7 (uncentered), W probes at 16/50/84 percentiles
q <- quantile(d$w, c(.16,.5,.84), type=7)
f7a <- lm(m1 ~ x*w, d); f7y <- lm(y ~ x + m1, d)
show("m7 index", coef(f7a)["x:w"]*coef(f7y)["m1"])
show("m7 cond", (coef(f7a)["x"] + coef(f7a)["x:w"]*q)*coef(f7y)["m1"])
# Model 14
f14a <- lm(m1 ~ x, d); f14y <- lm(y ~ x + m1*w, d)
show("m14 index", coef(f14a)["x"]*coef(f14y)["m1:w"]); show("m14 cond", coef(f14a)["x"]*(coef(f14y)["m1"]+coef(f14y)["m1:w"]*q))
# Model 58
f58y <- lm(y ~ x + m1*w, d)
show("m58 cond", (coef(f7a)["x"]+coef(f7a)["x:w"]*q)*(coef(f58y)["m1"]+coef(f58y)["m1:w"]*q))
# Model 1, JN by quadratic
f1 <- lm(y ~ x*w, d); b <- coef(f1); V <- vcov(f1)
show("m1 slopes", b["x"]+b["x:w"]*q)
show("m1 slope se", sqrt(V["x","x"] + 2*q*V["x","x:w"] + q^2*V["x:w","x:w"]))
tc <- qt(.975, f1$df.residual)
A <- b["x:w"]^2 - tc^2*V["x:w","x:w"]; B <- 2*(b["x"]*b["x:w"] - tc^2*V["x","x:w"]); C <- b["x"]^2 - tc^2*V["x","x"]
show("m1 jn", sort(c((-B - sqrt(B^2-4*A*C))/(2*A), (-B + sqrt(B^2-4*A*C))/(2*A))))
f1r <- lm(y ~ x + w, d); show("m1 r2change", summary(f1)$r.squared - summary(f1r)$r.squared)
# Model 3
f3 <- lm(y ~ x*w*z, d); b3 <- coef(f3); show("m3 xwz", b3["x:w:z"]); show("m3 p", summary(f3)$coefficients["x:w:z",4])
show("m3 slope w=q2,z=1", b3["x"]+b3["x:w"]*q[2]+b3["x:z"]*1+b3["x:w:z"]*q[2]*1)
# Model 8 / mediated moderation (uncentered)
f8a <- lm(m1 ~ x*w, d); f8y <- lm(y ~ x*w + m1, d); ft <- lm(y ~ x*w, d)
show("m8 index", coef(f8a)["x:w"]*coef(f8y)["m1"]); show("m8 total xw", coef(ft)["x:w"]); show("m8 direct xw", coef(f8y)["x:w"])
