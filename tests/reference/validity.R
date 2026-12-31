# plainmetrics 0.5.0: reference numbers for pm.criterion_validity and pm.nomological_validity.
# Run from the repository root: Rscript tests/reference/validity.R  (R 4.3.3, jsonlite)
library(jsonlite)
d <- read.csv("src/plainmetrics/data/corp_rep.csv")
d$like <- rowMeans(d[, c("like_1", "like_2", "like_3")])
d$comp <- rowMeans(d[, c("comp_1", "comp_2", "comp_3")])
d$cuslm <- rowMeans(d[, c("cusl_1", "cusl_2", "cusl_3")])
x <- na.omit(d[, c("like", "cusl_1", "comp_1", "comp_2")])
ct <- cor.test(x$like, x$cusl_1)
ct90 <- cor.test(x$like, x$cusl_1, conf.level = 0.90)
m0 <- lm(cusl_1 ~ comp_1 + comp_2, data = x)
m1 <- lm(cusl_1 ~ comp_1 + comp_2 + like, data = x)
a <- anova(m0, m1)
y <- na.omit(d[, c("like", "comp", "cusa", "cuslm")])
pairs <- list(c("like", "cusa"), c("comp", "cuslm"), c("cusa", "cuslm"))
ps <- sapply(pairs, function(p) cor.test(y[[p[1]]], y[[p[2]]])$p.value)
rs <- sapply(pairs, function(p) cor(y[[p[1]]], y[[p[2]]]))
out <- list(
  R = R.version.string, n = nrow(x),
  r = unname(ct$estimate), p = ct$p.value, ci95 = ct$conf.int[1:2], ci90 = ct90$conf.int[1:2],
  delta_r2 = summary(m1)$r.squared - summary(m0)$r.squared, f = a$F[2], p_incremental = a$`Pr(>F)`[2],
  nomological = list(r = rs, p = ps, holm = p.adjust(ps, "holm"), bonferroni = p.adjust(ps, "bonferroni"))
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), "tests/data/validity_reference.json")
