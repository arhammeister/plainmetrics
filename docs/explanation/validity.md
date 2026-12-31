# Validity in plain words

A bathroom scale can be **reliable** (it shows the same number every morning) and still **not valid** (it is
2 kg off). Questionnaires are the same: items can agree with each other and still measure the wrong idea.
Validity has several faces, and each check in plainmetrics looks at one.

**Content validity** - do the items cover the idea, and only the idea? You cannot test this with answers from
respondents; you ask experts. If 5 of 6 experts call an item relevant, its I-CVI is 5/6 = 0.83. Some agreement
would happen by chance, so the modified kappa takes chance out. Lawshe's CVR asks whether more experts call an
item "essential" than coin flips would give. Aiken's V uses the whole rating scale and gives an interval, so
you see how sure you can be with few experts.

**Criterion validity** - does the scale go with something outside it that it should go with? A sales-skill test
should correlate with actual sales. Measured at the same time it is *concurrent* validity; measured later it is
*predictive*. If the scale still adds to the prediction after other predictors, it has *incremental* validity.

**Nomological validity** - does the scale sit in the "web" of ideas the way theory says (Cronbach & Meehl,
1955)? Trust should go up with loyalty and perhaps down with perceived risk. If the signs and significance come
out as predicted, the scale behaves like the idea it claims to measure.

**Convergent and discriminant validity** are the AVE and HTMT checks you already get from `pm.reliability`,
`pm.cfa` and `pm.pls_sem`.

No single number proves validity. A thesis builds a case: expert review before data collection, then
reliability, convergent and discriminant validity, then criterion or nomological evidence.
