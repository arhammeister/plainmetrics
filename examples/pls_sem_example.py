"""PLS-SEM on the corporate reputation data of the PLS-SEM primer (Hair et al., 2022).

Run:  python examples/pls_sem_example.py
"""

import plainmetrics as pm
from plainmetrics.pls_sem import pls_sem  # also available as pm.pls_sem

df = pm.datasets.load("corp_rep")

model = """
# measurement (outer) model: =~ reflective, <~ formative
QUAL <~ qual_1 + qual_2 + qual_3 + qual_4 + qual_5 + qual_6 + qual_7 + qual_8
PERF <~ perf_1 + perf_2 + perf_3 + perf_4 + perf_5
CSOR <~ csor_1 + csor_2 + csor_3 + csor_4 + csor_5
ATTR <~ attr_1 + attr_2 + attr_3
COMP =~ comp_1 + comp_2 + comp_3
LIKE =~ like_1 + like_2 + like_3
CUSA =~ cusa
CUSL =~ cusl_1 + cusl_2 + cusl_3

# structural (inner) model
COMP ~ QUAL + PERF + CSOR + ATTR
LIKE ~ QUAL + PERF + CSOR + ATTR
CUSA ~ COMP + LIKE
CUSL ~ COMP + LIKE + CUSA
"""

# 5,000 resamples is the recommended setting for a thesis; 1,000 keeps this example quick.
fit = pls_sem(df, model, bootstrap=1000, seed=2027)
fit.plspredict(folds=10, repeats=10, seed=2027)  # out-of-sample predictive power

print(fit)  # the full plain-language reading with every check
print()
print(pm.advise(fit))  # what to do about anything the checks flagged
print()
print(fit.write_up())  # a methods-and-results paragraph to adapt

pm.set_options(language="id")
print(fit.summary())  # the same reading in Bahasa Indonesia
