# Good first issues

Starter tasks for new contributors. Each one is also opened as a GitHub
issue with the `good first issue` label. Comment on the issue before you
start, so two people do not do the same work.

1. **Add the Shapiro-Wilk test.** `scipy.stats.shapiro`, in
   `normality.py`, following `jarque_bera()`. Good for small samples.
2. **Add the Goldfeld-Quandt test.** `statsmodels.stats.diagnostic.het_goldfeldquandt`,
   in `heteroskedasticity.py`.
3. **Add the Ljung-Box test** for a single series or a model's residuals.
   `statsmodels.stats.diagnostic.acorr_ljungbox`, in `autocorrelation.py`.
4. **Notebook display.** Add a `_repr_html_` method to `Result` and `Report`
   so they show as a neat table in Jupyter.
5. **Indonesian explanations.** Add a way to choose the language of the
   text (for example `set_options(language="id")`) and translate the
   heteroskedasticity messages as a first step.
6. **Granger causality wrapper.** Explain
   `statsmodels.tsa.stattools.grangercausalitytests` in plain English,
   including what "Granger causes" does and does not mean.
7. **An example notebook** that walks through a full analysis on a dataset
   that ships with statsmodels.
8. **Check every explanation for jargon.** Read each message as a first-year
   student would and open a pull request for anything unclear.
