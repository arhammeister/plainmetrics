# Good first issues

Starter tasks for new contributors. Each one is also opened as a GitHub
issue with the `good first issue` label. Comment on the issue before you
start, so two people do not do the same work.

1. **Translate the remaining tests into Bahasa Indonesia.** Johansen,
   Granger and the IV checks still show English text. Add their entries to
   `src/plainmetrics/_i18n.py`, following the existing ones.
2. **Add another language.** Copy the `"id"` blocks in `_i18n.py` and
   translate them. Spanish, Portuguese and French would reach many students.
3. **Add the Chow test** for a structural break at a known date.
4. **Add Cook's distance** to flag influential rows, with a plain-English
   explanation of when (not) to drop them.
5. **Add the Phillips-Perron unit root test**, using the optional `arch`
   package.
6. **Breusch-Pagan LM test for random effects** in panel data (is pooled OLS
   enough?).
7. **An example notebook** that walks through a full analysis on a dataset
   that ships with statsmodels.
8. **Check every explanation for jargon.** Read each message as a first-year
   student would and open a pull request for anything unclear.
