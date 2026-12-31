# Ask in plain words and save a Word report

Added in 0.4.0. Recipes for `pm.ask`, `pm.word_report` and the two-language
mode.

## Ask a research question

```python
import plainmetrics as pm

data = pm.load("survey.xlsx")
result = pm.ask(data, "does price affect loyalty?")
print(result)
```

Name your columns the way you would say them: `customer loyalty` finds the
column `customer_loyalty`, and `loyalty` alone finds it too when no other
column has that word. The question can be in English or Bahasa Indonesia.

| You ask | It runs |
|---|---|
| `does price affect loyalty?`, `the effect of price and trust on loyalty`, `is loyalty affected by price?` | regression: Y = loyalty, X = price (and trust) |
| `does loyalty differ by gender?`, `perbedaan loyalitas berdasarkan gender` | compare groups |
| `does price affect loyalty through trust?`, `does trust mediate the effect of price on loyalty?` | mediation |
| `does the effect of price on loyalty depend on age?`, `... dimoderasi oleh usia` | moderation |

Check the line `I understood:` before you use the result. `result.code`
holds the `pm.analyze(...)` call that gives the same result, to put in your
own notebook.

## When it is not sure

It runs nothing and lists the choices in `result.options`:

```python
result = pm.ask(data, "what is the relationship between price and trust?")
result.options
# ["pm.analyze(data, y='trust', x='price')", "pm.analyze(data, y='price', x='trust')"]
```

Copy the one you mean, or ask again with a clearer verb ("affects",
"memengaruhi", "the effect of ... on ...").

## Save a Word report

```python
result.save_word("report.docx")  # in the current language
result.save_word("laporan.docx", language="id")  # in Bahasa Indonesia
result.save_word("report.docx", language="both")  # English, then Bahasa Indonesia
pm.word_report(pm.explain(model), "model.docx")  # any plainmetrics report
```

Install the extra package once: `pip install "plainmetrics[report]"`. Use
`plots=False` to leave out the check plots. An old file with the same name
is replaced.

## Read everything in two languages

```python
pm.language("both")
print(result)  # the English explanation, then the Bahasa Indonesia one
pm.language("en")
```

`result.explain(language="both")` does the same for one result without
changing the setting.
