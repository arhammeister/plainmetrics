# Quick start: your file to explained results in 5 minutes

This tutorial is for students who have never written code. You will load a
data file, run an analysis and read the result. Every step is one line.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/quick_start_en.ipynb) English · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/mulai_cepat_id.ipynb) Bahasa Indonesia

**Fastest way:** open the
[quick start notebook](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/quick_start_en.ipynb)
in Google Colab and press ▶ on each cell from top to bottom. Nothing needs installing.
In Bahasa Indonesia: [mulai cepat](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/mulai_cepat_id.ipynb).

## 1. Start

```python
import plainmetrics as pm

pm.start()  # prints the four steps below
```

## 2. Load your data

Your file should have one row per respondent (or firm, or year) and the
column names in the first row. CSV and Excel both work.

```python
data = pm.load("my_data.xlsx")
```

In Google Colab, `pm.load()` with nothing inside opens an upload button.
To practise first, use the sample data:

```python
data = pm.load("sample")
```

`pm.load` prints each column, the kind of values it holds and how many cells
are empty:

```text
Your data: 72 rows, 4 columns
=============================

column         kind               empty cells  values
card_spending  number             0            9.58 .. 1898
age            number             0            20 .. 55
income         number             0            1.5 .. 10
owns_home      yes/no (2 values)  0            1.0, 0.0
```

It also tidies the column names (`Customer Satisfaction` becomes
`customer_satisfaction`), drops empty rows and columns left over from Excel,
and reads numbers written with a decimal comma (`3,5`) as numbers.

## 3. Analyse

Say what you want to explain (`y`) and what you think explains it (`x`),
using the column names that were printed:

```python
result = pm.analyze(data, y="card_spending", x=["age", "income", "owns_home"])
print(result)
```

The result opens with what was run and why:

```text
Analysis: what explains card_spending
=====================================

Method: Linear regression (OLS)
Why: card_spending is a number, so linear regression (OLS) explains it from age, income,
owns_home; then the usual checks run.
```

Then each coefficient in plain words, how well the model fits, and every
assumption check with its verdict and next step. It ends with what you can
do next.

## 4. Plots and Excel

```python
pm.plot(result.model)  # the check plots
result.save("results.xlsx")  # the coefficient table and the checks
```

## 5. A Word report for your thesis

```python
result.save_word("report.docx")
```

The file holds what was run and why, an APA-style results table, a write-up
paragraph to adapt, the checks, the check plots and the plain-language
explanation. It needs one extra package: `pip install "plainmetrics[report]"`
(the Colab notebook installs it for you).

## 6. Or ask in plain words

Write your research question as a sentence, with your column names in it:

```python
result = pm.ask(data, "does income affect card spending?")
print(result)
```

It starts with what it understood, so you can check it:

```text
I understood: outcome (Y) = card_spending; predictor (X) = income.
```

If a word fits two columns, or it cannot tell the outcome from the
predictors, it runs nothing and lists the calls to choose from.

## Other questions, same call

```python
pm.analyze(data, y="score", group="class")  # compare groups
pm.analyze(data, y="loyalty", x="price", mediator="trust")  # mediation
pm.analyze(data, y="loyalty", x="price", moderator="age")  # moderation
```

Not sure which one fits your research question? `pm.which_method(ask=True)`
asks you one question at a time.

## In Bahasa Indonesia

```python
pm.language("id")
```

Every explanation, and every message about a problem in the data, is then in
Bahasa Indonesia. To see both languages, one after the other:

```python
pm.language("both")
result.save_word("report.docx")  # English report, then the Indonesian one
```

Next: [how to analyse your own file](../how-to/analyze-your-file.md) covers
Excel sheets, text columns, empty cells and the messages you may see.
