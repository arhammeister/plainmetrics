# Plan a questionnaire and read the answers

Added in 0.5.0. Recipes for `pm.questionnaire` (from a method to a
questionnaire) and `pm.read_questionnaire` (from a questionnaire or its
answers to the methods that fit). For the whole story, from a research
question to chapter 4, read [Sari's thesis](../guide/coffee-shop-story.md).

## Plan a questionnaire for your method

```python
import plainmetrics as pm

plan = pm.questionnaire("pls_sem", ["service quality", "price", "satisfaction", "loyalty"])
print(plan)
```

You get the answer scale, four freshly written statements per construct (in
English and Bahasa Indonesia), the published source to adapt and cite, the
smallest sample size with every rule behind it, and how to code the answers.

Names can be in English or Bahasa Indonesia, as a list or one text:
`pm.questionnaire("regresi berganda", "kepercayaan, harga, loyalitas")`.

## Put your own setting into the statements

```python
plan = pm.questionnaire(
    "regression",
    "trust, price, loyalty",
    target=("this online shop", "toko online ini"),
)
plan.items[0].en  # 'The prices at this online shop are fair.'
```

For attitude, subjective norm and perceived control, name the behaviour:
`behavior=("buying organic food", "membeli makanan organik")`.

## Choose the model, the outcome and the scale

```python
plan = pm.questionnaire(
    "pls_sem",
    ["service quality", "price", "satisfaction", "loyalty"],
    paths={"satisfaction": ["service quality", "price"], "loyalty": ["satisfaction"]},
    items=5,  # statements per construct: 3, 4 or 5
    scale_points=7,  # 4, 5, 6 or 7
    reverse=True,  # add one reverse-worded statement per construct (code ends in _R)
    effect=0.15,  # the smallest path you want to detect (default 0.2)
)
```

For regression, name the outcome with `outcome="loyalty"` (the default is the
last construct). For mediation list X, the mediator(s) and then Y; for
moderation X, the moderator and then Y.

## Save the questionnaire

```python
plan.save_word("questionnaire.docx")  # language in use
plan.save_word("kuesioner.docx", language="id")  # Bahasa Indonesia
plan.save_word("questionnaire.docx", language="both")  # each statement in both languages
plan.save_sheet("questionnaire.xlsx")  # Google Forms rows, codebook, sample size
plan.save_sheet("questionnaire.csv")  # the Google Forms rows only
```

## Make it a Google Form in one step

```python
print(plan.apps_script(language="id"))
```

Copy the script, open https://script.google.com, create a new project, paste
it and press Run. The form is made in your own Drive and its links are
written in the log. Each construct becomes a multiple-choice grid, so the
answers come back with one column per statement.

## Rehearse the analysis before the real answers come

```python
practice = plan.practice_data()  # made-up answers in the shape of your questionnaire
print(plan.code)  # the analysis code to run later
```

The practice answers are simulated, not real people: use them only to
practise.

## Read a Google Forms export

Download the responses as `.csv` (or open them in Google Sheets and download
as `.xlsx`), then:

```python
reading = pm.read_questionnaire("answers.xlsx")
print(reading)
data = reading.scores()  # adds one score (the average) per construct
```

Answers written as words ("Sangat setuju", "Strongly agree", "4 - Agree")
become numbers. Statements are grouped into constructs by their names
(`TRUST1`, `TRUST2`, or Google Forms grid columns such as
`Trust [I believe this shop is honest]`). If you made a plan, pass it so the
columns get the plan's codes: `pm.read_questionnaire("answers.xlsx", plan=plan)`.

## Read a Word questionnaire before any answers come in

```python
reading = pm.read_questionnaire("my_questionnaire.docx")
print(reading)
```

Number the questions (`1.`, `2.`), put answer options under each one, and
put scale statements in a table whose first row holds the answer numbers
(`1 2 3 4 5`) or words (`STS TS N S SS`). The reading lists the methods that
fit and how many answers each needs.

## Run the methods that fit

```python
print(reading.code)  # code for every method that fits
print(reading.which_method_code())
```

Delete columns with names, e-mail addresses or phone numbers before you share
the data: the reading flags them.
