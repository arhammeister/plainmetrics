# Sari's thesis: from a question to chapter 4 with plainmetrics

*A storytelling guide for students. Added in 0.5.0. Bahasa Indonesia:
[Skripsi Sari](kisah-kedai-kopi.md). PDF and Word versions:
[coffee-shop-story.pdf](coffee-shop-story.pdf),
[coffee-shop-story.docx](coffee-shop-story.docx).*

Sari is a final-year management student. Every morning she buys a coffee at
Kopi Senja, a small coffee shop near campus. Some of her friends go there
every day; others tried it once and never came back. Her supervisor says:
"That is your thesis. Find out what makes customers loyal."

This guide follows Sari from that first idea to chapter 4 of her thesis. Each
chapter shows the point-and-click way first (the Colab menus, no code), then
the same step in code, and ends with **Try it yourself** on practice data
that comes with plainmetrics.

> **About the practice data.** Kopi Senja is made up, and so are its 210
> customers: `pm.datasets.load("coffee_shop")` holds simulated answers. Use
> them to practise. Never report them as real findings.

To follow along, open a new notebook in Google Colab and run:

```python
# Run this once in Colab: %pip install plainmetrics
import plainmetrics as pm
```

---

## Chapter 1. The question and the method

Sari writes her question in one sentence:

*Do service quality and fair prices make customers satisfied, and does
satisfaction make them loyal?*

That gives her four **constructs**: ideas that cannot be measured with one
number, so each is measured with a few questionnaire statements.

- **Service quality** and **price fairness** come first (the causes she
  expects).
- **Satisfaction** sits in the middle (it carries the effect).
- **Loyalty** is the outcome.

Her three hypotheses:

1. H1: Better service quality leads to higher satisfaction.
2. H2: Fairer prices lead to higher satisfaction.
3. H3: Higher satisfaction leads to higher loyalty.

A construct in the middle that carries an effect is a **mediator**. Sari
asks plainmetrics which method fits.

**With the menus.** Run the cell below. In the method menu (step 3), choose
**Help me choose a method**, answer its boxes (the outcome is a rating, the
variables are questionnaire constructs, there is a mediator) and press
**Run**. The result shows the options and the suggestion.

```python
# GUI
pm.gui()  # the core module: the method menu includes "Help me choose a method"
```

**In code.** The same questions as one call:

```python
choice = pm.which_method(
    "rating",
    latent=True,
    predictors=2,
    mediator="satisfaction",
    y="loyalty",
    x=["service_quality", "price_fairness"],
)
print(choice)
```

The answer lists options A to D. Option A (simple mediation on construct
scores) is the suggestion for a quick, clear test. Option D, **PLS-SEM**,
measures every construct with its own statements and tests all the paths in
one model. Sari's supervisor wants the whole model, so Sari chooses PLS-SEM,
and she will check the mediation with option A as well.

> **Try it yourself.** Run `pm.which_method(ask=True)` and answer the
> questions for your own topic. Write down the suggested option and why.

---

## Chapter 2. The questionnaire, written with the helper

Sari needs statements for each construct, the answer scale, the number of
respondents and a questionnaire she can send. She asks the questionnaire
helper.

**With the menus.** In `pm.gui(modules=["management"])`, choose **Plan a
questionnaire** in the method menu (it needs no file), pick PLS-SEM, type
the four constructs and what customers rate ("this coffee shop"), and press
**Run**. The plan appears under the button, with the code to save the files.

**In code.**

```python
plan = pm.questionnaire(
    "pls_sem",
    ["service quality", "price fairness", "satisfaction", "loyalty"],
    paths={"satisfaction": ["service quality", "price fairness"], "loyalty": ["satisfaction"]},
    target=("this coffee shop", "kedai kopi ini"),
    topic=("coffee shop customers", "pelanggan kedai kopi"),
)
print(plan)
```

The plan tells Sari four things.

1. **The scale.** A 5-point agree-disagree scale: 1 = strongly disagree to
   5 = strongly agree, the same for every statement.
2. **The statements.** Four per construct, in English and Bahasa Indonesia.
   They are freshly written examples, not copied from a published scale.
   Under each construct is the published source to read, adapt and cite in
   the method chapter (for service quality, Parasuraman et al., 1988).
3. **The sample size.** At least 155 complete answers, from the inverse
   square root method (Kock & Hadaya, 2018) for paths of 0.2 or more. Sari
   invites about 20% more people, around 190, because some will not finish.
4. **The coding.** Each statement becomes a column named by its code (SQ1,
   SQ2, ...), holding 1 to 5. Empty answers stay empty.

```python
print(plan.sample_size)
print(plan.codebook().head(6))
```

Sari saves a Word version to print and a sheet to build a Google Form:

```python
plan.save_word("questionnaire.docx", language="both")
plan.save_sheet("questionnaire.xlsx")
script = plan.apps_script(language="id")
print(script[:300])
```

The Word file has an opening letter (anonymous, voluntary), a part about the
respondent, one table per construct, and a last page for Sari only with the
codebook and the sources. The script builds the same questionnaire as a
Google Form in her own Google account: she pastes it at script.google.com and
presses Run.

Before sending it out, Sari does two things the plan advises:

- She asks three lecturers to rate how well each statement fits its
  construct (content validity).
- She tests the questionnaire on 30 classmates and rewrites the one
  statement they found confusing.

> **Try it yourself.** Make a plan for your own topic, for example
> `pm.questionnaire("regression", "trust, price, purchase intention",
> target="this online shop")`. Read the statements: which would you change
> for your setting?

---

## Chapter 3. Load the answers and check them

Two weeks later 210 customers have answered the Google Form. Sari downloads
the answers as an Excel file.

For practice, we save the sample data as if it were that download:

```python
answers = pm.datasets.load("coffee_shop")
answers.to_excel("answers.xlsx", index=False)
```

**With the menus.** In step 2 (**Your data**), press **Upload / Unggah**,
choose `answers.xlsx`, read the column list (each column, the kind of answers
it holds and any empty cells) and press **Looks right, use it**. Then choose
**Read my questionnaire answers** in the method menu and press **Run**.

**In code.** `pm.read_questionnaire` reads the file, recognises each kind of
question, groups the statements into constructs and lists the methods that
fit. Passing the plan matches the columns to its codes:

```python
reading = pm.read_questionnaire("answers.xlsx", plan=plan)
print(reading)
```

It reports 210 answers to 21 questions: 16 scale statements in four
constructs, three category questions (age group, gender, how often), one
yes/no question (the loyalty card) and the respondent number. PLS-SEM is
marked `[ok]` because 210 is more than 155. CB-SEM is not, because it needs
about 380 answers for this many statements.

If words like "Setuju" or "Strongly agree" were in the file instead of
numbers, they would already be turned into 1 to 5. Columns with names, e-mail
addresses or phone numbers would be flagged: delete those before sharing the
data.

`reading.scores()` gives the answers with one score per construct, the
average of its four statements:

```python
data = reading.scores()
print(data[["service_quality", "price_fairness", "satisfaction", "loyalty"]].describe().round(2))
```

> **Try it yourself.** Open your own Google Forms answers (or the practice
> file) with `pm.read_questionnaire`. Which methods are marked `[ok]`, and
> which need more answers?

---

## Chapter 4. Run the analysis and read it

### Step 1: are the scales reliable?

Before testing any path, Sari checks that each construct's statements hang
together and that the constructs are different from each other.

**With the menus.** In the management module, choose **Questionnaire
reliability and validity (alpha, CR, AVE, HTMT)**, write one line per
construct in the box (`service_quality: SQ1, SQ2, SQ3, SQ4`, and so on) and
press **Run**. For the whole model, choose **PLS-SEM (SmartPLS-style)**.

```python
# GUI
pm.gui(modules=["management"])
```

**In code.**

```python
check = pm.reliability(data, reading.constructs)
print(check)
```

How Sari reads it:

- **Cronbach's alpha** and **composite reliability** are between 0.82 and
  0.87 for every construct: above the usual 0.70, so each set of statements
  gives a usable score.
- **AVE** (average variance extracted) is above 0.50 for every construct:
  the shared idea explains at least half of what the statements measure.
- **HTMT** is below 0.85 for every pair (the highest is satisfaction and
  loyalty, 0.55): the constructs measure different ideas.

### Step 2: the whole model with PLS-SEM

```python
model = pm.pls_sem(
    data,
    measurement=reading.constructs,
    structural=plan.paths,
    bootstrap=1000,
    seed=1,
)
print(model)
```

How Sari reads it:

- **Service quality -> satisfaction: 0.22**, with a 95% bootstrap interval
  that leaves out zero. H1 is supported.
- **Price fairness -> satisfaction: 0.26**, also clear. H2 is supported.
- **Satisfaction -> loyalty: 0.46**, the strongest path. H3 is supported.
- **R-squared** tells how much of each outcome the model explains. Service
  quality and price explain a small part of satisfaction (about 12%), so
  other things matter too: a point for the discussion.
- The **indirect effects** (service quality -> satisfaction -> loyalty, and
  price -> satisfaction -> loyalty) are both clear: satisfaction carries the
  effect to loyalty.

The `seed=1` makes the bootstrap give the same numbers every time, so Sari's
supervisor can repeat them.

### Step 3: a second look at the mediation

Sari checks one mediation with the construct scores, as the method picker
suggested:

```python
mediation = pm.analyze(data, y="loyalty", x="service_quality", mediator="satisfaction")
print(mediation)
```

The indirect effect has a bootstrap interval above zero, and the direct
effect of service quality on loyalty is not clear once satisfaction is in the
model. Both methods tell the same story.

> **Try it yourself.** Change the model: add a direct path from service
> quality to loyalty with
> `structural={"satisfaction": ["service_quality", "price_fairness"], "loyalty": ["satisfaction", "service_quality"]}`.
> Is the new path clear? Does the indirect effect change?

---

## Chapter 5. Write chapter 4 with the Word report

Chapter 4 of an Indonesian thesis (*Bab 4: Hasil dan Pembahasan*) usually
has five parts. plainmetrics gives Sari a start for each.

**1. Respondent profile.** A table of who answered:

```python
for column in ["age_group", "gender", "frequency", "member"]:
    print(answers[column].value_counts(normalize=True).mul(100).round(1), "\n")
```

**2. Measurement model** (the reliability table from chapter 4, step 1) and
**3. structural model** (the paths, R-squared and indirect effects from step
2).

**4. Hypothesis table.** One row per hypothesis: the path, its coefficient,
the interval and "supported" or "not supported".

**5. Discussion.** What the numbers mean for Kopi Senja: satisfaction is the
key to loyalty, and service and prices both raise satisfaction.

**With the menus.** Under any result, press **Make a Word report**. The
report is in the language chosen in step 1.

**In code.** Every result saves a Word report: what was run and why, an
APA-style table, sentences to adapt, the checks and the plain-language
explanation.

```python
mediation.save_word("chapter4_mediation.docx", language="both")
pm.word_report(model, "chapter4_pls_sem.docx", language="id")
```

Sari adapts the sentences to her own words, adds her tables, and cites the
sources the plan gave her. Her supervisor's last comment: "Clear question,
clear method, clear story. Well done."

> **Try it yourself.** Save a Word report of your own analysis in Bahasa
> Indonesia (`language="id"`). Read the write-up paragraph: what would you
> change before it goes into your thesis?

---

## What Sari used, in order

| Step | Menus (GUI) | Code |
|---|---|---|
| Choose the method | Help me choose a method | `pm.which_method(...)` |
| Write the questionnaire | Plan a questionnaire | `pm.questionnaire(...)`, `.save_word()`, `.save_sheet()`, `.apps_script()` |
| Read the answers | Upload / Unggah, then Read my questionnaire answers | `pm.read_questionnaire(...)`, `.scores()` |
| Check the scales | Questionnaire reliability and validity | `pm.reliability(...)` |
| Test the model | PLS-SEM (SmartPLS-style) | `pm.pls_sem(...)`, `pm.analyze(...)` |
| Write chapter 4 | Make a Word report | `.save_word(...)`, `pm.word_report(...)` |

Next: the [how-to recipes for questionnaires](../how-to/questionnaire.md),
the [reference](../reference/questionnaire.md) and
[why the helper works the way it does](../explanation/questionnaire.md).
