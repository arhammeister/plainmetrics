# How the questionnaire helper works, and why

Added in 0.5.0.

## Why the statements are freshly written

Published scales are someone's work. Copying their statements word for word
into a new questionnaire, without permission or a citation, is plagiarism,
and some scales are sold under licence. So every sample statement in
plainmetrics was written for plainmetrics. Each construct names one published
source that defines it (for example Davis, 1989, for perceived usefulness).
The student's job is the one a supervisor expects: read that source, adapt
the statements to the setting, and cite it in the method chapter.

The statements follow a few simple rules: one idea per statement, everyday
words, no double negatives, and the same agree-disagree scale for all. The
Indonesian versions are written in plain Bahasa Indonesia, not word for word.
A reverse-worded statement (agreeing means *less* of the construct) is
optional: it can catch careless answers, but such statements sometimes form a
group of their own in factor analysis, so they are off by default.

## How the sample size is worked out

There is no single right number, so the plan shows every rule it used, with
its source, and asks for the largest of the minimum rules.

- **PLS-SEM.** The inverse square root method (Kock & Hadaya, 2018) asks how
  many answers are needed to find the smallest path you care about at 5%
  significance with 80% power: n > (2.486 / p_min)^2. For p_min = 0.2 that is
  155, the value in Hair et al. (2022). The plan also checks the largest
  regression inside the model with a power analysis. The old ten-times rule is
  shown but not required: it often gives too few answers.
- **CB-SEM and CFA.** Maximum likelihood needs larger samples. The plan asks
  for at least 200 and at least 10 answers per free parameter (Jackson, 2003;
  Kline, 2016). For k statements on m constructs with one loading fixed per
  construct there are 2k + m(m-1)/2 free parameters: 21 for the classic
  nine-test, three-factor Holzinger-Swineford model, as lavaan reports.
- **Regression and mediation.** A power analysis of the F test for the
  outcome's equation, computed as G*Power does (Faul et al., 2009), and Green's
  (1991) rule of 50 + 8 per predictor. Mediation with small paths needs several
  hundred answers (Fritz & MacKinnon, 2007).
- **Moderation.** The power to find the interaction term. Interactions are
  often small, so the plan also shows the number for f2 = 0.02.
- **t-test, ANOVA, correlation.** Power analyses for a medium effect (Cohen,
  1988).
- **Logistic regression.** Ten cases of the rarer answer per predictor
  (Peduzzi et al., 1996).

Every number is checked in the tests against the published table or G*Power.
Invite about 20% more people than the plan asks for: some will not finish.

## How a questionnaire is read

`pm.read_questionnaire` does not use an AI model and sends nothing anywhere.
It follows fixed rules, so the same file always gives the same reading.

1. **Each column's kind.** Whole numbers from 0 or 1 up to at most 10 are an
   answer scale; scale words ("Sangat setuju", "Strongly agree", "4 -
   Agree") are turned into numbers, using the 7-point order when words such
   as "agak setuju" or "somewhat agree" appear; two answers such as yes/no or
   0/1 are yes/no; a few repeated answers are categories; many different long
   answers are open text; answers with commas or semicolons that repeat a few
   choices are tick-all-that-apply; columns whose names say time stamp, e-mail,
   name or phone are recognised as such.
2. **Constructs.** Statements are grouped by their names: `TRUST1`,
   `trust_2` and `X1.3` by the part before the number, Google Forms grids by
   the part before `[`. Names like `Q1`, `Q2` are too general to group, so
   the reading suggests exploratory factor analysis to find the groups. With a
   plan, columns are matched to the plan's statements and codes.
3. **Methods that fit.** From the constructs and the other questions: scale
   reliability, PLS-SEM, CFA, regression and mediation for two or more
   constructs; group comparisons for category questions; logistic regression
   for yes/no questions; chi-square for two category questions; Friedman for
   rankings. Each is marked ready when the sample meets the same rules as the
   plan.
4. **What is missing.** Personal data to remove, open answers to read by
   hand, single-statement constructs, statements that go against the rest of
   their construct (a sign of a reverse-worded statement that was not
   flipped), and questions with many empty answers.

These rules cover the usual student questionnaire. A question can be read
the wrong way (a 1-to-5 count of children looks like an answer scale), so
always read the "Each question" list before you run anything.

## Privacy

Questionnaire answers are personal data. The plan's opening letter tells
respondents their answers are anonymous and voluntary, the Google Form it
builds does not collect e-mail addresses, and the reading flags columns with
names, e-mail addresses or phone numbers so they can be deleted before the
data are shared or put in a thesis.
