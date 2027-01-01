# Questionnaire helpers

Added in 0.5.0. Both functions are available as `pm.<name>`.

## `questionnaire(technique, constructs, *, outcome=None, paths=None, items=None, scale_points=5, reverse=False, effect=None, groups=None, target=None, behavior=None, topic=None, demographics=True)`

Plans a questionnaire for a method and returns a `QuestionnairePlan`.

| Parameter | Meaning |
|---|---|
| `technique` | `"pls_sem"`, `"sem"`, `"cfa"`, `"efa"`, `"regression"`, `"mediation"`, `"moderation"`, `"ttest"`, `"anova"`, `"correlation"`, `"logistic"` or `"reliability"`. Common names work: `"PLS-SEM"`, `"SmartPLS"`, `"AMOS"`, `"regresi berganda"`, `"uji t"`, `"uji validitas dan reliabilitas"`. |
| `constructs` | List of names, or one text separated by commas, in English or Bahasa Indonesia. Outcome last; for mediation X, mediator(s), Y; for moderation X, moderator, Y. |
| `outcome` | The construct to explain (default: the last one). |
| `paths` | PLS-SEM and CB-SEM only: `{"outcome": ["predictor", ...]}`. Default: every other construct explains the outcome. |
| `items` | Statements per construct: 3, 4 or 5. Default 4 (5 for EFA). |
| `scale_points` | 4, 5, 6 or 7 points on the agree-disagree scale. |
| `reverse` | Add one reverse-worded statement per construct (code ending in `_R`). |
| `effect` | Effect to detect: smallest path (PLS-SEM, default 0.2), f2 (regression, mediation, moderation, 0.15), d (t-test, 0.5), f (ANOVA, 0.25), r (correlation, 0.3), or the share of the rarer answer (logistic, 0.5). |
| `groups` | ANOVA: number of groups (default 3). |
| `target` | What respondents rate: `"this coffee shop"` or `("this coffee shop", "kedai kopi ini")`. |
| `behavior` | The behaviour for attitude, subjective norm and perceived control. |
| `topic` | One line for the opening letter. |
| `demographics` | Add age group, gender and use (or years at work). |

Raises `DataProblem` (a `ValueError`) with the fix for an unknown method, too
few constructs, an unknown construct in `paths` or an option out of range.

### `QuestionnairePlan`

| Member | What it holds |
|---|---|
| `technique`, `method` | The method key and its name (English, Indonesian). |
| `constructs` | Each construct: `name`, `ident` (the column-safe name), `code`, `known` (library entry with `source` to cite, or `None`), `items`, `role`. |
| `items` | Every statement: `code`, `en`, `idn`, `reverse`. |
| `scale_points`, `scale_labels(language)` | The answer scale. |
| `paths` | Which constructs explain which. |
| `rules`, `sample_size`, `sample_size_table(language)` | Every sample-size rule (`name`, `n`, `basis`, `source`, `minimum`) and the smallest sample meeting all minimum rules. |
| `questions` | Other questions (age group, gender, use, group, yes/no outcome). |
| `codebook(language)` | Variable, question, coding and note for every answer. |
| `items_table(language)` | One row per statement. |
| `unknown` | Constructs with no stored statements (placeholders in brackets). |
| `notes` | Good-practice advice in both languages. |
| `code` | The analysis code to run once the answers are in. |
| `practice_data(n=None, *, seed=2027)` | Simulated answers in the shape of the questionnaire. |
| `explain(language)`, `summary(language)`, `to_markdown(language)`, `print()` | The plan as text. |
| `save_word(path, *, language=None)` | Word questionnaire (`.docx`); language `"en"`, `"id"` or `"both"`. |
| `save_sheet(path, *, language=None)` | `.xlsx` (Google Forms rows, codebook, sample size) or `.csv` (rows only). |
| `apps_script(*, language=None)` | Google Apps Script that builds the form in your own account. |

### Sample-size rules

| Method | Rules (minimum unless marked) |
|---|---|
| PLS-SEM | Inverse square root method, n > (2.486 / p_min)^2 (Kock & Hadaya, 2018); power for the largest regression in the model, f2 = 0.15 (Hair et al., 2022); ten-times rule (Barclay et al., 1995; shown, not required). |
| CB-SEM, CFA | At least 200 (Kline, 2016); 10 per free parameter (Jackson, 2003); 20 per parameter (ideal). Free parameters q = 2k + m(m-1)/2 for k statements and m constructs. |
| EFA | At least 100; 5 per statement; 10 per statement (better) (Hair et al., 2019). |
| Regression, mediation | Power analysis as G*Power (Faul et al., 2009); 50 + 8 x predictors (Green, 1991). |
| Moderation | Power for the interaction term; for a small interaction f2 = 0.02 (better). |
| t-test, ANOVA, correlation | Power analysis (Cohen, 1988). |
| Logistic | 10 events per predictor (Peduzzi et al., 1996). |
| Reliability | Pilot of 30 (Johanson & Brooks, 2010). |

## `read_questionnaire(source, *, sheet=0, plan=None)`

Reads answers (DataFrame, `.csv`, `.tsv`, `.txt`, `.xlsx`, `.xlsm`, `.xls`,
Google Forms exports) or a Word questionnaire (`.docx`) and returns a
`QuestionnaireReading`. `plan` matches questions to a plan's codes and
constructs.

Question kinds: `likert` (agree-disagree scale, as numbers or words),
`yes_no`, `category`, `number`, `ranking`, `multi_select` (tick all that
apply), `open_text`, `timestamp`, `id` (respondent number), `personal`
(names, e-mail, phone) and `empty`.

### `QuestionnaireReading`

| Member | What it holds |
|---|---|
| `source`, `kind`, `n` | File name, `"answers"` or `"form"`, number of respondents. |
| `questions` | One row per question: `column`, `question`, `kind`, `detail`, `construct`, `reverse`. |
| `constructs` | Construct name to its statement columns. |
| `data` | Answers ready to analyse: scale words as numbers, yes/no as 1/0, plain column names. |
| `scores(*, flip=True)` | `data` plus one average score per construct, reverse-worded statements flipped first. |
| `options` | Methods that fit (`key`, `name`, `why`, `needs`, `code`, `ready`, `missing`). |
| `missing` | What is missing or worth fixing (personal data, open text, single statements, statements that go against their construct, many empty answers, no group question). |
| `code`, `which_method_code()` | Code for every method that fits; a `pm.which_method` call for a second opinion. |
| `explain(language)`, `summary(language)`, `to_markdown(language)`, `print()` | The reading as text. |

Files are capped at the size `pm.load` allows. Word files are refused when
they would unpack to more than 200 MB, hold more than 2000 parts or are
compressed more than 1000 times; their XML is read without resolving
entities.
