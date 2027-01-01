# Tutorial: the no-code app in Google Colab (10 minutes)

*Added in 0.5.0.* This tutorial takes you from nothing to an explained result and a Word report
without typing any code. You only press buttons and pick from menus.

## 1. Open the app

Click the **Open in Colab** button of your module in the
[list of app notebooks](../how-to/no-code-app.md#one-notebook-per-module). Management students pick
*Management & marketing research*; an engineering student picks *Engineering & quality*. Then press
▶ on the first cell. After a few seconds the app appears:

```python
%pip install -q "plainmetrics[gui]"
import plainmetrics as pm
pm.gui(modules=["management"])
```

## 2. Choose your language and modules

At the top, pick **English**, **Bahasa Indonesia** or **Both / Keduanya**. Below it, tick the
modules you need. **Core** is always on: it loads and checks data, describes columns, compares
groups, finds correlations, runs regressions, helps you choose a method, makes Word reports and reads
machine logs.

## 3. Load your data

- To practise, press **Use practice data** (credit card spending of 72 people).
- For your own file, press **Upload / Unggah** and pick a CSV or Excel file with one row per
  respondent and the column names in the first row.

The app shows what it read: each column, the kind of values (number, yes/no, text groups) and empty
cells. Check that it looks right.

## 4. Pick a method and fill in the boxes

The menu shows the methods of your modules, the most used first. Start with **Core: Analyse my data
(picks the method for you)**. Pick the outcome (Y) and the predictors (X) from the dropdowns. The
boxes only offer columns of the right kind, so you cannot pick a text column where a number is needed.

Press **Run**.

## 5. Read the result

You get the result explained in plain words: what was checked, the verdict, what it means and what to
do next, with a plot when one helps. Under it is the same analysis as code; copy it into your own
notebook when you are ready to learn code.

Press **Make a Word report**, then the download link, to get a thesis-ready report (method, APA
table, write-up, checks, plots).

## Try it yourself

With the practice data, pick **Core: Compare groups**, choose `card_spending` as the outcome and
`owns_home` as the groups, and press **Run**. Do home owners spend more on their cards?

Next: [recipes for the app](../how-to/no-code-app.md) · [machine logs](../how-to/machine-logs.md) ·
[Bahasa Indonesia](../id/aplikasi-tanpa-kode.md)
