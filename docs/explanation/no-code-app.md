# The no-code app in plain words

*Added in 0.5.0.*

**Why an app?** Many students meet statistics before they meet code. A menu that only offers what
fits their data lets them do a correct analysis on day one, and the code shown under every result
lets them move to code when they are ready.

**Why modules?** A management student needs reliability, SEM and PLS-SEM, not control charts or
kriging. Each field gets a module; Core (loading, describing, comparing groups, correlation,
regression, choosing a method, Word reports, logs) is always on. Many techniques are shared between
fields: a technique is written once, and each module gives it its own words and examples.

**How a screen is made.** Every method is described once as a *form*: its title, a one-line "use it
when", and its boxes. The app builds the screen from that description and calls the same tested
plainmetrics function you would call in code. That is why the app's numbers are the package's
numbers: there is no second implementation to drift apart.

**Why boxes only offer some columns.** `pm.check_data` sorts each column into numbers, yes/no, text
groups, dates or IDs. A box for an outcome that must be a number only lists number columns, so the
most common beginner mistake cannot happen. If a column is missing from a box, it holds the wrong
kind of values: fix the file.

**Safety.** An uploaded file is size-checked, saved under a cleaned name in a private temporary
folder and read only by `pm.load` or `pm.read_log`. Nothing a student types is run as code: model
syntax goes to plainmetrics' own parser, and formulas are built only from column names that pass a
strict name check. Every text shown is HTML-escaped. The feedback buttons are plain links to a Google
Form, and only Google Forms links are shown.

**What the app is not.** It is not a spreadsheet or a desktop program; data editing stays in Excel or
Google Sheets.
