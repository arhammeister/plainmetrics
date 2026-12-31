# Machine logs in plain words

*Added in 0.5.0.*

A machine log is a diary: every few seconds or minutes the machine writes the time, its state and
some readings. Each brand writes it differently: commas or semicolons, a decimal comma, lines of text
above the header, the date and the time in two columns, Unix seconds, time zones. `pm.read_log`
finds these by itself and writes down what it found as a **recipe**, so the next log of the same
machine is read the same way.

**How the pieces are found.** The separator is the one that splits most lines into the same number of
fields; lines above the first such line are skipped (and kept as notes when they look like
`Machine: Packing line 2`). The header is the first row with fewer numbers than the row below. A time
column has a time-like name or values that look like dates; two columns "date" and "time" are joined.
Dates such as 03/04 are read as day/month unless a day above 12 says otherwise, and the check says so.
Units come from brackets in the names (`Temp [°C]`). The status column has a name such as status,
state, alarm or code and few distinct values.

**Why you must confirm.** A wrong guess (a month read as a day) would quietly spoil every number
after it. So the analyses wait until you have looked at "What I read" and called `log.confirm()`.

**What is flagged.** Lines that do not fit the columns, rows without a readable time, text in a number
column, exact duplicate rows, time going backwards, repeated time stamps, gaps longer than three times
the usual step, and impossible values (a percentage above 100, a temperature below absolute zero, a
negative speed, or limits you set in the recipe).

**Downtime.** Each row lasts until the next row of the same machine. Rows whose status means
"stopped" count as stopped time. Availability = running / (running + stopped). MTBF = running time /
number of stops; MTTR = stopped time / number of stop periods; so availability = MTBF / (MTBF + MTTR)
(Ebeling, *An Introduction to Reliability and Maintainability Engineering*). These are summaries of
the log; for failure patterns fit a life distribution to the running periods.

**Trends and odd values.** The Mann-Kendall test asks whether a reading tends to rise or fall over
time without assuming a straight line. Odd values have a modified z-score above 3.5 (Iglewicz and
Hoaglin), which, unlike the mean and SD, is not pulled by the odd values themselves.

**Safety.** A log can come from anywhere, so it is treated as untrusted: only local files, size and
row limits, zip files opened in memory with limits on size and compression ratio, JSON nesting capped,
recipes read with a safe loader, and nothing in a file ever run as code.
