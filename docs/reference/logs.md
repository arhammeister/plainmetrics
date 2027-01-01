# Reference: logs, exports, describe and correlation

*Added in 0.5.0.*

## `pm.read_log(source, recipe=None, *, name=None, show=True, **settings) -> LogData`

`source`: a file (`.csv .tsv .txt .log .dat .json .jsonl .ndjson .xlsx .xlsm .xls .pdf .zip`),
bytes (with `name`), or a DataFrame. `recipe`: a `Recipe`, a dict or a recipe file. `settings`: any
`Recipe` setting for this read. Raises `LogProblem` (a `DataProblem`) with the fix.

Limits (module constants in `plainmetrics.logs`): `MAX_LOG_MB` = 100, `MAX_ROWS` = 2,000,000,
`MAX_ZIP_MEMBERS` = 2,000, `MAX_UNZIPPED_MB` = 300, `MAX_ZIP_RATIO` = 200, `MAX_PDF_PAGES` = 50,
`MAX_JSON_DEPTH` = 40. Web addresses are refused.

## `LogData`

| Member | |
|---|---|
| `table` | Neat table: `time`, `source`, `status`, then readings |
| `tidy` | Long form: `time, source, variable, value, unit, status` |
| `units`, `numbers`, `recipe`, `meta`, `bad_lines`, `format` | What was found |
| `check() -> LogCheck` | "What I read": columns, time range, notes, findings (`.ok`) |
| `confirm()` | Needed before the analyses below |
| `downtime(stop=None) -> Downtime` | `.table` (running/stopped hours, stops, availability, MTBF, MTTR per machine), `.periods` |
| `events()` | Code, count, percent, cumulative percent |
| `trends(alpha=0.05)` | Per reading: n, trend, Kendall S, p-value, odd values |
| `durations(start, end, *, by=None)` | Minutes from each start event to the next end event |
| `suggest() -> LogAdvice`, `summary(stop=None) -> LogSummary` | What to do next, everything in one printout |
| `save_recipe(path)`, `save_word(path, *, language=None)` | Recipe (JSON/YAML) and one-page Word report |

## `Recipe`

`name, format, delimiter, skip_rows, header, widths, comment, decimal, sheet, time, time_format,
day_first, epoch, timezone, source, status, units, limits, stop_states, run_states`;
`Recipe.from_dict`, `Recipe.load(path)`, `.save(path)`, `.to_dict()`, `.validate()`.

## Exports

- `pm.read_whatsapp(source, *, name=None, day_first=None)` -> `time, sender, message`
- `pm.whatsapp_readings(chat)` -> `time, source, variable, value, unit` from `name: number unit`
- `pm.read_google_form(source, *, show=True)` -> answers; `attrs["questions"]` maps tidy names to questions

## `pm.describe(data, columns=None) -> Descriptives`

`.table`: n, empty, mean, sd (n - 1), median, min, max, skewness, kurtosis (bias-corrected, as Excel
`SKEW`/`KURT`, SPSS, SAS); `.text_table`: n, empty, groups, most_common, count.

## `pm.correlation(data, columns=None, *, method="pearson", alpha=0.05) -> Correlation`

`.r`, `.p`, `.n` matrices and `.pairs` (a, b, r, p, n, ci_low, ci_high), strongest first. Pearson
intervals use Fisher's z as R `cor.test`.
