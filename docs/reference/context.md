# Reference: study context

## `context(field="general", theme="", *, outcome=None, predictors=None, controls=None, mediators=None, moderators=None, data_type=None)`

Returns a `Context`. Each variable can have one role; the outcome cannot have another role.

| Field | Also accepted | Correlation benchmarks (small, medium, large) | Extra advice |
|---|---|---|---|
| `general` | umum, statistics | 0.10, 0.30, 0.50 (Cohen, 1988) | |
| `management` | manajemen, business, HRM, MSDM, strategy, operations, information systems | 0.10, 0.20, 0.30 (Gignac & Szodorai, 2016); median 0.16 (Bosco et al., 2015) | common method bias, reliability |
| `marketing` | pemasaran, consumer behavior, tourism | 0.10, 0.20, 0.30 | common method bias, reliability |
| `psychology` | psikologi | 0.10, 0.20, 0.30 | common method bias, reliability |
| `education` | pendidikan | 0.10, 0.30, 0.50; d: below 0.05, 0.05-0.20, 0.20+ (Kraft, 2020) | grouped students: cluster-robust SEs or multilevel |
| `economics` | ekonomi, econometrics | 0.10, 0.30, 0.50 | economic significance in the variables' units (McCloskey & Ziliak, 1996) |
| `finance` | keuangan, accounting, akuntansi, banking | 0.10, 0.30, 0.50 | economic significance |
| `health` | kesehatan, public health, medicine, nursing | 0.10, 0.30, 0.50 | clinical significance |

Interactions use 0.005, 0.01 and 0.025 for f2 in every field (Kenny, 2018).

`data_type` is one of `"survey"`, `"experiment"`, `"panel"`, `"time_series"`, `"cross_section"`; the
common-method-bias note appears only for survey data (or when no type is given) in survey-based fields.

## `Context`

| Member | What it gives |
|---|---|
| `field`, `theme`, `outcome`, `predictors`, `controls`, `mediators`, `moderators`, `data_type` | What you gave. |
| `benchmark(kind)` | `{"small", "medium", "large", "source"}` for `"r"`, `"f2"`, `"interaction_f2"` or `"d"`. |
| `size_of(value, kind="r")` | `("medium", "sedang")` and so on. |
| `role_of(name)` | `"outcome"`, `"predictor"`, `"control"`, `"mediator"`, `"moderator"` or `None`. |
| `describe(language=None)` | One paragraph on what will be adapted. |
| `findings_for_model(model)` | The context findings `explain()` adds. |

## Where it is used

| Function | What changes |
|---|---|
| `explain(model, context=ctx)` | Adds effect sizes (partial r = t / sqrt(t^2 + df), f2 = t^2 / df) judged in your field, and role checks: outcome mismatch, mediator entered as a predictor, moderator without a product term, controls not to be interpreted (Westreich & Greenland, 2013), common method bias for survey fields (Podsakoff et al., 2003), grouped students in education. |
| `advise(model, context=ctx)` | Adds a "Next analyses for your study" decision with code; marks overlap among controls as needing no action (Allison, 2012). |
| `process(..., context=ctx)` and the shortcuts | Interaction effect sizes use the field's benchmarks. |
