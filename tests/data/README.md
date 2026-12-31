# Test data

| File | What it is | Source |
|---|---|---|
| `survival_trial.csv` | 300 simulated patients: follow-up time (whole months, so there are ties), event flag, age, sex, treatment arm, site | Simulated for plainmetrics |
| `did_panel.csv` | 60 simulated units over 10 years; 30 treated, starting in 2016 or 2018 | Simulated for plainmetrics |
| `gravity.csv` | Simulated trade between 20 countries over 3 years, with zeros | Simulated for plainmetrics |
| `lalonde.csv` | The job-training data of LaLonde (1986) as used by Dehejia & Wahba (1999) | Copied from R package MatchIt (`data(lalonde)`) |
| `columbus.csv`, `columbus_neighbours.csv` | Crime in 49 Columbus, Ohio neighbourhoods and their neighbour matrix | Anselin (1988), copied from R package spData (`columbus`, `col.gal.nb`) |

The R code that produced the reference numbers is in `tests/reference/survival_designs.R`.
