# Test data

Small public datasets used to check plainmetrics against R and published results.
Each R script in `tests/reference/` prints the numbers the tests compare with.

| File | What it is | Source |
|---|---|---|
| `airpassengers.csv` | Monthly airline passengers, 1949-1960 | Box and Jenkins (1976), R `datasets::AirPassengers` |
| `dem2gbp.csv` | Deutschmark/pound daily returns | R `fGarch::dem2gbp` (Bollerslev and Ghysels, 1996) |
| `denmark.csv` | Danish money demand, quarterly | R `urca::denmark` (Johansen and Juselius, 1990) |
| `emplUK.csv` | UK firm employment panel | R `plm::EmplUK` (Arellano and Bond, 1991) |
| `fedfunds.csv` | US federal funds rate, quarterly | Stata 14 `mswitch` manual example |
| `grunfeld.csv` | Investment of 10 US firms, 1935-1954 | R `plm::Grunfeld` |
| `hospitals.csv` | 12 illustrative hospitals (inputs and outputs) | Made up for the DEA tests |
| `kmenta.csv` | Demand and supply of food | Kmenta (1986), R `systemfit::Kmenta` |
| `macro_growth.csv`, `macro_lgdp.csv` | US macro data (growth rates x 100; 100 x log real GDP) | statsmodels `macrodata` |
| `nile.csv` | Yearly Nile river flow | R `datasets::Nile` (Durbin and Koopman, 2012) |
| `puromycin.csv` | Enzyme reaction rates | R `datasets::Puromycin` |
| `sfa_sim.csv` | Simulated Cobb-Douglas frontier data (seed 2026) | Simulated for plainmetrics |
| `survival_trial.csv` | 300 simulated patients: follow-up time (whole months, so there are ties), event flag, age, sex, treatment arm, site | Simulated for plainmetrics |
| `did_panel.csv` | 60 simulated units over 10 years; 30 treated, starting in 2016 or 2018 | Simulated for plainmetrics |
| `gravity.csv` | Simulated trade between 20 countries over 3 years, with zeros | Simulated for plainmetrics |
| `lalonde.csv` | The job-training data of LaLonde (1986) as used by Dehejia & Wahba (1999) | Copied from R package MatchIt (`data(lalonde)`) |
| `columbus.csv`, `columbus_neighbours.csv` | Crime in 49 Columbus, Ohio neighbourhoods and their neighbour matrix | Anselin (1988), copied from R package spData (`columbus`, `col.gal.nb`) |

The R code that produced the reference numbers is in `tests/reference/survival_designs.R`. The time series, systems, efficiency and dynamic panel references are in the other scripts in that folder.
