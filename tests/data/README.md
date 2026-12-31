# Test data

Small public datasets used to check plainmetrics against R and published results.
Each R script in `tests/reference/` prints the numbers the tests compare with.

| File | Source |
|---|---|
| airpassengers.csv | Box and Jenkins (1976) airline passengers, R `datasets::AirPassengers` |
| dem2gbp.csv | Deutschmark/pound daily returns, R `fGarch::dem2gbp` (Bollerslev and Ghysels, 1996) |
| denmark.csv | Danish money demand, R `urca::denmark` (Johansen and Juselius, 1990) |
| emplUK.csv | UK firm employment, R `plm::EmplUK` (Arellano and Bond, 1991) |
| fedfunds.csv | US federal funds rate, Stata 14 `mswitch` manual example |
| grunfeld.csv | Grunfeld investment data, R `plm::Grunfeld` |
| hospitals.csv | 12 illustrative hospitals (made up for the DEA tests) |
| kmenta.csv | Kmenta (1986) demand and supply, R `systemfit::Kmenta` |
| macro_growth.csv, macro_lgdp.csv | US macro data, statsmodels `macrodata` (growth rates x 100; 100 x log real GDP) |
| nile.csv | Nile river flow, R `datasets::Nile` (Durbin and Koopman, 2012) |
| puromycin.csv | Puromycin enzyme reaction rates, R `datasets::Puromycin` |
| sfa_sim.csv | Simulated Cobb-Douglas frontier data (seed 2026) |
