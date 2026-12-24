# Risk and Dependence in a COVID-Era Equity Portfolio

Matteo Lagona, ME317 Statistical Methods in Risk Management, July 25, 2026

The original paper is in [paper/Lagona_Project.pdf](paper/Lagona_Project.pdf). [paper/paper.md](paper/paper.md) contains the same text in Markdown.

## Abstract

This paper analyses daily returns for ten S&P 500 stocks across six sectors over 2016–2023 spanning the COVID-19 crash and several other calm and turbulent periods. As risk measures we use the VaR, expected shortfall, and several copula methods. Individual returns depart sharply from normality: all ten stocks show excess kurtosis and the Jarque–Bera test rejects normality at the 1% level for every stock, a result that Mardia's test confirms jointly for the full return vector. A fixed buy-and-hold portfolio's loss distribution, estimated via historical simulation, a normal and a Student-t model, then backtested over a two year out-of-sample window, shows no single model is uniformly well calibrated. Normal alone passes coverage tests at the 95% level, and all three pass at 99%, though normal alone under-covers risk (more violations than expected, unlike the other two), so model adequacy depends on the confidence level examined rather than admitting a simple ranking. A four way copula comparison identifies the Student-t copula as the clear best fit, with symmetric tail dependence the tail-independent Gauss copula cannot capture. Evidence shows the portfolio's “diversified” holdings are prone to losing value together in extreme scenarios where VaR is usually computed but highly understated.

## Rolling Extension

The paper concludes that a longer or rolling backtest would sharpen its results. The notebook [notebooks/rolling_var_extension.ipynb](notebooks/rolling_var_extension.ipynb) does this on the same portfolio, while the paper is left as it was. We firstly reproduce the VaR and the violations of the paper in Python, and then estimate the risk again every day on the last 500 days with five models. Results are displayed in Table 1, next to the fixed thresholds of the paper.

| Model | 95%, 2022–2023 | 99%, 2022–2023 | 95%, 2017–2026 | 99%, 2017–2026 |
|---|---|---|---|---|
| Expected violations | 25.1 | 5.0 | 112.9 | 22.6 |
| Empirical (fixed, paper) | 36 (Fail) | 2 (Pass) | – | – |
| Normal (fixed, paper) | 22 (Pass) | 8 (Pass) | – | – |
| Student-t (fixed, paper) | 45 (Fail) | 3 (Pass) | – | – |
| Variance-Covariance | 23 (Pass) | 8 (Pass) | 107 (Pass) | 56 (Fail) |
| Variance-Covariance (EWMA) | 28 (Pass) | 5 (Pass) | 121 (Pass) | 54 (Fail) |
| Historical Simulation | 24 (Pass) | 5 (Pass) | 132 (Pass) | 38 (Fail) |
| Monte Carlo (normal) | 21 (Pass) | 8 (Pass) | 104 (Pass) | 57 (Fail) |
| Monte Carlo (Student-t) | 23 (Pass) | 6 (Pass) | 112 (Pass) | 49 (Fail) |

Table 1: Violations and result of the Kupiec test at the 5% level. The longer period goes from 28 Dec. 2017 to 21 Dec. 2026.

From the results in Table 1 we can see that the two failures of the paper at the 95% level disappear with the rolling estimation, so they were caused more by the fixed threshold than by the distribution. On the longer period all the models fail at 99%, and the violations are concentrated in the crises: the conditional coverage test rejects every model at both levels. Hence there is still no “best” model.

The notebook also examines the dependence. A model which ignores the correlations between the stocks has an average 99% VaR of 1.46% instead of 2.70% and 159 violations, which confirms the statement of the paper. The tail dependence alone increases the VaR by only 3%, and the violations go from 51 to 49. The Traffic Light, the stress periods, the Expected Shortfall and the risk of each stock are also included.

## Performance and Dashboard

The notebook [notebooks/performance_dashboard.ipynb](notebooks/performance_dashboard.ipynb) looks at the other side of the same portfolio, what was earned in exchange for the risk. We compare it with the S&P 500 including dividends, using the 13-week Treasury bill as the risk-free rate. The Sharpe and Sortino ratios use the arithmetic mean of the daily excess returns, while the annual return is geometric.

| Jan. 2016 – Dec. 2026 | Portfolio | S&P 500 |
|---|---|---|
| Annual return | 16.7% | 14.5% |
| Volatility | 18.0% | 17.9% |
| Sharpe ratio | 0.82 | 0.71 |
| Sortino ratio | 1.16 | 1.00 |
| Maximum drawdown | -34.6% | -33.8% |
| Historical VaR, 99% | 3.17% | 3.34% |
| Historical ES, 99% | 4.79% | 4.73% |

Table 2: Performance and risk of the portfolio and of the index.

The portfolio has better ratios, however the difference between the two Sharpe ratios is not significant (p-value of 0.310). The beta is 0.93 and the annual alpha is 2.75%, with a 95% interval from -0.75% to 6.26%. This should not be taken as evidence of skill, since the stocks were chosen knowing that they were still large companies years later. AAPL and MSFT alone give 80% of the alpha, and without AAPL it falls to 1.49%. With equal weights rebalanced every month it is instead 3.54%, so it comes from the choice of the stocks rather than from the weights moving towards the winners.

![Figure 1](results/figures/performance_overview.png)

Figure 1: Overview of the whole sample.

The contributions divide the VaR and the ES between the stocks and sum exactly to the total. With the current weights AAPL is 27% of the portfolio and 38% of the 99% ES. The defensive stocks (PG, KO and JNJ) have a larger share of the ES than of the normal VaR on the whole sample, 18% against 14%, which is in line with the tail dependence found in the paper.

The interactive version is the file [results/dashboard.html](results/dashboard.html). GitHub only shows its code, so it has to be downloaded and opened in a browser, no connection is needed. The period can be the whole sample, the windows of the paper, the periods of stress or a calendar year, and the level 95% or 99%. When a period is too short for a metric the page states it instead of showing a number.

## VaR, Expected Shortfall, and Fat Tails

The notebook [notebooks/var_and_expected_shortfall.ipynb](notebooks/var_and_expected_shortfall.ipynb) compares the two risk measures with each other and the normal with the fat tailed distributions. It adds a parametric Student-t in closed form, fitted every day on the last 500 days of the portfolio with the current weights, and two tests of the ES. The first is the $Z_2$ of Acerbi and Szekely (2014) with simulated p-values, which considers both the number and the size of the violations. The second is the one of McNeil and Frey (2000), which only looks at the size and uses a bootstrap. Results are displayed in Table 3 and in Figure 2.

| Model | 99% VaR | 97.5% ES | Violations, 99% | Loss over ES, 99% | $Z_2$, 99% |
|---|---|---|---|---|---|
| Variance-Covariance (normal) | 2.70% | 2.71% | 56 | +39.6% (p < 0.001) | -2.46 (p < 0.001) |
| Parametric (Student-t) | 3.17% | 3.55% | 45 | +0.5% (p = 0.443) | -1.00 (p = 0.002) |
| Historical Simulation | 3.30% | 3.50% | 38 | +8.2% (p = 0.099) | -0.82 (p < 0.001) |
| Monte Carlo (Student-t) | 3.01% | 3.17% | 49 | +17.2% (p = 0.001) | -1.54 (p < 0.001) |

Table 3: Normal and fat tailed models, 2017–2026. Average VaR and ES, violations against 22.6 expected, average distance of the losses from the ES on the violation days and $Z_2$, which is zero for a correct model.

At 99% the parametric Student-t and the Historical Simulation have violations of the size they predict, while the losses beyond the normal VaR are 39.6% above its ES. All four models are however rejected by $Z_2$ at the 95%, 97.5% and 99% levels, since the violations are too many. The estimation of the parameters alone does not explain it for the Student-t, so the most probable reason is the volatility clustering, which a better tail does not solve.

![Figure 2](results/figures/es_backtest.png)

Figure 2: Observed $Z_2$ and its 90% range if the model was correct.

Under a normal the 99% VaR and the 97.5% ES chosen by the Basel Committee are almost the same number (a ratio of 1.005). On this portfolio the average ratio is instead 1.059 for the Historical Simulation and 1.105 for the parametric Student-t. A fat tailed distribution does not have a higher VaR at every level: with the same variance and 5 degrees of freedom it is lower than the one of the normal until 97.1%, while for the ES this is true only until 88.0%. In a simulation with this distribution the Kupiec test at 97.5% finds the wrong normal model 6% of the times, and the residual test 99%.

The VaR is also not subadditive. For the ten stocks together it is never above the sum of the single ones in 2257 days, but for the pairs of stocks it is on 5.4% of the pair-days at 99%. No pair fails when the whole sample is used, so this comes mostly from the few observations in the tail of the window. For the ES it never happens.

## Repository Structure

```
├── paper/
│   ├── Lagona_Project.pdf
│   └── paper.md
├── src/
│   ├── analysis.R
│   └── var_engine/
├── output/
│   ├── figures/
│   └── tables/
├── notebooks/
│   ├── rolling_var_extension.ipynb
│   ├── performance_dashboard.ipynb
│   └── var_and_expected_shortfall.ipynb
├── configs/config.yaml
├── data/
│   ├── prices.csv
│   └── benchmark.csv
├── results/
│   ├── dashboard.html
│   ├── figures/
│   └── tables/
├── tests/
├── pytest.ini
└── requirements.txt
```

`src/analysis.R` is the code of Appendix A. Only the line breaks and the indentation were restored from the PDF. The results of the paper are in `output/`, while everything else in Python and the files in `results/` belong to the extension.

## How to Run

### Paper

The script requires R and the following packages:

```r
install.packages(c("quantmod", "xts", "zoo", "tseries", "moments", "MASS", "ggplot2", "gridExtra", "reshape2"))
```

Run it from the main folder:

```bash
Rscript src/analysis.R
```

It downloads the prices from Yahoo Finance and writes the figures and tables to `output/`. The files currently in `output/` come from a run in December 2026. They match the tables of the paper up to small differences in the last decimals of the test statistics and log-likelihoods, since Yahoo Finance revises its adjusted prices.

### Extension

The extension requires Python 3.10 or later. In VS Code open the folder of the repository, press `Ctrl+Shift+P`, choose "Python: Create Environment", then "Venv", and select `requirements.txt` when asked. Then open one of the notebooks, select the `.venv` kernel and press "Run All". Each one takes around one minute and reads the stored prices, so no download is needed.

The other commands are run in a new terminal of VS Code, where the environment is already active:

```bash
python -m pytest tests
```

The second notebook also writes the dashboard again. The same can be done without it:

```bash
cd src
python -m var_engine.dashboard
```

The third notebook reads the results of a simulation which checks the tests of the ES. It takes some minutes, so it is run on its own:

```bash
cd src
python -m var_engine.es_backtest
```

To download the prices and the benchmark again, which overwrites the files in `data/` and might change the results slightly:

```bash
cd src
python -m var_engine.data
```

The window, the levels, the stress periods and the settings of the tests can be changed in `configs/config.yaml`.
