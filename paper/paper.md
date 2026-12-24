# Risk and Dependence in a COVID-Era Equity Portfolio

Matteo Lagona

ME317 — Statistical Methods in Risk Management

July 25, 2026

## Abstract

This paper analyses daily returns for ten S&P 500 stocks across six sectors over 2016–2023 spanning the COVID-19 crash and several other calm and turbulent periods. As risk measures we use the VaR, expected shortfall, and several copula methods. Individual returns depart sharply from normality: all ten stocks show excess kurtosis and the Jarque–Bera test rejects normality at the 1% level for every stock, a result that Mardia's test confirms jointly for the full return vector. A fixed buy-and-hold portfolio's loss distribution, estimated via historical simulation, a normal and a Student-t model, then backtested over a two year out-of-sample window, shows no single model is uniformly well calibrated. Normal alone passes coverage tests at the 95% level, and all three pass at 99%, though normal alone under-covers risk (more violations than expected, unlike the other two), so model adequacy depends on the confidence level examined rather than admitting a simple ranking. A four way copula comparison identifies the Student-t copula as the clear best fit, with symmetric tail dependence the tail-independent Gauss copula cannot capture. Evidence shows the portfolio's “diversified” holdings are prone to losing value together in extreme scenarios where VaR is usually computed but highly understated.

## 1 Introduction

When considering market risk, expected and common events do not represent the scope of interest, rather it is imperative to concentrate on models capable of managing rare and extreme outcomes. Understatements of risk are frequently caused by an inappropriate use of models assuming normal conditions which are generally never met. These can often lead to catastrophic consequences in fields such as banking, insurance and economic policy.

Given the need to study periods with high turbulence we focus on timelines including the COVID-19 (2020) and the start of the war in Ukraine (2022), while also not omitting more calmer periods around those two great spikes in volatility. These periods combined are a natural laboratory for modeling risk. We selected ten stocks from various industries to create a multi-sector portfolio. The extracted returns for the periods selected were tested for normality and the presence of extreme events. We then proceeded to calculate Value at Risk ($\mathrm{VaR}_\alpha$) and Expected Shortfall ($\mathrm{ES}_\alpha$) at 95% and 99% $\alpha$-levels in three different ways for comparison purposes. Firstly, empirically drawn from historical data, which represents a benchmark for later model testing. The second pair was calculated assuming the data follows a normal distribution and the third using a Student's t distribution.

Later, we analyse the cross-stock tail dependence using four different copulas: Gaussian, t, Gumbel and Clayton. While the Clayton and Gumbel are explicit, the Gaussian and the Student's t are implicit and come from the elliptical family of copulas. They don't have closed-form formulas, rather rely on integral representations and inverse cumulative distribution functions. These might show a different dependence of the stocks to each other. It is therefore important to compare the two families and investigate the results. Section 2 describes the data; section 3 – 5 present the analysis and section 6 concludes.

## 2 Data

We collected the adjusted close prices from Yahoo Finance via `quantmod::getSymbols()`. Using the adjusted close prices is considered standard practice when computing the returns of an asset as these account for corporate actions such as stock splits, dividends and rights issues which might compromise our results if disregarded. Following is a summary table of the data used in our analysis (Table 1). We work with the daily prices of ten stocks across six different sectors: Financials, Energy, Technology, Consumer Staples, Healthcare and Consumer Discretionary. The in-sample observations comprise 6 years ranging from the start of 2016 to the end of 2021, while the out-of-sample observations comprise 2 years ranging from the start of 2022 to the end of 2023. Particularly relevant events in these periods which have shown a sudden increase in the volatility index (VIX) are: Volmageddon in Feb. 2018, COVID-19 in Mar. 2020, Russian-Ukraine war in Feb. 2022. Calmer periods are also included both in the in-sample and out-of-sample observations to have a wider representation of the market and allow for different regimes to be modeled. There were no missing days found after aligning all series to the common NYSE/NASDAQ calendar. Finally we compute the log returns per stock and merge them into one aligned matrix $`\mathbf{X}_t = \ln S_t - \ln S_{t-1}`$, where $S_t$ are the daily returns at time t.

| Ticker | Sector | Frequency | InSample Obs | OutOfSample Obs |
|---|---|---|---|---|
| JPM | Financials | Daily | 1511 | 501 |
| GS | Financials | Daily | 1511 | 501 |
| XOM | Energy | Daily | 1511 | 501 |
| CVX | Energy | Daily | 1511 | 501 |
| AAPL | Technology | Daily | 1511 | 501 |
| MSFT | Technology | Daily | 1511 | 501 |
| PG | Consumer Staples | Daily | 1511 | 501 |
| KO | Consumer Staples | Daily | 1511 | 501 |
| JNJ | Healthcare | Daily | 1511 | 501 |
| DIS | Consumer Discretionary | Daily | 1511 | 501 |

Table 1: Stock universe, sectors, and sample windows.

## 3 Returns, Extreme Events, and (Non-)Normality

### 3.1 Price and return dynamics

Displayed in Figure 1 are the computed daily log returns for each stock in our portfolio. We can firstly observe the high volatility incidences from 2018 and 2020 in our in-sample window. While for 2018 the bursts of volatility are similar in magnitude across all sectors, the same cannot be stated for 2020. During the latter crisis we can observe all sectors suffering from a major decrease in company log returns, with most reaching the 0.1 mark. Logically, the ones which were less affected were consumer staples and healthcare, which especially in a virus-related crisis are the most needed and might even experience positive returns given the sudden increase in demand. Additionally, we can observe volatility clustering, a common factor in this type of timeseries. Volatility does in fact showcase autocorrelation which clusters extreme spikes together (Cont, R. 2001).

![Figure 1](../output/figures/fig1_returns.png)

Figure 1: Daily log-returns, 01/2016 – 12/2021.

### 3.2 Skewness, kurtosis, and the Jarque–Bera test

The log returns of every stock were tested for normality using the Jarque-Bera test: $JB = \frac{n}{6}\left[b^2 + \frac{(k-3)^2}{4}\right]$. Results are displayed in Table 2. The test measures the skewness ($b$) and kurtosis ($k$) of the sample and compares it to the null hypothesis of the distribution being normal ($b = 0$, $k = 3$). All of the stocks received a p-value of essentially 0, indicating irrefutable evidence of their non-normality. Additionally we can notice the display of leptokurtic behaviour and most of them have a negative skewness. The latter is expected because sudden market uncertainty causes investors to demand higher risk premiums, which instantly drives prices down. Furthermore, these initial price drops trigger automated stop-losses and margin calls that create a rapid chain reaction of panic selling.

| Stock | Skewness | Kurtosis | JB Statistic | p-value |
|---|---|---|---|---|
| JPM | -0.082 | 18.764 | 15647.097 | 0 |
| GS | -0.212 | 13.592 | 7075.034 | 0 |
| XOM | -0.141 | 11.661 | 4728.160 | 0 |
| CVX | -1.238 | 35.426 | 66582.390 | 0 |
| AAPL | -0.342 | 10.007 | 3120.851 | 0 |
| MSFT | -0.351 | 14.160 | 7872.840 | 0 |
| PG | 0.180 | 17.878 | 13943.863 | 0 |
| KO | -1.044 | 14.996 | 9334.754 | 0 |
| JNJ | -0.644 | 14.883 | 8995.086 | 0 |
| DIS | 0.448 | 16.894 | 12204.003 | 0 |

Table 2: Sample skewness $b$, kurtosis $k$, and Jarque–Bera test results per stock.

While we have already established the non-normality features of the stocks taken in analysis, it is important to note why the Jarque-Bera test yielded such significant results. By viewing the QQ-plots in Figure 2, the inverted-S shape is evident signaling the presence of heavy tails.

![Figure 2](../output/figures/fig2_qqplots.png)

Figure 2: QQ-plots of daily log-returns against a standard normal reference.

### 3.3 Joint normality: Mardia's test

Since we are analysing and trying to model the risk of a portfolio and not individual stocks it is necessary to test the (non-)normality in the multivariate case as well. To test the whole portfolio we perform Mardia's test. We compute the 10 (d=10) dimensional skewness and kurtosis and test them under the null hypothesis of multivariate normality.

$$b_d = \frac{1}{n^2}\sum_{i=1}^{n}\sum_{j=1}^{n}\left[(x_i-\bar{x})^T\Sigma^{-1}(x_j-\bar{x})\right]^3 \qquad k_d = \frac{1}{n}\sum_{i=1}^{n}\left[(x_i-\bar{x})^T\Sigma^{-1}(x_i-\bar{x})\right]^2$$

The results are as expected with both the multivariate skewness $b_{10}$ = 29.70 (p-value < 0.01, df=220) and the multivariate kurtosis $k_{10}$ = 394.26 (p-value < 0.01) showing non-normal behaviour.

## 4 Portfolio Risk: VaR, ES, and Backtesting

### 4.1 Portfolio construction and loss estimations

We construct a portfolio with a \$1000-per-stock buy-and-hold strategy and fixed share counts. Losses are not linearised but computed exactly from realised prices over the in-sample window: $L_{t+1} := -(V_{t+1} - V_t)$ where $V_t$ is the portfolio value at time t. Losses are measured as a percentage of portfolio value rather than in dollars, since the buy-and-hold position grew from \$10,000 to \$30,355 over the sample period, inflating dollar-loss volatility by a factor of 1.6 even though percentage volatility remained essentially unchanged (1.22% in-sample vs. 1.17% out-of-sample), so a fixed dollar threshold would misstate risk purely from portfolio growth, regardless of which distribution is assumed. As risk measures we chose $`\mathrm{VaR}_\alpha(X) = \inf\{x \in \mathbb{R} : P(X \le x) \ge \alpha\}`$ and $`\mathrm{ES}_\alpha(X) = E[X \mid X > \mathrm{VaR}_\alpha(X)]`$, where $X$ are the log losses, calculated at 95% and 99% alpha levels. We compute $\mathrm{VaR}_\alpha$ and $\mathrm{ES}_\alpha$ first empirically to have a baseline for comparison and then with MLE for a normal and a Student-t distribution. We do this via `optim()` in R with the exception of $\mathrm{ES}_\alpha$ for the t model that was obtained by simulation. Results for the three methods are shown in Table 3 and in Figure 3. As expected, the normal model underweights the tail relative to the empirical and the t at the 99% alpha level.

| Method | VaR(95%) | ES(95%) | VaR(99%) | ES(99%) |
|---|---|---|---|---|
| Empirical | 1.595 | 3.053 | 3.488 | 5.660 |
| Normal | 1.927 | 2.435 | 2.756 | 3.168 |
| Student-t | 1.450 | 2.826 | 3.300 | 5.959 |

Table 3: VaR and ES in-sample estimates at 95% and 99% .

![Figure 3](../output/figures/fig3_lossdist.png)

Figure 3: In-sample portfolio loss distribution and fitted models.

### 4.2 Backtesting

We now move onto the out-of-sample window in which we test our models at the 95% and 99% alpha levels. To record violations we use the violation indicator $I_{t+1}(\alpha)$ which operates daily in the window. $I_{t+1}(\alpha)$ records a violation ($I = 1$) if the loss exceeds the value at risk. To determine if the differences between the observed and expected violations are significant given our models, we perform the Kupiec proportion of failure test:

$$LR_{\mathrm{POF}} = 2\log\left(\left(\frac{\hat{p}}{1-\alpha}\right)^{I(\alpha)}\left(\frac{1-\hat{p}}{\alpha}\right)^{T-I(\alpha)}\right)$$

where $I(\alpha)$ is the total number of hits and $T$ is the number of observations.

We also test for independent violations assuring no presence of clusters. We do this by performing the Christoffersen Independence test: $LR_{\mathrm{IND}} = -2(\mathcal{L}_R - \mathcal{L}_U)$, where $\mathcal{L}_R$ and $\mathcal{L}_U$ are the log-likelihood values under the null and alternative hypothesis respectively.

| Method | α | VaR(%) | Obs.N | Exp.N | $LR_{POF}$ | $p_{POF}$ | $LR_{IND}$ | $p_{IND}$ | Result |
|---|---|---|---|---|---|---|---|---|---|
| Empirical | 0.95 | 1.595 | 36 | 25.1 | 4.464 | 0.035 | 0.78 | 0.378 | Fail |
| Normal | 0.95 | 1.927 | 22 | 25.1 | 0.407 | 0.524 | 0.944 | 0.331 | Pass |
| Student-t | 0.95 | 1.45 | 45 | 25.1 | 13.669 | 2e-04 | 0.001 | 0.978 | Fail |
| Empirical | 0.99 | 3.488 | 2 | 5 | 2.365 | 0.124 | 0.016 | 0.899 | Pass |
| Normal | 0.99 | 2.756 | 8 | 5 | 1.526 | 0.217 | 2.57 | 0.109 | Pass |
| Student-t | 0.99 | 3.3 | 3 | 5 | 0.951 | 0.329 | 0.036 | 0.849 | Pass |

Table 4: Backtesting results, out-of-sample window 2022–2023.

From the results in Table 4 we can see that the only two failures of the Kupiec test are at the 95% alpha level, the one who passes is the normal even though it should have a worse fit for the data. This happens because in the range 90-97% the normal distribution has more probability mass than the other two leptokurtic distributions which end up having a smaller 95% quantile. If we however look at the deeper tail, 99% alpha level, the normal has the worst directional miss (1.6× the expectation) but still passes due to the low power of the Kupiec test given only 5 expected violations. Given a bigger sample we would expect to observe the standard theoretical result. These results indicate there is no “best” model for all cases, but rather the choice may depend on the level at which a risk manager is focused on their study.

## 5 Dependence and Copulas

### 5.1 Setup and fitting

As we saw in the backtesting results table, the Student-t model despite being the “better” and fat tailed one, still failed at the 95% level and we also did not get extraordinary results even for when the models passed the Kupiec test, suggesting shape might not be the central issue here. The $\mathrm{VaR}_\alpha$ backtest treated the portfolio as an individual timeseries even though it is composed of several assets that most certainly have interdependency. At this point it is worth checking whether dependence looks different within a sector than across sectors. For JPM–GS (both Financials), the Pearson correlation is 0.852 and Kendall's tau is 0.631; for JPM–AAPL (Financials vs. Technology), the corresponding figures are 0.433 and 0.233. Logically, cross-sector correlation is lower than within-sector. We would expect similar results to be obtained when comparing the other stocks' within- and cross-sector correlation. This is what a copula with nonzero tail dependence would produce, hence we fit four different copulas to analyse the assets' dependence structure. We get the Gauss t copulas from the general implicit copula density formulas and the Gumbel and Clayton from numerically differentiating their bivariate CDFs. All four are fitted by MLE as a single parameter maximising the summed log-likelihood over all stock pairs.

| Copula | Parameters | LogLik | NumPar |
|---|---|---|---|
| Gauss | ρ=0.407 | 6081.516 | 1 |
| t | ρ=0.389, df=3.11 | 8392.623 | 2 |
| Gumbel | θ=1.342 | 6289.954 | 1 |
| Clayton | θ=0.626 | 6350.156 | 1 |

Table 5: Fitted copulas: parameters, composite log-likelihood, and parameter count.

### 5.2 Tail dependence

The results of the fitted copulas are presented in Table 5. By highest log-likelihood we find the Student-t copula to be the best fit. Starting from the Gauss copula it has a hard time representing extreme movements related to each other, given its zero tail dependence. Gumbel and Clayton have a mirrored issue, the first has only upper tail dependence, while the second has only lower tail dependence. Both are slightly better than the Gauss because they asymmetrically can represent some tail dependency, but still fall short compared to the t which has the symmetric ability to detect both direction of tail dependency. We can estimate the upper ($\lambda_u$) and lower ($\lambda_l$) tail bounds for the t via the Cholesky plus normal variance mixture simulation, which result in $\lambda_u$ = 0.267 and $\lambda_l$ = 0.268. Figure 4 confirms what described above for JPM and GS, similar results are to be expected for the rest of the stock pairs, although given the dimension reduction to one parameter the fitted copula cannot capture the difference between within- and across-sectors correlation.

### 5.3 Why this matters for portfolio risk

By analysing the dependence structure of the assets we have found there to be dependency in the tails, meaning even a diversified portfolio can still suffer from events that cause great simultaneous losses between the stocks. So the portfolio's true downside risk is widely understated by any model which does not take into account the dependence structure, just like the univariate t modeled in section 4.

![Figure 4](../output/figures/fig4_copulas.png)

Figure 4: Fitted copula densities (JPM-GS)

## 6 Discussion and Conclusion

Taken together, these results form a coherent picture of model risk: individual returns and their joint dependence structure are both fat tailed, a fixed threshold normal VaR model is not reliably well calibrated even after accounting for the distribution's shape and symmetric tail dependence means the portfolio's holdings are prone to losing value together in extreme scenarios. For a risk manager, the practical takeaway is not to simply choose a one-size-fits-all model, which indeed we were unable to find, but rather understanding the $\mathrm{VaR}_\alpha$ level of interest and the dependence structure characterising the aggregate underlying. A more defensible choice might be a Student-t or historical simulation, precisely because both are grounded in the data's actual heavy tailed and tail dependent shape. Further studies might find useful to go past bivariate copulas and analyse d dimensional ones to map out the tail dependence more accurately. Additionally, two-year out-of-sample window is still a single historical realisation rather than repeated trials and a longer or rolling backtest would sharpen these conclusions.

## References

[1] McNeil, A. J., Frey, R., & Embrechts, P. (2015). Quantitative Risk Management: Concepts, Techniques, Tools. Princeton University Press.

[2] Kupiec, P. (1995). Techniques for verifying the accuracy of risk management models. Journal of Derivatives.

[3] Christoffersen, P. (1998). Evaluating interval forecasts. International Economic Review.

[4] Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). Coherent measures of risk. Mathematical Finance.

[5] Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. Quantitative Finance.

## A R Code

See [src/analysis.R](../src/analysis.R).

## B LLMs Use

This research employed Claude as an assistive tool for two specific purposes:

- Paper Organization: Claude was used to develop and refine the logical structure and organization of this paper, including section ordering and subsection hierarchy.
- R Code Syntax: Claude assisted in generating R code syntax for statistical analysis and data visualization.

Anthropic (2026) Claude (Model Sonnet 5 high). Available at: https://claude.ai
