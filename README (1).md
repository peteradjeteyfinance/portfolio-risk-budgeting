# Portfolio Construction and Risk Budgeting

## Why I built this project

I wanted to understand portfolio risk beyond simply measuring volatility. If an investor spreads their money across several asset classes, does that necessarily mean their risk is equally diversified? And does a portfolio that looks optimal using historical data still perform well when tested on returns that were not available when the weights were chosen?

Drawing on the CFA Level I Portfolio Management curriculum, I used Python to investigate these questions across seven ETFs, comparing four portfolio construction methods over 21 years of monthly data.

## Key findings

- **Capital allocation is not risk allocation.** In a conventional 60/40 SPY–IEF portfolio, equities accounted for 93.9% of portfolio risk. Even in the equal-weight portfolio, equities and REITs represented 57% of capital but contributed approximately 82% of risk.
- **Minimum variance reduced risk, but at a cost to return.** Out of sample, annualised volatility fell from 9.9% for equal weight to 5.7%, a reduction of approximately 42%. Annualised excess return also fell from 6.3% to 3.7%.
- **Maximum Sharpe delivered the strongest risk-adjusted performance.** Its out-of-sample Sharpe ratio of 1.09 exceeded the equal-weight benchmark's 0.64. However, its weights frequently concentrated in a small number of ETFs.
- **Diversification did not prevent substantial losses in 2022.** All four portfolios lost between 12.8% and 16.0% as stocks and bonds fell together. Even the minimum-variance portfolio lost 15.8%.

## Data and investment universe

I assumed a US investor measuring returns in US dollars, with no short-selling or leverage. I used monthly total returns rather than price returns to account for dividends and bond income.

| Asset class | ETF | CRSP PERMNO |
|---|---|---:|
| US large-cap equities | SPY | 84398 |
| International developed equities | EFA | 89129 |
| Emerging market equities | EEM | 89730 |
| US Treasuries (7–10 years) | IEF | 89469 |
| US investment-grade corporate bonds | LQD | 89467 |
| US real estate (REITs) | VNQ | 90350 |
| Gold | GLD | 90448 |

The data cover January 2005 to December 2025 (252 months). The starting date reflects the availability of the youngest ETFs, VNQ and GLD. I used CRSP monthly returns and the Fama-French one-month Treasury bill rate, accessed through WRDS. Cash serves as the risk-free benchmark rather than an eighth portfolio holding.

### Preparing the data

The raw CRSP download contained 1,817 observations, although seven ETFs over 252 months should produce only 1,764. Before removing anything, I checked the number of distinct months per ETF and whether repeated ETF-month observations contained conflicting returns.

After confirming that the 53 additional observations repeated the same monthly returns, I removed them and reshaped the data into a 252 × 7 return matrix. I then aligned the risk-free rate by month and calculated excess returns.

This mattered because duplicated observations would otherwise receive additional weight in the estimates used throughout the project.

## Portfolio construction

I started by examining each ETF individually, calculating its annualised average excess return, volatility and Sharpe ratio. I then estimated the correlation and covariance matrices to understand how the assets behaved together.

For example, SPY had a correlation of 0.86 with EFA, compared with −0.07 with IEF and 0.08 with GLD. This helped explain why holding more equity funds did not necessarily provide the same diversification benefit as holding different asset classes.

I constructed four portfolios, each fully invested and long-only:

| Strategy | Objective |
|---|---|
| Equal weight (EW) | Allocate 1/7 of capital to each ETF; provide a simple benchmark. |
| Minimum variance (MV) | Find the weights that minimise total portfolio variance. |
| Maximum Sharpe (MS) | Find the weights that maximise excess return per unit of volatility. |
| Risk parity (RP) | Find weights that make each ETF's contribution to portfolio risk as equal as possible. |

I used SciPy's `minimize` for the three optimised portfolios. Maximum Sharpe is implemented by minimising the negative Sharpe ratio, while risk parity minimises the standard deviation of the assets' percentage risk contributions.

### The efficient frontier

I calculated the minimum-volatility portfolio for 20 target annualised excess returns. The frontier illustrates how the lowest achievable volatility changes as the return target increases.

![Efficient frontier](efficient_frontier.png)

These calculations use the full 2005–2025 sample. They are useful for understanding the investment opportunity set in hindsight, but are not evidence of achievable historical investment performance.

### Where does the risk come from?

I decomposed portfolio variance using each asset's weight and its covariance with the overall portfolio:

`Risk contribution = w_i × (Σw)_i / (wᵀΣw)`

Here, `w` is the vector of portfolio weights and `Σ` is the covariance matrix. The contributions sum to 100%.

The equal-weight portfolio illustrates why this calculation matters. EEM and IEF each received approximately 14.3% of capital, yet contributed 23.3% and 1.8% of risk respectively. Under risk parity, their capital weights changed to approximately 7.3% and 35.9%, bringing their risk contributions close to 14.3% each.

## Testing the portfolios out of sample

A portfolio optimised using the entire dataset benefits from information an investor would not have known at the time. I therefore separated the estimation period from the performance measurement period.

At each of 64 quarterly rebalances, I estimated weights using the preceding 60 months of excess returns, then applied those weights to the next three months of realised total returns.

| Rebalance | Estimation window | Test period |
|---|---|---|
| January 2010 | Jan 2005 – Dec 2009 | Jan – Mar 2010 |
| April 2010 | Apr 2005 – Mar 2010 | Apr – Jun 2010 |
| October 2025 | Oct 2020 – Sep 2025 | Oct – Dec 2025 |

The window moves forward three months at a time. Each new decision uses only earlier returns to estimate the weights. This produces 192 monthly observations for each strategy over January 2010 to December 2025.

## Results

| Portfolio | Annualised excess return | Annualised volatility | Sharpe | Maximum drawdown | 2022 total return |
|---|---:|---:|---:|---:|---:|
| Maximum Sharpe | 8.1% | 7.4% | 1.09 | −19.8% | −12.8% |
| Risk parity | 5.1% | 7.3% | 0.70 | −19.4% | −14.8% |
| Minimum variance | 3.7% | 5.7% | 0.65 | −19.4% | −15.8% |
| Equal weight | 6.3% | 9.9% | 0.64 | −22.1% | −16.0% |

*Out-of-sample results, January 2010 – December 2025, before trading costs and taxes. Annualised excess returns are arithmetic monthly averages multiplied by 12; volatility is calculated from monthly excess returns. Drawdowns and 2022 returns use compounded total returns.*

### Interpreting the results

Maximum Sharpe performed best on a risk-adjusted basis, but I was interested in how it achieved that result. Its allocations changed substantially over time, with notable exposure to gold and Treasuries in 2010–2013, SPY and Treasuries in 2014–2022, and SPY and gold in 2023–2025. This illustrates its sensitivity to historical return estimates and the potential for concentration.

Minimum variance achieved the lowest volatility, as intended, but did not produce the highest Sharpe ratio. Risk parity distributed estimated risk more evenly without needing expected return estimates, although this did not guarantee better realised performance.

### The 2022 stock–bond sell-off

I examined 2022 separately because rising interest rates put pressure on both equities and bonds, challenging the diversification benefits observed over the full sample.

Maximum Sharpe held up best of the four strategies, losing 12.8%, compared with 16.0% for equal weight. Nevertheless, all four experienced substantial losses. Minimum variance's 15.8% decline was particularly instructive: low estimated volatility does not necessarily translate into protection during a specific market shock.

## Conclusion

The main lesson I took from this project is that portfolio construction depends on what the investor is trying to achieve. Minimising volatility, maximising risk-adjusted return and distributing risk evenly are different objectives, and they produce different allocations.

Although maximum Sharpe performed best in this backtest, I would not conclude that it is universally superior. Its concentration and reliance on historical return estimates need to be considered alongside its performance. The 2022 results also demonstrate why risk analysis should go beyond full-period volatility and correlation estimates.

## Limitations and further work

- The backtest excludes trading costs and taxes. More frequent or larger allocation changes could reduce realised performance.
- The code applies the same target weights to each monthly return within a quarter. This implicitly resets weights monthly rather than modelling weight drift between quarterly rebalances.
- The results depend on one 60-month estimation window, one selected ETF universe and one historical test period.
- The 2022 analysis is a historical stress-period comparison, not a forward-looking scenario model.
- The optimisations use historical means and covariances; estimation error and changes in market relationships can affect future results.

Further work would include modelling weight drift and turnover costs, testing alternative estimation windows and adding explicit checks for optimiser convergence.

## Reproducing the analysis

The underlying data are not included in this repository. Obtain the following files through WRDS, subject to applicable data access and redistribution terms:

| File | WRDS dataset | Required columns |
|---|---|---|
| `crsp_etf_monthly.csv` | CRSP Stock v2 Monthly Stock File | `PERMNO`, `MthCalDt`, `MthRet`, `HdrCUSIP` |
| `ff_rf_monthly.csv` | Fama-French 3 factors plus momentum, monthly | `dateff`, `rf` |

Install the Python dependencies:

```bash
pip install pandas numpy scipy matplotlib
```

Update the input and output paths in the script to match your local files, then run it:

```bash
python IR1.py
```

The script displays the efficient frontier and exports the monthly backtest returns to `backtest_returns.csv`.

## Tools and theoretical foundation

Python (pandas, NumPy, SciPy, matplotlib); WRDS (CRSP and Fama-French).

CFA Program Level I, Portfolio Management (2025): portfolio variance and diversification, efficient frontiers, Sharpe ratio and risk budgeting.
