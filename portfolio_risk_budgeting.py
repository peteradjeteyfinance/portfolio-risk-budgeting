#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IR1: Portfolio Construction and Risk Budgeting
==============================================

The question this project answers:
    If a US investor (measured in US dollars, using total returns) splits
    money across seven asset-class ETFs, which way of splitting it works best,
    where does the risk really come from, and which portfolio held up best in
    2022, when stocks and bonds fell together?

The story, in order (each stage feeds the next):
    0. Load the data              -> what we have to work with
    1. Clean it                   -> can we trust it?
    2. Each fund on its own       -> how much did it pay, how bumpy was it?
    3. How funds move together    -> correlation and covariance
    4. Four portfolios            -> equal weight, minimum variance,
                                     max Sharpe, risk parity
    5. Efficient frontier         -> the best return for each level of risk
    6. Risk contributions         -> where the risk comes from (60/40 example)
    7. Out-of-sample backtest     -> the fair test, with no hindsight
    8. Drawdowns and 2022         -> the worst falls, and the brief's final question

Data (WRDS, pulled 17 Dec 2026, Jan 2005 to Dec 2025, 252 months):
    crsp_etf_monthly.csv  CRSP monthly total returns for the 7 ETFs
    ff_rf_monthly.csv     Fama-French one-month T-bill rate (our "cash")

CRSP and Fama-French data come through a WRDS licence, so the CSV files are
NOT included in this repository. See README.md for how to rebuild them.

Author: Peter Adjetey
"""

import pandas as pd                       # tables with labels
import numpy as np                        # plain maths on numbers (square roots etc.)
from scipy.optimize import minimize       # the "blender" that searches for the best weights
import matplotlib.pyplot as plt           # charts

# Where the CSV files live. Put the three WRDS files in a folder called
# "data" next to this script, or change this line to point at them.
DATA_DIR = "data/"


raw = pd.read_csv(DATA_DIR + "crsp_etf_monthly.csv", dtype={"HdrCUSIP": str})

# We expected 252 months x 7 funds = 1,764 rows, but the file had 1,817.
# Counting rows per fund showed 53 extra rows, spread across 5 funds.
print("Rows per fund in the raw file:")
print(raw["PERMNO"].value_counts())

# Before deleting anything, check whether the extra rows are true copies.
# groupby = "sort the receipts into piles": one pile per fund AND month.
# Then, for each pile, count how many DIFFERENT returns it holds.
# If every pile shows 1, the duplicates agree, so deleting one is safe.
check = raw.groupby(["PERMNO", "MthCalDt"])["MthRet"].nunique()
print("Different returns per fund-month (all 1 means the duplicates are exact copies):")
print(check.value_counts())

# nunique skips blanks, so also confirm no returns are missing.
assert raw["MthRet"].isna().sum() == 0

# Keep one row per fund per month: same shop + same day = a photocopy, so bin it.
clean = raw.drop_duplicates(subset=["PERMNO", "MthCalDt"])
assert len(clean) == 1764          # safety alarm: stop if the row count is wrong

clean.to_csv(DATA_DIR + "crsp_etf_monthly_clean.csv", index=False)

# Reshape the long list into a grid: one row per month, one column per fund.
# We pivot on PERMNO (it never changes) rather than ticker (which can).
wide = clean.pivot(index="MthCalDt", columns="PERMNO", values="MthRet")

# Swap the PERMNO numbers for readable tickers.
wide = wide.rename(columns={84398: "SPY", 89129: "EFA", 89730: "EEM",
                            89469: "IEF", 89467: "LQD", 90350: "VNQ",
                            90448: "GLD"})

# The dates came in as text ("2005-04-29"). to_datetime translates them into
# real dates; to_period("M") rounds each to its month, so the 29th and the
# 30th of April both become "April 2005" and can be matched across files.
# (On an index we leave out ".dt"; on a column we need it.)
wide.index = pd.to_datetime(wide.index).to_period("M")

# Load the cash rate. Its dates are still an ordinary column, so there are two
# jobs: fix the dates, then move them over to become the row labels.
rf = pd.read_csv(DATA_DIR + "ff_rf_monthly.csv")
rf["dateff"] = pd.to_datetime(rf["dateff"]).dt.to_period("M")
rf = rf.set_index("dateff")

# Both tables must have exactly the same 252 months, in the same order,
# or a fund's return could be paired with the wrong month's cash rate.
assert wide.index.equals(rf.index)

# Excess return = what a fund earned above simply sitting in cash.
# axis=0 lines the cash column up against the months down the side, so each
# month's cash rate comes off all seven funds in that row.
excess = wide.sub(rf["rf"], axis=0)

# Hand check, the way you would at work:
# SPY Jan 2005 was -0.022421, cash was 0.0016, so excess should be -0.024021.



# STAGE 2: EACH FUND ON ITS OWN
# Question: how much did each fund pay, and how bumpy was the ride?
# Every portfolio later is built from exactly these two ingredients.


avg = excess.mean()          # typical monthly reward above cash
vol = excess.std()           # typical distance of a month from that average
sharpe = avg / vol           # reward per unit of bumpiness

# Put everything in yearly terms, the way the industry quotes it.
# Returns add up month after month (x12), but good and bad months partly
# cancel, so bumpiness grows more slowly (x square root of 12).
# Changed versions get NEW names, so running a line twice can't double-count.
avg_ann = avg * 12
vol_ann = vol * np.sqrt(12)
sharpe_ann = avg_ann / vol_ann

print("\nYearly Sharpe ratio of each fund on its own (2005-2025):")
print(sharpe_ann.sort_values(ascending=False).round(3))
# Result: SPY 0.65 and gold 0.62 lead; the other five sit around 0.28-0.33.
# Limit: one 21-year stretch, including a big gold rally.

# STAGE 3: HOW THE FUNDS MOVE TOGETHER
# Question: do these funds rise and fall at the same time?
# A portfolio isn't a pile of separate funds; what matters is how they mix.


corr = excess.corr()   # how in step two funds are, from -1 to +1
cov = excess.cov()     # how in step AND how big their swings are (what the optimiser needs)

# Covariance = correlation x volatility of A x volatility of B.
# The diagonal (a fund with itself) is its variance: volatility squared.
print("\nCorrelation grid:")
print(corr.round(2))
# Result: the four stock funds move together (0.60-0.86); Treasuries (IEF)
# and gold (GLD) are near zero against SPY, so they are the real diversifiers.


# STAGE 4: FOUR PORTFOLIOS (in-sample, so with hindsight)
# Question: if you had to split the money across these seven funds, how?
# 

# --- Recipe 1: equal weight 
# One seventh in each fund. It needs no estimates at all, so it's the baseline
# the clever recipes have to beat.
# pd.Series = one labelled column: the fund names down the side, a number by each.
w_eq = pd.Series(1/7, index=excess.columns)
assert abs(w_eq.sum() - 1) < 1e-9    # "close to 1": computers store 1/7 slightly rounded

# Portfolio return is a fruit salad: each fund's weight x its own average, added up.
ret_eq = (w_eq * avg_ann).sum()

# Portfolio risk is NOT the average of the seven volatilities, because funds
# don't all crash at once. "@" walks through every cell of the covariance grid,
# multiplies it by the two funds' weights, and adds the lot up (49 cells).
var_eq = w_eq @ cov @ w_eq           # monthly variance of the portfolio
vol_eq = np.sqrt(var_eq * 12)        # yearly volatility
sharpe_eq = ret_eq / vol_eq


# A function is a recipe card with a blank (w). The optimiser fills the blank
# with thousands of different weights and keeps the one that scores best.
def port_var(w):
    """Monthly variance of a portfolio with weights w (uses the full-period cov)."""
    return w @ cov @ w


# Rule 1 (bounds): each weight between 0 and 1, so no borrowing or betting against a fund.
bounds = [(0, 1)] * 7
# Rule 2 (constraint): weights add up to 1. The optimiser only understands
# rules written as "this must equal zero", so we write "total minus 1".
constraints = {"type": "eq", "fun": lambda w: w.sum() - 1}


# --- Recipe 2: minimum variance -------------------------------------------------
# The calmest possible mix. It ignores returns completely, because past returns
# are a poor guide, while risk and correlations are steadier.
# ftol is the stopping rule. Our variances are tiny (~0.0004), so the default
# rule stopped too early; 1e-12 makes it keep going to the real bottom.
res = minimize(port_var, w_eq, bounds=bounds, constraints=constraints,
               options={"ftol": 1e-12})
w_mv = pd.Series(res.x, index=excess.columns)   # res.x = the answer; put the names back on

ret_mv = (w_mv * avg_ann).sum()
vol_mv = np.sqrt(port_var(w_mv) * 12)
sharpe_mv = ret_mv / vol_mv
# Check: 100% IEF is an allowed mix with 6.52% volatility, so this must be lower.
# It is 5.79%. ("success = True" alone isn't proof: the first run failed this check.)


# --- Recipe 3: maximum Sharpe -----------------------------------------------------
# The most reward per unit of risk. The optimiser can only make numbers
# SMALLER, so we ask for the smallest NEGATIVE Sharpe (deepest hole = tallest hill).
def neg_sharpe(w):
    """Minus the yearly Sharpe ratio of weights w (full-period data)."""
    ret = (w * avg_ann).sum()
    vol = np.sqrt(port_var(w) * 12)
    return -ret / vol


res_ms = minimize(neg_sharpe, w_eq, bounds=bounds, constraints=constraints,
                  options={"ftol": 1e-12})
w_ms = pd.Series(res_ms.x, index=excess.columns)

ret_ms = (w_ms * avg_ann).sum()
vol_ms = np.sqrt(port_var(w_ms) * 12)
sharpe_ms = ret_ms / vol_ms
# Check: 100% SPY scores 0.65, so this must score at least that. It scores 0.87.
# Limit: it uses past average returns, the shakiest input (gold's big run).


# --- Recipe 4: risk parity ----------------------------------------------------------
# Equal weight splits the MONEY evenly; risk parity splits the RISK evenly.
# Like a band where the drummer drowns out the flute: turn the volume knobs
# until every player is heard equally.
def risk_contrib(w):
    """Each fund's share of total portfolio risk (shares add up to 1).
    cov @ w = how each fund moves with the whole portfolio;
    times the fund's own weight = slice size x how much it moves with the crowd."""
    return w * (cov @ w) / port_var(w)


def rp_spread(w):
    """How uneven the risk shares are. Perfect risk parity gives 0."""
    return risk_contrib(w).std()


res_rp = minimize(rp_spread, w_eq, bounds=bounds, constraints=constraints,
                  options={"ftol": 1e-12})
w_rp = pd.Series(res_rp.x, index=excess.columns)

ret_rp = (w_rp * avg_ann).sum()
vol_rp = np.sqrt(port_var(w_rp) * 12)
sharpe_rp = ret_rp / vol_rp
# Check: risk_contrib(w_rp) should show 0.143 (one seventh) for every fund. It does.

print("\nIn-sample scorecard (weights chosen with hindsight):")
print(pd.DataFrame({
    "Return": [ret_eq, ret_mv, ret_ms, ret_rp],
    "Vol": [vol_eq, vol_mv, vol_ms, vol_rp],
    "Sharpe": [sharpe_eq, sharpe_mv, sharpe_ms, sharpe_rp],
}, index=["Equal weight", "Min variance", "Max Sharpe", "Risk parity"]).round(3))


# 
# STAGE 5: THE EFFICIENT FRONTIER
# Question: for each level of risk, what's the best return you could have got?
# A portfolio well below the curve is wasting risk.
# Limit: built from past average returns, so it's a hindsight benchmark.
# 

# Targets run from the calmest mix's return (minimum variance) up to the
# best single fund's return (gold): no mix can beat its best fund without borrowing.
# linspace = evenly spaced numbers, like marking a ruler.
targets = np.linspace(ret_mv, avg_ann.max(), 20)

# The loop is a baker with 20 cake sizes: one recipe, run 20 times, writing
# down each answer. Each pass adds a third rule: return must equal this target.
frontier_vol = []                          # blank notepad for the 20 answers
for target in targets:
    cons_t = [{"type": "eq", "fun": lambda w: w.sum() - 1},
              {"type": "eq", "fun": lambda w: (w * avg_ann).sum() - target}]
    res_t = minimize(port_var, w_eq, bounds=bounds, constraints=cons_t,
                     options={"ftol": 1e-12})
    frontier_vol.append(np.sqrt(res_t.fun * 12))   # res_t.fun = the lowest variance found
# Checks: first point = minimum variance (5.79%); last point = gold alone (16.66%).

plt.plot(frontier_vol, targets, label="Efficient frontier")
plt.scatter(vol_eq, ret_eq, label="Equal weight")
plt.scatter(vol_mv, ret_mv, label="Minimum variance")
plt.scatter(vol_ms, ret_ms, label="Max Sharpe")
plt.scatter(vol_rp, ret_rp, label="Risk parity")
plt.scatter(vol_ann, avg_ann, color="grey", marker="x", label="Single funds")
plt.xlabel("Volatility (yearly)")
plt.ylabel("Return above cash (yearly)")
plt.title("Efficient frontier, 2005-2025 (in-sample)")
plt.legend()
plt.savefig("efficient_frontier.png", dpi=150, bbox_inches="tight")
plt.show()
# Result: minimum variance and max Sharpe sit on the curve (they were built by
# the optimiser); equal weight and risk parity sit inside it.


# 
# STAGE 6: WHERE THE RISK COMES FROM (the 60/40 example)
# Question: in the classic 60% stocks / 40% bonds mix, who causes the risk?
# 

# Start every fund at 0, then open two "drawers" by label.
w_6040 = pd.Series(0.0, index=excess.columns)
w_6040["SPY"] = 0.6
w_6040["IEF"] = 0.4

print("\nShare of risk in a 60/40 portfolio:")
print(risk_contrib(w_6040).sort_values(ascending=False).round(3))
# Result: SPY 93.9%, IEF 6.1%. Balanced by money, but a stock portfolio by risk.
# Why: SPY swings ~2.3x as much as IEF, so its variance is ~5x larger.
# Diversification depends on swing size AND correlation together.

# 
# STAGE 7: OUT-OF-SAMPLE BACKTEST
# Question: if you'd run each recipe in real time, knowing only the past,
# how would it have done? Everything above used all 21 years at once
# (look-ahead bias). This is the fair test.
# 

window = 60                                      # 5 years of history per decision
rebal = list(range(window, len(excess), 3))      # every quarter: 60, 63, ... (64 rebalances)
# The first rebalance (position 60) is January 2010, using Jan 2005 - Dec 2009.


# The functions above secretly use cov and avg_ann, built from ALL 21 years.
# In a 2010 rebalance that would be peeking at 2022. So these versions have
# NO data of their own: they use only what's handed in (c = covariance,
# mu = yearly average returns). Same recipe card, different ingredients.
def port_var_c(w, c):
    return w @ c @ w


def neg_sharpe_c(w, mu, c):
    return -(w * mu).sum() / np.sqrt(port_var_c(w, c) * 12)


def risk_contrib_c(w, c):
    return w * (c @ w) / port_var_c(w, c)


def rp_spread_c(w, c):
    return risk_contrib_c(w, c).std()


# One recipe card that builds all four portfolios from a single window.
# args = extra ingredients: the optimiser only fills in w, so args tells it
# "every time you try a w, also hand over these". The comma in (c,) matters.
def get_weights(past):
    """Weights for EW, MV, MS and RP, using only the window `past`."""
    c = past.cov()                 # monthly covariance, from the window only
    mu = past.mean() * 12          # yearly averages, from the window only
    w_ew = pd.Series(1/7, index=past.columns)
    mv = minimize(port_var_c, w_ew, args=(c,), bounds=bounds,
                  constraints=constraints, options={"ftol": 1e-12})
    ms = minimize(neg_sharpe_c, w_ew, args=(mu, c), bounds=bounds,
                  constraints=constraints, options={"ftol": 1e-12})
    rp = minimize(rp_spread_c, w_ew, args=(c,), bounds=bounds,
                  constraints=constraints, options={"ftol": 1e-12})
    # A dictionary pairs each name with its weights; DataFrame turns each pair into a column.
    return pd.DataFrame({"EW": w_ew, "MV": mv.x, "MS": ms.x, "RP": rp.x},
                        index=past.columns)


# The loop slides the window forward one quarter at a time.
# iloc picks rows by position: [a:b] = from a up to, but not including, b.
pieces = []
for i in rebal:
    past = excess.iloc[i - window:i]      # the 60 months before the rebalance
    future = wide.iloc[i:i + 3]           # the 3 months the weights are tested on
    # (3 months x 7 funds) @ (7 funds x 4 portfolios) = each portfolio's return each month.
    # Total returns (wide), so drawdowns and 2022 show real money lost.
    pieces.append(future @ get_weights(past))

bt = pd.concat(pieces)                    # stack 64 quarters: 192 months x 4 portfolios
assert bt.shape == (192, 4)
bt.to_csv(DATA_DIR + "backtest_returns.csv")   # slow to rebuild, so save it (keep the month labels)
# Assumption: weights reset at the start of each quarter and held fixed through it.
# No trading costs or taxes.

# Score it. Cash only comes off for Sharpe. dropna removes 2005-2009, which has no backtest.
bt_ex = bt.sub(rf["rf"], axis=0).dropna()
ann_ret = bt_ex.mean() * 12
ann_vol = bt_ex.std() * np.sqrt(12)
bt_sharpe = ann_ret / ann_vol
score = pd.DataFrame({"Return": ann_ret, "Vol": ann_vol, "Sharpe": bt_sharpe})

print("\nOut-of-sample scorecard, Jan 2010 - Dec 2025:")
print(score.round(3))
# Result: max Sharpe 1.09, risk parity 0.70, min variance 0.65, equal weight 0.64.
# Our prediction that max Sharpe would suffer was NOT supported on this test.

# A surprise should be checked before it's believed: what did max Sharpe hold?
ms_w = {}
for i in rebal:
    past = excess.iloc[i - window:i]
    ms_w[excess.index[i]] = get_weights(past)["MS"]
ms_w = pd.DataFrame(ms_w).T                # .T flips it so months run down the side

print("\nMax Sharpe weights each January:")
print(ms_w.iloc[::4].round(2))             # every 4th quarter = once a year
# Result: three phases. 2010-13 gold + Treasuries (caught gold's rally, mostly
# out before the 2013 crash); 2014-22 SPY + Treasuries; 2023-25 SPY + gold.
# A slow trend-follower, often in just two funds: it worked here, but it's fragile.

# STAGE 8: DRAWDOWNS AND 2022
# Question: what's the worst loss an investor would actually have lived through,
# and which portfolio held up best when stocks and bonds fell together?
# 

wealth = (1 + bt).cumprod()      # grow 1 dollar month by month, like compound interest
peak = wealth.cummax()           # the highest the pot has ever been so far
drawdown = wealth / peak - 1     # how far below that peak each month

print("\nMaximum drawdown (worst fall from a peak):")
print(drawdown.min().round(3))
print("Month of the worst point:")
print(drawdown.idxmin())         # idxmin gives the label (month), not the value
# Result: all four bottomed in Sep-Oct 2022. Minimum variance, the calmest
# month to month, fell almost as far as equal weight: volatility is the
# typical month, drawdown is the single worst stretch.

# .loc picks rows by label; compound the 12 months of 2022.
ret_2022 = (1 + bt.loc["2022"]).prod() - 1
print("\n2022 total return:")
print(ret_2022.round(3))
# Result: max Sharpe -12.8%, risk parity -14.8%, min variance -15.8%,
# equal weight -16.0%. Inflation pushed rates up, so bonds fell alongside
# stocks: the cushion every recipe relied on failed.
