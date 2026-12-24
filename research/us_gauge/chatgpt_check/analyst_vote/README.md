# Review of KAIROS-Analyst-Vote-Ex-October-Audit-2026-12-24 (done 24 Dec 2026)

Base = G21 exit + new sizing + simple sector switch. New = one extra rank: analyst target 10 sessions before month end, divided by the sector index close at month end.
Own code. Targets are ChatGPT's stored Bloomberg pulls. Sector index closes are from my market_store. Data to 15 Dec 2026. The live job does not use this.

**Answer.** The numbers are right. The gain is small and not proven. Leave the vote out of the main paper test.

| Net Sharpe | since 1999 | to 2019 | since 2020 | since 2021 | no 2020 |
|---|---|---|---|---|---|
| No vote | 1.016 | 0.804 | 1.624 | 1.645 | 0.974 |
| Vote D10 | 1.045 | 0.828 | 1.665 | 1.700 | 1.005 |
| Vote D10, no Oct 2023 vote | 1.043 | 0.828 | 1.660 | 1.693 | 1.003 |
| **Reversed** vote (least upside) | 1.023 | **0.848** | 1.528 | 1.539 | 0.988 |
| Vote counted 1.5 times | 1.046 | 0.842 | 1.627 | 1.648 | 1.006 |
| Vote counted 2 times | 1.023 | 0.815 | 1.613 | 1.628 | 0.982 |
| Median of 500 random votes | 1.013 | 0.822 | 1.563 | 1.567 | 0.974 |

- Growth per year: 9.81% to 10.05% since 1999, 16.40% to 16.81% since 2020. Worst fall: -13.38% to -13.48%.
- For the vote: D1 to D5 also beat no vote. It holds with 20 bp, one day late, and both. 1.6% of the random votes did as well since 1999, 0.2% since 2020.
- Against: up to 2019 the reversed vote did better than the real vote, and 91% of random votes beat no vote. So the data before 2020 gives no support to the analysts.
- Against: 45 reviews changed, only 8 since 2020. February 2021 (XLV to XLF) is about half of the Sharpe gain since 2020.
- Against: the gain since 2020 is almost gone or negative if the vote counts 1.5 to 3 times.
- Sharpe gain: +0.029 since 1999, 95% range 0.001 to 0.061 (63-day blocks). This ignores the search. ChatGPT tried several other indicators, 14 target dates and averages on the same history.
- The October 2023 treatment is fair. It lowers the gain a little.
- Not known: if the old Bloomberg targets are the values that people could see on that date.

Run: `KAIROS_PKG=<unzipped exit package>`; `main.py`, `random_votes.py` (about 30 s, 6 processes).
