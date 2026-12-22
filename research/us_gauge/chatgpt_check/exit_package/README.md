# Review of KAIROS-Exit-Independent-Check-2026-12-22 (done 22 Dec 2026)

Data: the package files only, to 15 Dec 2026. Code: my own engine, not `reference/`. Research only. The live job does not use this.
I had read the reference code before I wrote this version. I had also tested the 21-day exit before, so this is not a blind test.

**Answer.** Without 2020, I put forward **G21**, for a paper test only. It is ahead of C and D, but it is not proven.

## Match
- C, D and G21: signals equal, switch days equal. Equity target differs on 36 days, 22 Dec 1998 to 12 Feb 1999 (start position only).
- My Sharpe is within 0.003 of the reference. The timing inputs equal my own store to 13 Nov 2026.
- Cut-data test at 4 dates: 0 days change. No use of later rows. This does not prove that the earnings data was published on those dates.

## Net Sharpe (10 bp)
| | since 1999 | to 2019 | no 2020 | since 2021 | worst fall since 1999 / 2021 |
|---|---|---|---|---|---|
| C | 0.891 | 0.739 | 0.872 | 1.412 | -13.4% / -6.2% |
| D | 0.969 | 0.761 | 0.924 | 1.577 | -13.4% / -5.6% |
| G21 | 1.016 | 0.804 | 0.974 | 1.645 | -13.4% / -5.6% |
| C, SPY only | 0.742 | 0.644 | 0.703 | 0.921 | -14.6% / -7.7% |
| G21, SPY only | 0.848 | 0.738 | 0.798 | 1.014 | -14.6% / -7.7% |

- 756 windows with no 2020 date, G21 vs C: Sharpe 453 wins, 108 losses, 190 ties, 5 undefined. Fall 215 / 51 / 490.
- The windows overlap. The real count is 20 changed periods: 13 helped, 7 hurt.
- Gain G21-C without 2020: +0.10, 95% range -0.01 to +0.22 (63-day blocks, 20,000 draws). It ignores the rule search.
- 20 bp, one day later, and both: G21 stays ahead of C and D.

## What can change the answer
1. **D instead of G21:** undo the two best G21 decisions (Oct-Nov 2007, Oct 2024-Jan 2025) and G21 is 0.917 without 2020. D is 0.924. C is 0.872.
2. **Late earnings data:** with both feeds 1, 2 or 5 sessions late, G21 stays ahead of C without 2020. At 10 and 21 sessions late it is not (0.753 vs 0.798; 0.751 vs 0.756). The true release dates matter.
3. If only the worst fall counts, G21 and D are equal.

## The sector rule without a forecast
The old forecast is gone. My "no" of the morning was about that forecast. This rule is better behaved.
- G21 with SPY only: 0.848 since 1999, 1.014 since 2021. With sectors: 1.016 and 1.645.
- 27 other settings of the same rule (market test, recovery, minimum, number of sectors): all beat SPY only in both periods (lowest 0.894 and 1.230).
- 200 switches with shifted dates: none beat the real one. 126 fixed baskets of 5: 2% beat it since 1999, none since 2021.
- Weak points: gain to 2019 only +0.07 (95% range -0.08 to +0.22). Sectors lost about 16 log points in 2013-2019. 2026 alone gave 12.4 of about 23 log points.
- The recovery block adds 0.31 since 2021, from about 9 blocked months. Treat it as the least certain part.

## Run
`KAIROS_PKG=<unzipped package folder>`; run `rebuild.py` and `reference_run.py` first, then the others.
