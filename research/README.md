# Integer-aware adaptive intervals for sparse ride-hailing demand

## Gap
Operators need a range for next-hour demand, not just one number. The closest prior work,
CONTINA [1], adapts such ranges online, but states that regions with "average bike or taxi
usage below 2 were deleted", and lists sparse regions as future work. In the 2014 Uber data
that rule would remove 181 of 263 taxi zones; in 2015, 124.

The searches behind this were targeted, not systematic. Before submitting anywhere, do a full
review, especially of conformal prediction for count/discrete data, and read the STRAC
manuscript (NYC ride-hailing + conformal; listed on IEEE DataPort, 10.21227/j8pa-7m62, as under
review), which could not be read in full.

## Finding
Demand is a whole number. In a quiet zone {0} alone can cover more than the 90% target. Adaptive
conformal methods read that as "too wide", keep shrinking, and start issuing **empty** intervals.
At its published learning rate, 7-24% of CONTINA's quiet-zone misses on the confirmatory months
were empty intervals.

## Method
*Integer-aware feedback*, a small change usable with any adaptive conformal method:
1. replace an empty interval with the single most plausible count;
2. do not shrink further while an interval that covers is already a single value.

For ACI this keeps, in every zone and for any demand process,
`miss rate <= alpha + (alpha_1 + gamma) / (gamma T)`. Proof and its one idealisation are in
[conformal.py](conformal.py).

## Results
Change in normalised Winkler score in quiet zones (training mean < 2/hour). Negative is better;
brackets are 95% block-bootstrap intervals. These two months were not scored until the method
was fixed ([PROTOCOL.md](PROTOCOL.md)).

| Method | Jul 2014, LightGBM | Jul 2014, GraphNet | Mar 2015, LightGBM | Mar 2015, GraphNet |
|---|---|---|---|---|
| ACI (primary) | -5.6% [-7.3, -4.3] | -9.2% [-10.8, -7.8] | -0.3% [-0.5, -0.2] | -1.0% [-1.5, -0.7] |
| CONTINA, tuned | -5.0% [-6.6, -3.7] | -8.3% [-9.7, -7.0] | -0.8% [-1.1, -0.6] | -0.9% [-1.3, -0.6] |
| CONTINA, published rate | -5.5% [-6.9, -4.2] | -6.5% [-7.2, -5.6] | -0.9% [-1.2, -0.6] | -1.2% [-1.7, -0.9] |
| Per-zone tracker | -1.7% [-2.9, -0.8] | -1.6% [-2.3, -1.0] | -0.6% [-1.0, -0.3] | -0.8% [-1.0, -0.6] |

Busy zones change by -0.3% to +0.7%. Replacing empty intervals without step 2 does not help, so
the gain comes from the feedback rule. Empty intervals are scored in the way most favourable to
the original methods.

## What did not work
- **Pooling over the zone map** (`spact`), the original idea: 0.8% to 13.2% worse in quiet zones
  than the same tracker without pooling, and a shuffled map did about as well as the real one.
- **Very fast learning rates**: with CONTINA at rate 0.05 the fix is 0.9% to 5.9% worse.

## Limitations
- One city and one operator, 2014-15. The gain is large in one confirmatory month, small in the other.
- The fix was found after the first idea failed. The confirmatory months were unscored, but come
  from the same two datasets.
- CONTINA was reimplemented from the paper, with pickups only (the original averages pickups and
  drop-offs), and tested on two compact forecasters, not the paper's four networks.
- No zero-inflated count model ([3]) was compared. One random seed per model.
- Intervals are one-sided valid: quiet zones cover more than 90%, unavoidable for counts.

## Reproduce
Put `uber-raw-data-{apr..sep}14.csv` and `uber-raw-data-janjune-15.csv.zip`
([FiveThirtyEight](https://github.com/fivethirtyeight/uber-tlc-foil-response)) and
[taxi_zones.zip](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip) in `data/raw`.
Step 1 is optional: the hourly panels are included.

    python -m research.data --raw data/raw   # 1. raw trips -> hourly zone panels
    python -m research.run                   # 2. stage 1 (pooling)
    python -m research.confirm               # 3. stage 2 (integer-aware feedback)
    python -m research.export_app            # 4. forecasts for the dashboard
    python -m pytest research/tests

## References
1. Yang, Huang, Qiu, Cheng. CONTINA: Confidence interval for traffic demand prediction with coverage guarantee. *Transportation Research Part C*, 2026. [doi](https://doi.org/10.1016/j.trc.2025.105502)
2. Wang, Wang, Zhuang, Koutsopoulos, Zhao. Uncertainty quantification of spatiotemporal travel demand with probabilistic graph neural networks. *IEEE Transactions on Intelligent Transportation Systems*, 2024. [doi](https://doi.org/10.1109/TITS.2024.3367779)
3. Zhuang, Wang, Koutsopoulos, Zhao. Uncertainty quantification of sparse travel demand prediction with spatial-temporal graph neural networks. *ACM KDD*, 2022. [doi](https://doi.org/10.1145/3534678.3539093)
4. Gibbs, Candès. Adaptive conformal inference under distribution shift. *NeurIPS*, 2021. [paper](https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html)
5. Chen, Thakuriah, Ampountolas. Short-term prediction of demand for ride-hailing services: a deep learning approach. *Journal of Big Data Analytics in Transportation*, 2021. [doi](https://doi.org/10.1007/s42421-021-00041-4)
