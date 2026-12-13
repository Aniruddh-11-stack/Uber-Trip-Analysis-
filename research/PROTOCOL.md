# Analysis record

**Stage 1 (exploratory, failed).** Idea: pool conformal trackers over the zone map, more
strongly for quiet zones (the future work named by CONTINA). Tuned on Aug 2014 / Apr 2015,
scored on Sep 2014 / May-Jun 2015. It was worse than per-zone methods in quiet zones, and a
shuffled map did as well as the real one.

**Diagnosis (calibration months only).** Adaptive methods chase exactly 90%. In quiet zones the
single value {0} can cover more than 90%, so the tracker keeps shrinking until it issues
empty intervals, and pooling spreads this to neighbours. Fix: "integer-aware feedback".

**Stage 2 (confirmatory). Written before the runs below.**
- Fresh test blocks, not scored in stage 1 for any method: July 2014 (train Apr-May, calibrate
  June) and March 2015 (train 1 Jan-14 Feb, calibrate 15-28 Feb). Both forecasters retrained.
- Hypothesis: integer-aware feedback lowers the normalised Winkler score in quiet zones
  (training mean < 2 pickups/hour, the cut-off CONTINA used to delete regions).
- Primary comparison: ACI with vs without it, each tuned on calibration data from the same grid.
- Secondary: the same for CONTINA (tuned, and at its published learning rate 0.005) and the
  per-zone tracker; busy zones (expected: no change); coverage; a "fill only" ablation that
  replaces empty intervals but leaves the feedback unchanged.
- Uncertainty: 95% moving-block bootstrap over days (3-day blocks), paired by hour.
- Report all results, whichever way they go. Stage 1 test months are re-reported as exploratory.

**Amendment, made before any stage 2 run.** A unit test showed the scoring of empty intervals was
inconsistent (infinite ones were scored leniently, finite ones harshly), which inflated both the
stage 1 loss and the apparent benefit of the fix. Empty intervals are now always scored as the
single best guess, the convention most favourable to methods that issue them. The calibration
comparison was repeated: the effect shrank but kept its sign. All published numbers use the
corrected scoring. The second forecaster was also changed from a GRU to a lighter graph network,
because the GRU was too slow on a CPU; no GRU result was ever seen.
