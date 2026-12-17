# 0001: Research direction (H1)

- **Date, deciders:** 6 Dec 2026, Sayid and August, after a literature review.
- **Options considered:** target candidates were F7 (calibrated generator of corrected swell spectra) and F5 (pre-training on GEFS-Wave revisions).
- **Decision:**
  - **Base:** per-band EMOS with a learnable time shift, plus a pooled distributional neural net (`c-pooled-band-drn`), one PyTorch CRPS loop.
  - **Target:** F7, `a-spectral-generator`. A network reads the 5 GEFS-Wave members' swell spectra (plus lead time and recent buoy readings) and generates many coherent corrected spectra through noise injection, trained with (almost-)fair CRPS / energy score against buoy spectra. Ablations: generator type (CRPS noise vs Gaussian vs CVAE), time-shift module on/off, inputs, loss.
  - **Stretch:** F5 revision pre-training of the same backbone. Its buoy-free kill test runs now as a hedge.
  - **Framing:** headline is accuracy against NOAA's forecast at each wave-period band (CRPS and ensemble-mean error vs raw GEFS-Wave and EMOS); calibration is the second result.
- **Why:** F7 shares all data and code with the base; its most likely failure (a tie with EMOS + ECC) is still a complete, gradeable DL comparison. F5's pseudo-truth cannot contain the early-arrival bias because the reforecast has no wave data assimilation.
- **What would make us revisit it:** the F7 kill test (EMOS+ECC vs shuffle, multi-bin vs per-bin EMOS) shows < 1% difference on both, then fall back to the base as the DL contribution; or buoy spectra not on disk by Mon 7 Dec noon ET, then promote F5 to target.

## Update, 6 Dec: F5 killed

The F5 kill test failed (mean R² gain −0.04 to +0.014 across ridge strengths vs the +0.02 threshold; see [`docs/results/f5-killtest.md`](../results/f5-killtest.md)). F5 is no longer the stretch goal or the fallback for a missing buoy gate. If buoy data is not on disk by Mon 7 Dec, F7's kill test and the base slip a day; nothing else replaces them.
