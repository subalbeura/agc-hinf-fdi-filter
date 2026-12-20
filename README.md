# 7-state filter for FDI attacks in AGC systems

> **Disclaimer:** This code is inspired by the [paper](#related-publication) listed
> below. It is not the implementation used in the paper and is not part of it. Its
> parameters, formulation and results differ from the published ones.

Simulates a two-area automatic generation control (AGC) system under a false data
injection (FDI) attack, estimates the attack with a 7-state filter, and subtracts the
estimate to mitigate it.

## Run

```bash
pip install -r requirements.txt
python agc_7state_filter.py
```

This tests the filter on several attacks, prints the results and saves a figure in
`results/`. Change the attacks in `attacks()`.

## Method

- **Estimated states:** Δf₁, ΔPt₁, ΔPg₁, Δf₂, ΔPt₂, ΔPg₂, ΔPtie
- **Known inputs:** the load changes and the two integral-control outputs (ACE₁ and
  ACE₂), which the control centre calculates itself
- **Measurements:** ΔPtie, Δf₁, Δf₂, all open to attack
- **Simulation:** sampling time 0.01 s, 0.1 p.u. load step in area 2

All estimation error modes decay, and the LMI is feasible for δ above about 40.8 with
one noise signal shared by all states and measurements.

## Known limitations

- **Known load:** a load error cannot be told apart from an attack. In our test, a 5 %
  error on a 0.1 p.u. load step gave a false tie-line attack of about 0.0027 p.u. with
  no attack present.
- **No correction from measurements:** because all three measurements may be attacked,
  they do not correct the state estimate. The filter relies on the model.
- The integrator values must reach the filter unaltered.
- Linear model and simulation only.

## Related publication

S. Beura and B. P. Padhy, "Implementation of Novel Reduced-Order H∞ Filter for
Simultaneous Detection and Mitigation of FDI-Attacks in AGC Systems," *IEEE
Transactions on Instrumentation and Measurement*, vol. 72, pp. 1-12, 2023,
doi: [10.1109/TIM.2022.3224996](https://doi.org/10.1109/TIM.2022.3224996).
