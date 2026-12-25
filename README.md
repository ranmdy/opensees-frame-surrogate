# OpenSees frame surrogate

I wanted to see how far a small, cheap model can go at replacing a nonlinear frame analysis. So I built a 3-storey, 3-bay reinforced concrete moment frame in OpenSeesPy with fibre sections, checked it against hand calculations, ran it 200 times with the geometry, section sizes, materials and mass varied by Latin hypercube sampling, and then trained four surrogate models to predict the results: a power-law regression, gradient boosting, a small MLP and a Gaussian process.

The outputs I predict are the fundamental period T1, the base shear capacity Vmax/W from a pushover, the roof drift at yield, and the largest interstorey drift ratio (IDR) when the roof is at 2% drift. The last one is the interesting one, because it picks up whether the frame forms a soft storey, which depends on how the columns compare to the beams rather than on any one input. For background on machine learning for structural response prediction I started from the review by Sun, Burton and Huang (2021).

Everything runs on a laptop. The 200 analyses take about 2 minutes on 4 processes, and most runs take under 2 seconds each.

## The frame

Plane frame, 3 storeys and 3 bays, fixed bases. Units are kN, m and s throughout.

Columns and beams are `forceBeamColumn` elements with 5 Gauss-Lobatto points and fibre sections (Spacone et al. 1996). One element per member. Columns use a P-Delta transformation, beams a linear one.

Materials:

- Concrete04 (Popovics 1973 curve) for core and cover, with Ec = 4700 sqrt(fc) MPa from ACI 318-19 19.2.2.1(b). The core is confined with fcc = 1.2 fc and the peak strain from Mander et al. (1988), ecc = 0.002[1 + 5(fcc/fc - 1)] = 0.004. That 1.2 is an assumption for "moderate ties", I didn't design a tie layout. Cover crushes at 0.005 strain, core at 0.015. No tensile strength.
- Steel02 (Giuffre-Menegotto-Pinto) for the bars, Es = 200 GPa, 1% hardening, with the R0 = 18, cR1 = 0.925, cR2 = 0.15 values from the OpenSees manual.

Columns are square with 8 bars (3 on each face plus 2 at mid-depth). Beams are 0.30 m wide with 1.0% top steel and 0.6% bottom steel. Cover is 50 mm to the bar centreline.

Mass is lumped at the beam-column joints, in the horizontal direction only, from the floor line load plus the column self-weight. The same line load goes on the beams as gravity load (`beamUniform`) before the modal and pushover analyses, so T1 is computed on the tangent stiffness after gravity. That makes T1 sensitive to gravity cracking of the beams, which turned out to matter (see results).

The pushover uses an inverted-triangle load pattern (F_i proportional to W_i z_i), displacement control on the roof, steps of 0.02% roof drift, up to 5% roof drift or until base shear drops below half its peak. When Newton fails on a step, the script tries modified Newton, Krylov-Newton, Newton with line search and then smaller substeps before giving up on the run.

## Checking the model first

`src/verify_model.py` runs five checks. Full output is in `notes/verification_output.txt`.

1. A one-storey portal frame with elastic elements against the closed-form lateral stiffness k = (24 EIc / h^3)(12 rho + 1)/(12 rho + 4) for beam-to-column stiffness ratios rho = (EIb/L)/(2EIc/h) from 0 to effectively rigid. I took the formula from Chopra's Dynamics of Structures (first chapter, from memory, so check the page before quoting it), but the two limits are easy to confirm by hand: rho = 0 gives two cantilever columns, 6 EIc/h^3, and a rigid beam gives two fixed-fixed columns, 24 EIc/h^3. Worst difference 0.0004%.
2. The elastic version of the 3x3 frame (gross sections) against my own direct stiffness code in numpy, with static condensation onto the horizontal DOFs and a generalised eigen solve. The first three periods agree to four decimal places: 0.4553, 0.1405 and 0.0803 s. For context, the ASCE 7-22 approximate period Ct hn^x for a concrete moment frame of this height (10.5 m) is 0.39 s.
3. The fibre sections against hand calculations. Column initial EI comes out 2.1% above the transformed-section value. That's expected because a fibre section doesn't remove the concrete where the bars sit, so the steel is effectively counted as n rather than (n - 1) times concrete, and adding that back closes the gap to 0.3%. Beam first-yield curvature matches a cracked elastic section (Park and Paulay 1975) to 0.6%, and first-yield moment is 3.7% low. The concrete at the top fibre is at about half of fc at that point, where the Popovics curve has already started to soften, so a slightly lower moment than the linear hand calc is what I'd expect.
4. Gravity equilibrium for the nonlinear base case: vertical reactions match the applied 2100 kN exactly. T1 after gravity is 0.578 s, 1.27 times the gross-section value. That's in the range you'd expect from cracking, since ASCE 41-17 uses 0.3 EIg for beams.
5. A plastic mechanism check of the pushover peak. Beam capacities come from the ACI stress block and column capacities from the fibre section under its gravity axial load. The beam-sway mechanism gives 971 kN, the storey mechanisms are all higher, and the pushover peaks at 951 kN, 2% below the mechanism value. P-Delta takes a bit off, so the pushover peak should land a little under the mechanism value, and it does.

Base case: 3.5 m storeys, 6 m bays, 0.5 m columns, 0.6 m beams, fc 35 MPa, fy 450 MPa, 2% column steel, 35 kN/m.

![base case pushover](figures/base_case_pushover.png)

## Parameters

| input | range |
|---|---|
| storey height | 3.0 to 4.2 m |
| bay width | 4.5 to 8.0 m |
| column depth (square) | 0.40 to 0.70 m |
| beam depth | 0.45 to 0.75 m |
| fc | 25 to 45 MPa |
| fy | 400 to 520 MPa |
| column steel ratio | 1.0% to 3.5% |
| floor line load (seismic weight) | 20 to 50 kN/m |

All uniform, sampled with `scipy.stats.qmc.LatinHypercube` (McKay et al. 1979) with a fixed seed. Where each range comes from (ACI 318-19 limits, typical spans, how the floor load is built up) is written out in `notes/parameter_ranges.md`. The short version is that I aimed for what a designer could plausibly end up with, including some poor designs, because the surrogate should see weak-column frames too.

## The dataset

182 of the 200 runs reached 5% roof drift. 12 lost more than half their peak strength first, and 11 of those 12 had storey 1 as the critical storey (small columns under deep beams). 6 didn't converge, but all 6 got past 3.2% roof drift, so every output I predict is still defined for them. No exceptions and no gravity failures. 78 runs needed one of the solver fallbacks on at least one step. Every one of these cases is in `results.csv` with its status, and the details are in `notes/errors.md`.

Two runs (38 and 70) have 8 m bays, 0.46 to 0.47 m beams and about 46 kN/m of load, which puts wL^2/12 at the support about 16% over the beam's hogging capacity. The beams yield under gravity alone, and their "T1" values of 2.8 s and 1.5 s are just the tangent stiffness of a frame that already has hinges in it. I kept them in the CSV but flagged them out of the surrogate data, which leaves 198 runs.

Over those 198:

| output | min | median | max |
|---|---|---|---|
| T1 (s) | 0.28 | 0.57 | 1.38 |
| Vmax / W | 0.10 | 0.49 | 1.45 |
| roof drift at yield | 0.55% | 0.82% | 1.62% |
| max IDR at 2% roof drift | 2.22% | 2.37% | 5.08% |

The IDR column is the skewed one. Most frames spread the drift fairly evenly, with the worst storey (usually storey 2, 110 of 198) about 1.1 to 1.2 times the roof drift. But 24 frames go over 3% in one storey while the roof is at 2%, and in all 24 that storey is the first one. I read those as soft-storey frames, though I haven't plotted where the hinges form to confirm it. The high end of Vmax/W (above 1) comes from frames with big columns, deep beams and light floors. That's possible on paper, but there's no shear failure in the model, so I wouldn't trust strengths that high.

The ultimate drift (shear down to 0.8 Vmax) only happened before 5% roof drift in 34 of the 198 runs, so it's censored for most of them and I didn't train on it.

![all pushover curves](figures/all_pushover_curves.png)

![output histograms](figures/output_histograms.png)

## Surrogate models

Inputs are the 8 sampled parameters, nothing derived. Every model predicts log(target) and is scored back in real units, because all four targets are positive and their spread scales with their size. The split is 80/20 random (158 train, 40 test) with a fixed seed, and the same split is used for every model and target. I also report 5-fold cross-validated R2 on the training set as a check that the test split isn't just lucky.

- Power law: linear regression on log inputs, i.e. y = a x1^b1 x2^b2 ... This is the baseline. It's what you'd write down by hand from dimensional reasoning (T1 goes roughly as sqrt(m/k)), so anything fancier has to beat it.
- Gradient boosting: scikit-learn, 600 trees of depth 3, learning rate 0.03, 80% subsampling.
- MLP: two hidden layers of 32 tanh units, L-BFGS, L2 penalty 1e-3, inputs standardised.
- GP: Matern 5/2 kernel with one length scale per input (ARD), plus a white-noise term, 5 optimiser restarts, inputs standardised.

## Results

On the 40 held-out frames (CV is the 5-fold mean on the 158 training frames):

| target | model | test R2 | test MAPE | worst test error | CV R2 |
|---|---|---|---|---|---|
| T1 | power law | 0.996 | 1.3% | 4.3% | 0.997 |
| T1 | gradient boosting | 0.878 | 6.0% | 25.0% | 0.899 |
| T1 | MLP | 0.984 | 1.8% | 9.6% | 0.984 |
| T1 | GP | 1.000 | 0.3% | 1.3% | 0.999 |
| Vmax / W | power law | 0.991 | 3.6% | 9.2% | 0.986 |
| Vmax / W | gradient boosting | 0.886 | 11.8% | 63.8% | 0.857 |
| Vmax / W | MLP | 0.968 | 5.3% | 30.8% | 0.970 |
| Vmax / W | GP | 0.998 | 1.4% | 5.2% | 0.998 |
| yield drift | power law | 0.803 | 4.9% | 17.4% | 0.868 |
| yield drift | gradient boosting | 0.743 | 4.7% | 25.9% | 0.869 |
| yield drift | MLP | 0.932 | 3.2% | 16.2% | 0.926 |
| yield drift | GP | 0.962 | 1.7% | 10.1% | 0.969 |
| max IDR at 2% | power law | 0.329 | 11.2% | 27.0% | 0.503 |
| max IDR at 2% | gradient boosting | 0.503 | 5.0% | 34.6% | 0.734 |
| max IDR at 2% | MLP | 0.892 | 3.7% | 15.9% | 0.827 |
| max IDR at 2% | GP | 0.952 | 2.3% | 8.3% | 0.883 |

All of these are in `data/surrogate_metrics.csv`.

![parity plots](figures/parity_plots.png)

What I take from it:

The GP is the best model on all four targets, and for T1 and Vmax/W it's essentially exact (0.3% and 1.4% mean error). That fits the setup: the targets are smooth functions of 8 inputs, the data is noise-free apart from solver tolerance, and there are only 158 training points, which is the situation GPs are built for.

The power law is the surprise. For T1 and Vmax/W it beats both gradient boosting and the MLP. That makes sense once you think about it: the period of a frame really is close to a product of powers of mass, length and stiffness, and the mechanism strength is close to a product of section capacity over height. So the baseline already has the right shape, and it's a good reminder to always fit one before reaching for anything else.

Gradient boosting is the worst model on three of the four targets. Trees fit piecewise-constant steps, and with 158 points spread over 8 dimensions there aren't enough points in each region to make those steps fine. You can see it in the parity plots, where the extremes get pulled in towards the middle (the 1.38 s frame is predicted at about 1.03 s). It would probably close the gap with a lot more data.

The max IDR is where the simple models fall apart. The power law gets R2 0.33. The IDR sits near 2.3% for most frames and then shoots up once the columns get weak relative to the beams, which is a threshold, and a power law can't bend like that. The MLP and GP can. Even the GP has a wider CV spread here (0.88 +/- 0.09), and its test R2 of 0.95 is probably on the lucky side, since only 3 of the 40 test frames are the over-3% soft-storey kind (21 are in the training set).

Feature importance (permutation, on the test set) mostly says what an engineer would guess, which is reassuring rather than exciting. T1 depends on storey height, bay width, both member depths and the floor load, and not at all on fy, as it shouldn't since yield strength doesn't change stiffness. fc barely shows up for T1 either, because Ec only goes as sqrt(fc), so going from 25 to 45 MPa only shortens T1 by about 14%, against a factor of 5 across the whole set. Vmax/W is driven by floor load (it's in the denominator) and the section sizes. The IDR is almost entirely column depth, beam depth and column steel, which together are the strong-column/weak-beam question, and the GP has picked that up without being told about it.

![feature importance](figures/feature_importance.png)

## How to run it

Python 3.12. I used uv but plain pip works the same.

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/verify_model.py
.venv/bin/python src/run_batch.py --n 200 --workers 4 > notes/batch_log.txt
.venv/bin/python src/plot_dataset.py
.venv/bin/python src/train_surrogate.py
```

OpenSees prints a lot of warnings to stderr while the solver fallbacks kick in. That's normal, the run status ends up in the CSV either way. `run_batch.py --n 10` is a quick smoke test.

The LHS seed is fixed and OpenSees is deterministic, so rerunning gives the same 200 frames and the same CSV (I've rerun the full batch three times while fixing things).

## Files

```
src/frame.py              model, gravity, modal, pushover, curve post-processing
src/verify_model.py       the five checks above
src/run_batch.py          LHS sampling and the 200-run batch
src/plot_dataset.py       pushover curves and histograms
src/train_surrogate.py    the four models, metrics, parity and importance plots
requirements.txt          pinned versions I ran with
LICENSE                   MIT
data/samples.csv          the 200 input samples only
data/results.csv          one row per run, failed runs included
data/pushover_curves.npz  every curve: roof drift, base shear, 3 storey drifts
data/surrogate_metrics.csv
data/feature_importance.csv
notes/errors.md           everything that broke and what I did about it
notes/parameter_ranges.md
notes/verification_output.txt
notes/batch_log.txt
figures/
```

`results.csv` columns, the less obvious ones: `status` is `reached_target`, `strength_drop` (shear fell below 0.5 Vmax) or `nonconverged`. `n_fallback_steps` counts steps that needed something other than plain Newton. `drift_yield` is the yield roof drift of an equivalent bilinear curve, taken as the drift at 0.6 Vmax divided by 0.6 (the secant stiffness idea from ASCE 41-17, but using Vmax as Vy with no iteration). `drift_ult` is the roof drift where shear drops to 0.8 Vmax after the peak, and `drift_ult_censored` is True when that never happened before the run ended. `max_idr_at_2pct` is the largest of the three storey drift ratios when the roof is at 2%, and `critical_storey_at_2pct` says which storey. `beam_gravity_dcr` is wL^2/12 over the beam hogging capacity. `vmax_lower_bound` marks non-converged runs that were still climbing when they stopped. `use_for_surrogate` is False for the two frames whose beams yield under gravity.

## Limitations

This is one frame typology with three storeys and three bays, so the surrogate knows nothing about height. A real version would vary the number of storeys too, which changes the problem from a regression on 8 numbers to something closer to a sequence model.

The reinforcement layout is fixed apart from the column steel ratio, the confinement ratio is assumed and not designed, and there's no shear failure, bond slip, joint flexibility or slab contribution to beam strength. Those would all pull the strength and drift numbers around, mostly in the unconservative direction for older non-ductile frames.

The pushover is a single first-mode-like load pattern. For a 3-storey frame that's reasonable, but it's not an incremental dynamic analysis, so nothing here says anything about collapse under real ground motions.

T1 is computed after gravity on the tangent stiffness. That's a choice. Some people would report the uncracked or the ASCE 41 effective-stiffness period instead, and those would be shorter.

Beam depth was sampled independently of span, which is how two frames ended up with beams that yield under gravity. Sampling span-to-depth ratio instead would have been better.

Six runs didn't converge to the end of the pushover. All six still have every output defined, and one of them (run 5) has a Vmax that's a lower bound, by under 1%. They're logged in `notes/errors.md` and flagged in the CSV.

The pushover is controlled on the left-hand roof node, but I record the average roof displacement. The beams probably lengthen a little as they crack (no-tension concrete), so the average runs slightly ahead of the control node, and I think that's why the curves end between 5.0% and 5.5% instead of exactly at the 5% target (I didn't check it directly). It doesn't affect anything at 2% or below.

With 158 training points the comparison between models is about this data size. Gradient boosting would probably close the gap with ten times the data, and a GP would get slow.

## Status and next steps

Finished: the model and its five checks, the 200-run batch with every run kept in the CSV, the four surrogates with held-out and cross-validated scores, parity and importance plots, the error log and the parameter notes. The scripts reproduce all of it from scratch.

Open:

- Six runs (5, 28, 33, 76, 83, 152) stop before 5% roof drift because the force-based beam elements can't find a compatible state. The outputs I use are still defined for them. What I'd try is a displacement-based beam element, or a small concrete tensile strength so the cracked sections don't flip around. I haven't tried either, so I don't know that they'd fix it.
- The two frames whose beams yield under gravity are only dealt with by flagging them out. The proper fix is to sample span-to-depth ratio instead of beam depth and rerun, which changes every later run too, so the metrics here would move a little.
- I haven't plotted hinge locations, so the soft-storey reading of the first-storey drift cases is an inference from the critical-storey column.
- Only one frame size. Varying the number of storeys is the obvious extension, and the one I'd do next.
- The GP gives an uncertainty estimate and I haven't used it. Checking whether its predicted spread is bigger on the soft-storey frames would be a quick test of whether it knows where it's unsure.

## Licence

MIT, see LICENSE.

## References

ACI Committee 318 (2019). Building Code Requirements for Structural Concrete (ACI 318-19). American Concrete Institute.

ASCE (2017). Seismic Evaluation and Retrofit of Existing Buildings (ASCE/SEI 41-17). American Society of Civil Engineers.

ASCE (2022). Minimum Design Loads and Associated Criteria for Buildings and Other Structures (ASCE/SEI 7-22). American Society of Civil Engineers.

Chopra, A.K. Dynamics of Structures: Theory and Applications to Earthquake Engineering. Pearson. Lateral stiffness of a one-storey frame with a flexible beam (chapter and page from memory).

Mander, J.B., Priestley, M.J.N. and Park, R. (1988). Theoretical stress-strain model for confined concrete. Journal of Structural Engineering, 114(8), 1804-1826.

McKay, M.D., Beckman, R.J. and Conover, W.J. (1979). A comparison of three methods for selecting values of input variables in the analysis of output from a computer code. Technometrics, 21(2), 239-245.

McKenna, F. (2011). OpenSees: a framework for earthquake engineering simulation. Computing in Science and Engineering, 13(4), 58-66.

Park, R. and Paulay, T. (1975). Reinforced Concrete Structures. Wiley.

Popovics, S. (1973). A numerical approach to the complete stress-strain curve of concrete. Cement and Concrete Research, 3(5), 583-599.

Spacone, E., Filippou, F.C. and Taucer, F.F. (1996). Fibre beam-column model for non-linear analysis of R/C frames: part I. Formulation. Earthquake Engineering and Structural Dynamics, 25(7), 711-725.

Sun, H., Burton, H.V. and Huang, H. (2021). Machine learning applications for building structural design and performance assessment: state-of-the-art review. Journal of Building Engineering, 33, 101816.

Zhu, M., McKenna, F. and Scott, M.H. (2018). OpenSeesPy: Python library for the OpenSees finite element framework. SoftwareX, 7, 6-11.

CEN (2002). EN 1990 Eurocode: Basis of structural design. And CEN (2004). EN 1998-1 Eurocode 8: Design of structures for earthquake resistance, Part 1. Used only for the psi_2 factor on live load in the seismic weight.
