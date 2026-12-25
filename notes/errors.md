# Errors and problems log

Everything that broke or looked wrong while building this, in the order I hit it.

## 2026-12-09, pip install sat for 10+ minutes doing nothing

`uv pip install openseespy numpy pandas scipy scikit-learn matplotlib` into a fresh Python 3.12 venv just hung after creating the venv. No output at all. Turned out I had other installs running on the machine at the same time (torch and ultralytics for other projects) and uv holds a lock on its shared cache, so mine was waiting in line behind several GB of torch wheels.

Fix: killed it and pointed uv at its own cache with `UV_CACHE_DIR=<some temp dir>`. Worth remembering when running more than one install at once.

## 2026-12-09, Concrete01 core softer than the cover

First version of `define_materials` used Concrete01 for both core and cover. Concrete01 has no separate Ec argument, its initial slope is 2 fpc / epsc0. With fcc = 1.2 fc and ecc = 0.004 (from Mander's 0.002[1 + 5(fcc/fc - 1)]) that gives an initial modulus of 2(1.2 fc)/0.004 = 600 fc, while the unconfined cover gets 2 fc / 0.002 = 1000 fc. So the confined core started out about 40% softer than the cover, which is backwards, and both are off from ACI's 4700 sqrt(fc) anyway (for fc = 35 MPa: 27.8 GPa from ACI, 21 GPa core and 35 GPa cover from Concrete01).

Caught it reading the code before running anything. Fix: switched to Concrete04, which takes Ec directly and uses the Popovics curve, and set Ec from ACI 318-19 19.2.2.1(b) for both. Tension is ignored (no ft given), which is the usual choice for pushover.

## 2026-12-10, venv was empty after the session got cut off

The second install was moved to the background and the session stopped before it finished, so `.venv` only had the `_virtualenv` stub files and nothing importable. Just reran the install with the separate cache. Nothing lost, the source files had already been written and committed.

## 2026-12-10, test batch: run 9 would not converge on its last step

First 10-run test. Run 9 got to 4.02% roof drift and then every fallback in `_try_step` failed (Newton, modified Newton, Krylov, line search, smaller steps). The stderr was full of

    WARNING - ForceBeamColumn2d::update - failed to get compatible element forces & deformations for element: 17

Element 17 is the middle beam on floor 2 (columns are tags 1 to 12, beams 13 to 21 going floor by floor). This is the force-based element failing its own internal iteration, not the global Newton, so cutting the global step doesn't help much. The default is only 10 local iterations.

Fix: `'-iter', 50, 1e-10` on every forceBeamColumn. Run 9 then went to the target with one fallback step. Not a full cure though, see the full batch entry below.

## 2026-12-10, pushover stopping too early to get the interstorey drift

The first version stopped the pushover as soon as base shear fell below 0.8 Vmax. For the weak-column frames (runs 3 and 7 in the test) that happened at about 1% roof drift, so `max_idr_at_2pct` came out NaN and I'd lose exactly the soft-storey cases that make the IDR target interesting.

Fix: keep pushing until 5% roof drift or until shear drops below 0.5 Vmax. `drift_ult` is still defined at the 0.8 Vmax point, it's just read off the curve afterwards.

## 2026-12-10, full batch, results that looked wrong (T1 = 2.83 s)

First 200-run batch: 182 reached the target, 12 strength drop, 6 non-converged, no exceptions. But the summary stats had T1 up to 2.83 s and Vmax/W down to 0.055, which is not believable for a three-storey RC frame (the ASCE 7 approximate period for the base case is 0.39 s).

Sorted by T1, the worst ones were all long bays with shallow beams and heavy floor load. Run 38 has an 8.0 m bay, a 0.46 m beam and 46 kN/m. wL^2/12 at the support is 16% above the hogging capacity, so the beams have yielded at the supports under gravity alone, and the eigen solve after gravity is using the tangent stiffness of a frame with hinges already in it. Run 70 is the same story. Correlation between T1 and the gravity demand/capacity ratio over the whole set was 0.78, so gravity cracking drives T1 more than I expected in general, but only these two are past 1.0.

Not a bug in the model. It's the sampling: beam depth was sampled independently of span. Kept both runs in the CSV, added a `beam_gravity_dcr` column and `use_for_surrogate = False` for DCR >= 1. Written up in parameter_ranges.md.

## 2026-12-10, non-converged runs in the full batch

6 of 200 runs stopped with every solver fallback failing (runs 5, 28, 33, 76, 83, 152). All of them got past 3.2% roof drift, so T1, Vmax, yield drift and IDR at 2% are all still defined. The stderr points at beams again, mostly on floors 1 and 2 (elements 15, 14, 16 had the most failures). Beams carry almost no axial load and no-tension concrete, so their sections flip between cracked states and the force-based element struggles to find a compatible state. 78 of the 200 runs needed at least one fallback step somewhere.

For 4 of the 6 the curve was already past its peak, so Vmax is fine. For runs 5 and 28 the curve was still rising by less than 1% over the last 0.25% drift, so Vmax is a lower bound but only just. Flagged as `vmax_lower_bound = True` and kept in training.

First version of that flag was just "non-converged and the last point is higher than 0.25% drift earlier", which also caught runs 33 and 83. Those two had a small second rise after a real peak and ended at 96 to 98% of it, so their Vmax is fine. Tightened it to also need the last point within 0.5% of the peak, and reran the batch. That leaves only run 5 flagged. Run 28 finished at 99.5% of an earlier peak, just under the cut, and either way its Vmax is within half a percent.

Still open: I could try displacement-based elements for the beams or a small tensile strength in the concrete to smooth things out. Didn't do it because 194 of 200 reached the target or a real strength drop, and the other 6 are logged.

## 2026-12-10, batch process killed partway through

Reran the batch after adding the flags and the shell came back with exit code 144 and no summary. I'd chained the batch with other commands in one foreground call and it got killed partway through, not by anything in OpenSees. Reran it as a background job and it finished. The LHS seed is fixed and OpenSees is deterministic, so the rerun gives the same 200 samples.

## 2026-12-25, final read-through of the README and notes

Went back through the README against the code and the CSV, and checked every reference against its journal record (Spacone et al., Mander et al., Popovics, McKenna, Zhu et al., Sun et al. all exist with the volume and pages I gave; the three code and standards references I couldn't open are cited from memory and noted as such where it matters). Things I found and fixed:

- The README said the over-3% drift frames were soft storeys "where the first-storey columns hinge top and bottom". I never plotted hinge locations. What the data shows is that in all 24 of those frames the critical storey is storey 1. Reworded to say that, and that the soft-storey reading is an inference. Likewise "11 of 12 strength-drop runs were first-storey mechanisms" is now "had storey 1 as the critical storey".
- "Only a handful of the 40 test frames are soft-storey ones" is 3 of 40 (21 in training). Put the number in.
- The fibre column EI gap after correcting for n versus (n - 1) was written as "under 0.5%". It is 0.3%.
- The portal frame formula was credited to "Chopra chapter 1" as if I'd checked the page. I haven't got the book here. Said so, wrote out the rho definition I used, and added the two limits you can check by hand (6 EIc/h^3 and 24 EIc/h^3). The comparison with OpenSees is the real check anyway, it agrees to 0.0004%.
- The explanation for the curves ending at 5.0 to 5.5% (beams lengthening, so mean roof drift runs ahead of the control node) was stated as fact. I didn't test it, so it now says "I think". The range itself, 4.9995% to 5.53% for runs that reached the target, is right.
- Sun, Burton and Huang (2021) was in the reference list but not cited anywhere in the text. Added a sentence in the intro.
- Added the licence line, a status and next steps section, and requirements.txt and LICENSE to the file list.

Nothing in the numbers changed: no reruns this round, and the metrics, data and figures are the ones from the 2026-12-10 batch. Still open: the six non-converged runs, the hinge locations, and resampling with span-to-depth ratio, all listed in the README.
