# Parameter ranges and why

Eight inputs, sampled together with a Latin hypercube (scipy.stats.qmc, seed 20261209), 200 samples. All uniform. The aim was a range that a designer could plausibly end up with for a low-rise RC moment frame, not a design-code-compliant set. So some combinations are poor designs on purpose (weak columns under deep beams), because the surrogate should see those too. Two of the 200 turned out to be past "poor" and into "would not stand up", see the end.

| input | range | units |
|---|---|---|
| storey_height | 3.0 to 4.2 | m |
| bay_width | 4.5 to 8.0 | m |
| col_depth (square) | 0.40 to 0.70 | m |
| beam_depth | 0.45 to 0.75 | m |
| fc | 25 to 45 | MPa |
| fy | 400 to 520 | MPa |
| col_rho | 0.010 to 0.035 | - |
| floor_load | 20 to 50 | kN/m |

Storey height: 3.0 m is a typical residential floor, 4.0 to 4.2 m covers office floors and taller ground storeys. Not varied storey by storey, so no deliberate soft ground storey from geometry.

Bay width: 4.5 to 8 m is the normal span range for cast-in-place RC frames. Past about 8 m people usually go to post-tensioning or deeper beams than I allow.

Column size: square, 400 to 700 mm. ACI 318-19 18.7.2.1 sets 300 mm as the smallest dimension for special moment frame columns; 400 mm is a realistic floor for three storeys and 700 mm is on the heavy side.

Beam depth: 0.45 to 0.75 m with the width fixed at 0.30 m. This gives span-to-depth ratios from about 6 to 18. ACI 318-19 Table 9.3.1.1 gives L/18.5 to L/21 as the minimum depths for continuous beams when deflections aren't checked, and seismic frame beams usually end up around L/10 to L/12, so the top end of the ratio range is shallow. Sampling depth independently from span was a mistake in hindsight, see below.

fc: 25 to 45 MPa. ACI 318-19 Table 19.2.1.1 requires at least 21 MPa for special moment frames, and most buildings sit between 25 and 40 MPa.

fy: 400 to 520 MPa. Nominal Grade 420 (Grade 60) bar is 420 MPa. ASCE 41-17 Table 10-1 converts lower-bound to expected bar yield strength with a factor, which I've used as 1.25 (from memory, I couldn't find the table online to check it again), giving about 520 MPa. So the range covers nominal up to expected. This is the parameter I expected to matter least for T1, since it does not change stiffness at all.

Column steel ratio: 1% to 3.5%. 1% is the ACI 318 minimum (10.6.1.1, and 18.7.4.1 for special moment frames, which caps it at 6%). Above about 3.5% the bars are congested at lap splices, so in practice people upsize the column.

floor_load: the seismic weight carried by each beam, as a line load. Built up as a 150 to 200 mm slab (3.6 to 4.8 kPa), 1.0 to 1.5 kPa of finishes and services, and a quarter to a third of a 2.4 kPa office live load (EN 1990 Table A1.1 gives psi_2 = 0.3 for offices, and EN 1998-1 builds the seismic mass from psi_2 in 3.2.4), so about 5 to 7 kPa, times a tributary width of 4 to 7 m between parallel frames. That gives about 20 to 49 kN/m. Assumption: the same load on every floor including the roof, and it is also the gravity load in the gravity step. Column self-weight is added on top.

## Held fixed

3 storeys, 3 bays. Beam width 0.30 m. Beam steel 1.0% top and 0.6% bottom (of b d), so bottom is 60% of top, which satisfies the ACI 318-19 18.6.3.2 rule that positive moment strength at the joint face is at least half the negative. Cover 50 mm to the bar centreline. Confinement ratio fcc/fc = 1.2 for the core of every section, which is an assumption standing in for "moderate ties", not something I worked out from a tie layout with Mander's model. Steel hardening ratio 1%.

## What went wrong with the ranges

Run 38 (8.0 m bay, 0.46 m beam, 46 kN/m) and run 70 (7.75 m, 0.47 m, 46 kN/m) have wL^2/12 at the support about 16% above the beam's hogging capacity, so the beams yield under gravity before the pushover starts. Their T1 values (2.8 s and 1.5 s) are what you get from the tangent stiffness of a frame that has already formed hinges, and they are useless as a design point. They are kept in `results.csv` with `use_for_surrogate = False` and the `beam_gravity_dcr` column shows why.

Next time I'd sample span-to-depth ratio (say L/h from 9 to 15) instead of beam depth, and maybe tie the beam steel to the gravity moment, so this can't happen.
