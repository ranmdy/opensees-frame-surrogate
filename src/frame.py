"""2D RC moment frame in OpenSeesPy: build, gravity, modal, pushover.

Units are kN, m, s throughout, so stresses are kPa (1 MPa = 1000 kPa).
"""
import math

import numpy as np
import openseespy.opensees as ops

G = 9.81
CONCRETE_UNIT_WEIGHT = 24.0  # kN/m3

N_STOREYS = 3
N_BAYS = 3

# fixed detailing, the same for every sample
COVER = 0.05            # to bar centreline
BEAM_WIDTH = 0.30
BEAM_TOP_RATIO = 0.010  # As/(b d), top steel at supports
BEAM_BOT_RATIO = 0.006
CONFINEMENT_K = 1.2     # fcc/fc for the core, assumed (moderate ties)
ES = 200e6


def node_tag(floor, line):
    return 10 * floor + line + 1


def elastic_modulus(fc_mpa):
    # ACI 318-19 19.2.2.1(b), normal-weight concrete, MPa
    return 4700 * math.sqrt(fc_mpa)


def define_materials(fc_mpa, fy_mpa):
    fc = fc_mpa * 1000
    fy = fy_mpa * 1000
    fcc = CONFINEMENT_K * fc
    # Mander et al. (1988) peak strain of confined concrete
    ecc = 0.002 * (1 + 5 * (CONFINEMENT_K - 1))

    # Concrete04 (Popovics curve) rather than Concrete01: Concrete01's initial
    # slope is 2fc/ec0, which makes the confined core softer than the cover.
    ec = elastic_modulus(fc_mpa) * 1000
    ops.uniaxialMaterial('Concrete04', 1, -fcc, -ecc, -0.015, ec)  # core
    ops.uniaxialMaterial('Concrete04', 2, -fc, -0.002, -0.005, ec)  # cover
    ops.uniaxialMaterial('Steel02', 3, fy, ES, 0.01, 18.0, 0.925, 0.15)


def rect_section(tag, depth, width, top_steel, bot_steel, mid_steel=0.0):
    # y runs along the depth (bending about z). Steel areas are totals per layer.
    y = depth / 2
    z = width / 2
    yc = y - COVER
    zc = z - COVER
    nfy = 16
    ops.section('Fiber', tag)
    ops.patch('rect', 1, nfy, 1, -yc, -zc, yc, zc)
    ops.patch('rect', 2, nfy, 1, -y, zc, y, z)
    ops.patch('rect', 2, nfy, 1, -y, -z, y, -zc)
    ops.patch('rect', 2, 2, 1, yc, -zc, y, zc)
    ops.patch('rect', 2, 2, 1, -y, -zc, -yc, zc)
    ops.layer('straight', 3, 3, top_steel / 3, yc, zc, yc, -zc)
    ops.layer('straight', 3, 3, bot_steel / 3, -yc, zc, -yc, -zc)
    if mid_steel > 0:
        ops.layer('straight', 3, 2, mid_steel / 2, 0.0, zc, 0.0, -zc)


def beam_gravity_dcr(p):
    # hogging moment wL^2/12 over the beam's hogging capacity (ACI stress block,
    # compression steel ignored). Above 1 the beams yield under gravity alone.
    b = BEAM_WIDTH
    d = p['beam_depth'] - COVER
    as_top = BEAM_TOP_RATIO * b * d
    fy = p['fy'] * 1000
    a = as_top * fy / (0.85 * p['fc'] * 1000 * b)
    mn = as_top * fy * (d - a / 2)
    return p['floor_load'] * p['bay_width'] ** 2 / 12 / mn


def build_frame(p):
    """p is a dict with storey_height, bay_width, col_depth, beam_depth,
    fc, fy, col_rho, floor_load (kN/m on every beam, roof included)."""
    ops.wipe()
    ops.model('basic', '-ndm', 2, '-ndf', 3)

    h = p['storey_height']
    L = p['bay_width']
    bc = p['col_depth']
    hb = p['beam_depth']
    w = p['floor_load']

    for floor in range(N_STOREYS + 1):
        for line in range(N_BAYS + 1):
            ops.node(node_tag(floor, line), line * L, floor * h)
    for line in range(N_BAYS + 1):
        ops.fix(node_tag(0, line), 1, 1, 1)

    define_materials(p['fc'], p['fy'])

    # column: 8 bars, 3 per face plus 2 at mid-depth
    as_col = p['col_rho'] * bc * bc
    rect_section(1, bc, bc, 3 / 8 * as_col, 3 / 8 * as_col, 2 / 8 * as_col)
    d_beam = hb - COVER
    rect_section(2, hb, BEAM_WIDTH,
                 BEAM_TOP_RATIO * BEAM_WIDTH * d_beam,
                 BEAM_BOT_RATIO * BEAM_WIDTH * d_beam)

    ops.geomTransf('PDelta', 1)
    ops.geomTransf('Linear', 2)
    ops.beamIntegration('Lobatto', 1, 1, 5)
    ops.beamIntegration('Lobatto', 2, 2, 5)

    # default is 10 local iterations, which was not enough for some beams (errors.md)
    columns, beams = [], []
    tag = 1
    for floor in range(N_STOREYS):
        for line in range(N_BAYS + 1):
            ops.element('forceBeamColumn', tag, node_tag(floor, line),
                        node_tag(floor + 1, line), 1, 1, '-iter', 50, 1e-10)
            columns.append(tag)
            tag += 1
    for floor in range(1, N_STOREYS + 1):
        for bay in range(N_BAYS):
            ops.element('forceBeamColumn', tag, node_tag(floor, bay),
                        node_tag(floor, bay + 1), 2, 2, '-iter', 50, 1e-10)
            beams.append(tag)
            tag += 1

    # Lumped horizontal mass only, so the eigen solve gives the sway modes.
    # Mass = beam load + half the column weight above and below the floor.
    col_weight = CONCRETE_UNIT_WEIGHT * bc * bc * h
    floor_weights = []
    for floor in range(1, N_STOREYS + 1):
        total = 0.0
        for line in range(N_BAYS + 1):
            trib = L / 2 if line in (0, N_BAYS) else L
            cols_here = 0.5 if floor == N_STOREYS else 1.0
            weight = w * trib + col_weight * cols_here
            ops.mass(node_tag(floor, line), weight / G, 0.0, 0.0)
            total += weight
        floor_weights.append(total)

    return {
        'columns': columns,
        'beams': beams,
        'floor_weights': floor_weights,
        'total_weight': sum(floor_weights),
        'height': N_STOREYS * h,
        'roof_node': node_tag(N_STOREYS, 0),
    }


def run_gravity(p, info, steps=10):
    w = p['floor_load']
    col_weight = CONCRETE_UNIT_WEIGHT * p['col_depth'] ** 2 * p['storey_height']
    ops.timeSeries('Linear', 1)
    ops.pattern('Plain', 1, 1)
    for e in info['beams']:
        ops.eleLoad('-ele', e, '-type', '-beamUniform', -w)
    for floor in range(1, N_STOREYS + 1):
        for line in range(N_BAYS + 1):
            share = 0.5 if floor == N_STOREYS else 1.0
            ops.load(node_tag(floor, line), 0.0, -col_weight * share, 0.0)

    ops.constraints('Plain')
    ops.numberer('RCM')
    ops.system('BandGeneral')
    ops.test('NormDispIncr', 1e-8, 50)
    ops.algorithm('Newton')
    ops.integrator('LoadControl', 1.0 / steps)
    ops.analysis('Static')
    ok = ops.analyze(steps)
    ops.loadConst('-time', 0.0)
    return ok == 0


def base_reactions():
    ops.reactions()
    fx = sum(ops.nodeReaction(node_tag(0, line), 1) for line in range(N_BAYS + 1))
    fy = sum(ops.nodeReaction(node_tag(0, line), 2) for line in range(N_BAYS + 1))
    return fx, fy


def run_modal(n_modes=3):
    # fullGenLapack because most DOFs are massless and Arpack complains
    lam = ops.eigen('-fullGenLapack', n_modes)
    return [2 * math.pi / math.sqrt(x) for x in lam]


def floor_displacements():
    out = []
    for floor in range(N_STOREYS + 1):
        u = [ops.nodeDisp(node_tag(floor, line), 1) for line in range(N_BAYS + 1)]
        out.append(np.mean(u))
    return np.array(out)


def _try_step(control_node, step):
    attempts = [
        ('Newton', [], step),
        ('ModifiedNewton', ['-initial'], step),
        ('KrylovNewton', [], step),
        ('NewtonLineSearch', ['-type', 'Bisection'], step),
        ('Newton', [], step / 4),
        ('KrylovNewton', [], step / 10),
        ('NewtonLineSearch', ['-type', 'Bisection'], step / 20),
    ]
    for algo, args, ds in attempts:
        ops.algorithm(algo, *args)
        ops.integrator('DisplacementControl', control_node, 1, ds)
        n_sub = int(round(step / ds))
        ok = 0
        for _ in range(n_sub):
            ok = ops.analyze(1)
            if ok != 0:
                break
        if ok == 0:
            if algo != 'Newton' or ds != step:
                return 'fallback'
            return 'ok'
    return 'failed'



def run_pushover(p, info, target_drift=0.05, step_drift=0.0002, stop_ratio=0.5):
    """Displacement-controlled pushover with an inverted triangle load
    (F_i proportional to m_i z_i). Stops at the target roof drift, when base
    shear has dropped to stop_ratio * peak, or when every solver fallback fails."""
    H = info['height']
    h = p['storey_height']
    roof_node = info['roof_node']

    ops.timeSeries('Linear', 2)
    ops.pattern('Plain', 2, 2)
    weights = info['floor_weights']
    z = [h * (i + 1) for i in range(N_STOREYS)]
    norm = sum(wi * zi for wi, zi in zip(weights, z))
    for i in range(N_STOREYS):
        f_floor = weights[i] * z[i] / norm
        for line in range(N_BAYS + 1):
            trib = 0.5 if line in (0, N_BAYS) else 1.0
            ops.load(node_tag(i + 1, line), f_floor * trib / N_BAYS, 0.0, 0.0)

    ops.wipeAnalysis()
    ops.constraints('Plain')
    ops.numberer('RCM')
    ops.system('BandGeneral')
    ops.test('NormDispIncr', 1e-6, 100)
    ops.algorithm('Newton')
    step = step_drift * H
    ops.integrator('DisplacementControl', roof_node, 1, step)
    ops.analysis('Static')

    n_steps = int(round(target_drift / step_drift))
    roof, shear, storey = [0.0], [0.0], [np.zeros(N_STOREYS)]
    n_fallback = 0
    status = 'reached_target'
    peak = 0.0
    for _ in range(n_steps):
        res = _try_step(roof_node, step)
        if res == 'failed':
            status = 'nonconverged'
            break
        if res == 'fallback':
            n_fallback += 1
        u = floor_displacements()
        v, _ = base_reactions()
        roof.append(u[-1] / H)
        shear.append(-v)  # reactions oppose the push
        storey.append(np.diff(u) / h)
        peak = max(peak, shear[-1])
        if shear[-1] < stop_ratio * peak and peak > 0:
            status = 'strength_drop'
            break

    return {
        'roof_drift': np.array(roof),
        'base_shear': np.array(shear),
        'storey_drift': np.array(storey),
        'status': status,
        'n_fallback_steps': n_fallback,
    }


def summarise_pushover(curve, total_weight, stop_ratio=0.8):
    rd = curve['roof_drift']
    v = curve['base_shear']
    idr = curve['storey_drift']
    out = {}
    i_peak = int(np.argmax(v))
    vmax = v[i_peak]
    out['vmax_kN'] = vmax
    out['vmax_over_W'] = vmax / total_weight
    out['drift_at_vmax'] = rd[i_peak]

    # Effective stiffness as the secant through 0.6 Vy on the rising branch
    # (ASCE 41-17 style idealisation, here with Vy taken as Vmax, no iteration).
    target = 0.6 * vmax
    j = int(np.argmax(v[:i_peak + 1] >= target))
    if j == 0:
        out['drift_yield'] = np.nan
    else:
        d06 = np.interp(target, [v[j - 1], v[j]], [rd[j - 1], rd[j]])
        out['drift_yield'] = d06 / 0.6
    out['initial_stiffness_kN_per_drift'] = v[1] / rd[1] if len(v) > 1 else np.nan

    # ultimate drift = first point past the peak where V < 0.8 Vmax
    after = np.where(v[i_peak:] < stop_ratio * vmax)[0]
    if len(after):
        k = i_peak + after[0]
        out['drift_ult'] = np.interp(stop_ratio * vmax, [v[k], v[k - 1]], [rd[k], rd[k - 1]])
        out['drift_ult_censored'] = False
    else:
        out['drift_ult'] = rd[-1]
        out['drift_ult_censored'] = True

    out['max_roof_drift_reached'] = rd[-1]
    if rd[-1] >= 0.02:
        idr_at_2 = np.array([np.interp(0.02, rd, idr[:, s]) for s in range(idr.shape[1])])
        out['max_idr_at_2pct'] = idr_at_2.max()
        out['critical_storey_at_2pct'] = int(np.argmax(idr_at_2)) + 1
    else:
        out['max_idr_at_2pct'] = np.nan
        out['critical_storey_at_2pct'] = np.nan
    return out
