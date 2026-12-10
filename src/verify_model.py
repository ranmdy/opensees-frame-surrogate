"""Checks on the base frame before trusting 200 runs of it.

1. one-storey portal frame stiffness vs the slope-deflection result in Chopra
2. elastic 3x3 frame periods vs my own direct stiffness + eigen code in numpy
3. fibre sections vs hand calcs (transformed EI, first-yield moment of the beam)
4. gravity equilibrium and the nonlinear model's T1 next to the elastic one

Run from the project root: python src/verify_model.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import openseespy.opensees as ops
import scipy.linalg

sys.path.insert(0, str(Path(__file__).parent))
import frame
from frame import G, N_BAYS, N_STOREYS, node_tag

BASE = dict(storey_height=3.5, bay_width=6.0, col_depth=0.50, beam_depth=0.60,
            fc=35.0, fy=450.0, col_rho=0.020, floor_load=35.0)

report = []


def say(line=''):
    print(line)
    report.append(line)


# 1. portal frame

def portal_stiffness_opensees(h, L, EIc, EIb, E=30e6):
    big_area = 1e3  # axially rigid, as the textbook formula assumes
    ops.wipe()
    ops.model('basic', '-ndm', 2, '-ndf', 3)
    ops.node(1, 0, 0); ops.node(2, L, 0); ops.node(3, 0, h); ops.node(4, L, h)
    ops.fix(1, 1, 1, 1); ops.fix(2, 1, 1, 1)
    ops.geomTransf('Linear', 1)
    ops.element('elasticBeamColumn', 1, 1, 3, big_area, E, EIc / E, 1)
    ops.element('elasticBeamColumn', 2, 2, 4, big_area, E, EIc / E, 1)
    ops.element('elasticBeamColumn', 3, 3, 4, big_area, E, EIb / E, 1)
    ops.timeSeries('Linear', 1)
    ops.pattern('Plain', 1, 1)
    ops.load(3, 1.0, 0, 0)
    ops.constraints('Plain'); ops.numberer('Plain'); ops.system('FullGeneral')
    ops.algorithm('Linear'); ops.integrator('LoadControl', 1.0); ops.analysis('Static')
    ops.analyze(1)
    return 1.0 / ops.nodeDisp(3, 1)


def portal_stiffness_chopra(h, L, EIc, EIb):
    rho = (EIb / L) / (2 * EIc / h)
    return 24 * EIc / h ** 3 * (12 * rho + 1) / (12 * rho + 4)


def check_portal():
    say('1. Portal frame lateral stiffness (Chopra, Dynamics of Structures, ch. 1)')
    say(f'{"rho":>8} {"OpenSees kN/m":>15} {"formula kN/m":>15} {"diff %":>8}')
    h, L, EIc = 3.5, 6.0, 1.0e5
    worst = 0.0
    for rho in [0.0, 0.125, 0.5, 1.0, 4.0, 1e4]:
        EIb = max(rho * 2 * EIc / h * L, 1e-6)
        k_os = portal_stiffness_opensees(h, L, EIc, EIb)
        k_hand = portal_stiffness_chopra(h, L, EIc, EIb)
        diff = 100 * (k_os - k_hand) / k_hand
        worst = max(worst, abs(diff))
        say(f'{rho:8.3g} {k_os:15.1f} {k_hand:15.1f} {diff:8.4f}')
    say(f'worst difference {worst:.2e} %')
    say()
    return worst


# 2. elastic frame, OpenSees vs numpy

def gross_props(p):
    ec = frame.elastic_modulus(p['fc']) * 1000
    bc, hb = p['col_depth'], p['beam_depth']
    col = (ec, bc * bc, bc ** 4 / 12)
    beam = (ec, frame.BEAM_WIDTH * hb, frame.BEAM_WIDTH * hb ** 3 / 12)
    return col, beam


def floor_masses(p):
    col_weight = frame.CONCRETE_UNIT_WEIGHT * p['col_depth'] ** 2 * p['storey_height']
    masses = {}
    for floor in range(1, N_STOREYS + 1):
        for line in range(N_BAYS + 1):
            trib = p['bay_width'] / 2 if line in (0, N_BAYS) else p['bay_width']
            share = 0.5 if floor == N_STOREYS else 1.0
            masses[node_tag(floor, line)] = (p['floor_load'] * trib + col_weight * share) / G
    return masses


def members(p):
    out = []
    for floor in range(N_STOREYS):
        for line in range(N_BAYS + 1):
            out.append(('col', node_tag(floor, line), node_tag(floor + 1, line)))
    for floor in range(1, N_STOREYS + 1):
        for bay in range(N_BAYS):
            out.append(('beam', node_tag(floor, bay), node_tag(floor, bay + 1)))
    return out


def coords(p):
    return {node_tag(f, l): (l * p['bay_width'], f * p['storey_height'])
            for f in range(N_STOREYS + 1) for l in range(N_BAYS + 1)}


def elastic_periods_opensees(p, n_modes=3):
    col, beam = gross_props(p)
    xy = coords(p)
    ops.wipe()
    ops.model('basic', '-ndm', 2, '-ndf', 3)
    for tag, (x, y) in xy.items():
        ops.node(tag, x, y)
    for line in range(N_BAYS + 1):
        ops.fix(node_tag(0, line), 1, 1, 1)
    ops.geomTransf('Linear', 1)
    for i, (kind, a, b) in enumerate(members(p), start=1):
        E, A, I = col if kind == 'col' else beam
        ops.element('elasticBeamColumn', i, a, b, A, E, I, 1)
    for tag, m in floor_masses(p).items():
        ops.mass(tag, m, 0.0, 0.0)
    lam = ops.eigen('-fullGenLapack', n_modes)
    return [2 * math.pi / math.sqrt(x) for x in lam]


def element_stiffness(E, A, I, x1, y1, x2, y2):
    L = math.hypot(x2 - x1, y2 - y1)
    c, s = (x2 - x1) / L, (y2 - y1) / L
    a, b = E * A / L, E * I / L ** 3
    k = np.array([
        [a, 0, 0, -a, 0, 0],
        [0, 12 * b, 6 * b * L, 0, -12 * b, 6 * b * L],
        [0, 6 * b * L, 4 * b * L * L, 0, -6 * b * L, 2 * b * L * L],
        [-a, 0, 0, a, 0, 0],
        [0, -12 * b, -6 * b * L, 0, 12 * b, -6 * b * L],
        [0, 6 * b * L, 2 * b * L * L, 0, -6 * b * L, 4 * b * L * L],
    ])
    t = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    T = scipy.linalg.block_diag(t, t)
    return T.T @ k @ T


def elastic_periods_numpy(p, n_modes=3):
    col, beam = gross_props(p)
    xy = coords(p)
    free = [t for t in xy if t > node_tag(0, N_BAYS)]
    index = {t: i for i, t in enumerate(free)}
    n = 3 * len(free)
    K = np.zeros((n, n))
    for kind, a, b in members(p):
        E, A, I = col if kind == 'col' else beam
        ke = element_stiffness(E, A, I, *xy[a], *xy[b])
        dofs = []
        for node in (a, b):
            dofs += [3 * index[node] + j if node in index else None for j in range(3)]
        for i, di in enumerate(dofs):
            for j, dj in enumerate(dofs):
                if di is not None and dj is not None:
                    K[di, dj] += ke[i, j]
    masses = floor_masses(p)
    m_dofs = [3 * index[t] for t in free]
    o_dofs = [d for d in range(n) if d not in m_dofs]
    # static condensation onto the massed horizontal DOFs
    Kmm = K[np.ix_(m_dofs, m_dofs)]
    Kmo = K[np.ix_(m_dofs, o_dofs)]
    Koo = K[np.ix_(o_dofs, o_dofs)]
    Kc = Kmm - Kmo @ np.linalg.solve(Koo, Kmo.T)
    M = np.diag([masses[t] for t in free])
    w2 = scipy.linalg.eigh(Kc, M, eigvals_only=True)
    return [2 * math.pi / math.sqrt(x) for x in sorted(w2)[:n_modes]]


def check_elastic_frame():
    say('2. Elastic 3-storey 3-bay frame, gross concrete sections, lumped horizontal mass')
    t_os = elastic_periods_opensees(BASE)
    t_np = elastic_periods_numpy(BASE)
    say(f'{"mode":>5} {"OpenSees s":>12} {"numpy DSM s":>12} {"diff %":>8}')
    worst = 0.0
    for i, (a, b) in enumerate(zip(t_os, t_np), start=1):
        d = 100 * (a - b) / b
        worst = max(worst, abs(d))
        say(f'{i:5d} {a:12.4f} {b:12.4f} {d:8.4f}')
    hn = N_STOREYS * BASE['storey_height']
    ta = 0.0466 * hn ** 0.9
    say(f'for context, ASCE 7-22 approximate period Ta = Ct hn^x = {ta:.3f} s (RC moment frame)')
    say()
    return t_os, worst


# 3. fibre sections

def moment_curvature(builder, axial, kappa_max, n=400):
    """Returns curvature, moment, axial strain at the centroid.
    axial > 0 is compression."""
    ops.wipe()
    ops.model('basic', '-ndm', 2, '-ndf', 3)
    frame.define_materials(BASE['fc'], BASE['fy'])
    builder()
    ops.node(1, 0, 0); ops.node(2, 0, 0)
    ops.fix(1, 1, 1, 1); ops.fix(2, 0, 1, 0)
    ops.element('zeroLengthSection', 1, 1, 2, 1)
    ops.constraints('Plain'); ops.numberer('Plain'); ops.system('BandGeneral')
    ops.test('NormDispIncr', 1e-10, 50); ops.algorithm('Newton')
    ops.timeSeries('Constant', 1)
    ops.pattern('Plain', 1, 1)
    ops.load(2, -axial, 0, 0)
    ops.integrator('LoadControl', 0.0)
    ops.analysis('Static')
    ops.analyze(1)
    ops.timeSeries('Linear', 2)
    ops.pattern('Plain', 2, 2)
    ops.load(2, 0, 0, 1.0)
    ops.integrator('DisplacementControl', 2, 3, kappa_max / n)
    k, m, e0 = [0.0], [0.0], [ops.nodeDisp(2, 1)]
    for _ in range(n):
        if ops.analyze(1) != 0:
            break
        k.append(ops.nodeDisp(2, 3))
        m.append(ops.getLoadFactor(2))
        e0.append(ops.nodeDisp(2, 1))
    return np.array(k), np.array(m), np.array(e0)


def check_sections():
    say('3. Fibre sections against hand calcs')
    fc, fy = BASE['fc'] * 1000, BASE['fy'] * 1000
    ec = frame.elastic_modulus(BASE['fc']) * 1000
    n_mod = frame.ES / ec
    cover = frame.COVER

    # column: transformed gross EI under a small axial load (section stays in compression)
    bc = BASE['col_depth']
    as_tot = BASE['col_rho'] * bc * bc
    yc = bc / 2 - cover
    i_tr = bc ** 4 / 12 + (n_mod - 1) * (2 * 3 / 8 * as_tot) * yc ** 2
    ei_hand = ec * i_tr
    P = 0.05 * bc * bc * fc

    def col_builder():
        frame.rect_section(1, bc, bc, 3 / 8 * as_tot, 3 / 8 * as_tot, 2 / 8 * as_tot)

    k, m, _ = moment_curvature(col_builder, P, 1e-4, n=50)
    ei_os = m[1] / k[1]
    say(f'column {bc:.2f} m square, rho {BASE["col_rho"]:.3f}, P = 0.05 Ag fc')
    say(f'  initial EI: OpenSees {ei_os:,.0f}   transformed section Ec*Itr {ei_hand:,.0f} kN m2'
        f'   diff {100 * (ei_os - ei_hand) / ei_hand:.2f} %')

    # beam: first yield of the bottom steel, cracked elastic section (Park & Paulay 1975)
    hb, b = BASE['beam_depth'], frame.BEAM_WIDTH
    d = hb - cover
    d_top = cover
    As = frame.BEAM_BOT_RATIO * b * d
    As_c = frame.BEAM_TOP_RATIO * b * d
    # neutral axis depth from first moment of the cracked transformed section
    qa = b / 2
    qb = n_mod * As + (n_mod - 1) * As_c
    qc = -(n_mod * As * d + (n_mod - 1) * As_c * d_top)
    kd = (-qb + math.sqrt(qb ** 2 - 4 * qa * qc)) / (2 * qa)
    i_cr = b * kd ** 3 / 3 + n_mod * As * (d - kd) ** 2 + (n_mod - 1) * As_c * (kd - d_top) ** 2
    phi_y_hand = fy / frame.ES / (d - kd)
    my_hand = ec * i_cr * phi_y_hand
    conc_ratio = ec * phi_y_hand * kd / fc

    def beam_builder():
        frame.rect_section(1, hb, b, As_c, As)

    k, m, e0 = moment_curvature(beam_builder, 0.0, 3 * phi_y_hand, n=600)
    y_bar = -(hb / 2 - cover)
    steel_strain = e0 - y_bar * k
    j = int(np.argmax(steel_strain >= fy / frame.ES))
    phi_y_os = np.interp(fy / frame.ES, steel_strain[j - 1:j + 1], k[j - 1:j + 1])
    my_os = np.interp(phi_y_os, k, m)
    say(f'beam {b:.2f} x {hb:.2f} m, bottom As {As * 1e6:.0f} mm2, top As {As_c * 1e6:.0f} mm2')
    say(f'  first-yield curvature: OpenSees {phi_y_os:.5f}  hand {phi_y_hand:.5f} 1/m'
        f'   diff {100 * (phi_y_os - phi_y_hand) / phi_y_hand:.2f} %')
    say(f'  first-yield moment:    OpenSees {my_os:.1f}  hand {my_hand:.1f} kN m'
        f'   diff {100 * (my_os - my_hand) / my_hand:.2f} %')
    say(f'  extreme fibre concrete stress at yield (linear estimate) = {conc_ratio:.2f} fc')
    say()


# 4. nonlinear model: gravity equilibrium and initial period

def check_nonlinear(t_elastic):
    say('4. Nonlinear fibre model, base case')
    info = frame.build_frame(BASE)
    ok = frame.run_gravity(BASE, info)
    _, ry = frame.base_reactions()
    w_total = info['total_weight']
    say(f'  gravity converged: {ok}; sum of vertical reactions {ry:.1f} kN vs applied {w_total:.1f} kN'
        f' (diff {100 * (ry - w_total) / w_total:.4f} %)')
    t_nl = frame.run_modal(3)
    say('  periods after gravity (tangent stiffness): ' + ', '.join(f'{t:.4f}' for t in t_nl) + ' s')
    say(f'  T1 nonlinear / T1 elastic gross = {t_nl[0] / t_elastic[0]:.3f}')
    curve = frame.run_pushover(BASE, info)
    summary = frame.summarise_pushover(curve, w_total)
    say(f'  pushover status: {curve["status"]}, fallback steps {curve["n_fallback_steps"]}')
    for key, val in summary.items():
        say(f'    {key}: {val:.4g}' if isinstance(val, float) else f'    {key}: {val}')
    say()
    return curve


# 5. plastic mechanism estimate of the base shear capacity

def beam_mn(as_tension, b, d, fc, fy):
    # ACI rectangular stress block, compression steel ignored
    a = as_tension * fy / (0.85 * fc * b)
    return as_tension * fy * (d - a / 2)


def column_mp(axial):
    bc = BASE['col_depth']
    as_tot = BASE['col_rho'] * bc * bc

    def builder():
        frame.rect_section(1, bc, bc, 3 / 8 * as_tot, 3 / 8 * as_tot, 2 / 8 * as_tot)

    _, m, _ = moment_curvature(builder, axial, 0.08, n=400)
    return m.max()


def check_mechanism(vmax_pushover):
    say('5. Plastic mechanism (upper bound) vs pushover peak')
    fc, fy = BASE['fc'] * 1000, BASE['fy'] * 1000
    h, L, w = BASE['storey_height'], BASE['bay_width'], BASE['floor_load']
    b, d = frame.BEAM_WIDTH, BASE['beam_depth'] - frame.COVER
    m_neg = beam_mn(frame.BEAM_TOP_RATIO * b * d, b, d, fc, fy)
    m_pos = beam_mn(frame.BEAM_BOT_RATIO * b * d, b, d, fc, fy)
    say(f'  beam Mn- = {m_neg:.0f} kN m, Mn+ = {m_pos:.0f} kN m (ACI stress block)')

    col_w = frame.CONCRETE_UNIT_WEIGHT * BASE['col_depth'] ** 2 * h

    def axial(storey, interior):
        # gravity axial force at the bottom of columns in this storey (1 = ground)
        floors_above = N_STOREYS - storey + 1
        trib = L if interior else L / 2
        return floors_above * (w * trib + col_w)

    weights = []
    for floor in range(1, N_STOREYS + 1):
        share = 0.5 if floor == N_STOREYS else 1.0
        weights.append(w * L * N_BAYS + (N_BAYS + 1) * col_w * share)
    z = np.array([h * (i + 1) for i in range(N_STOREYS)])
    wz = np.array(weights) * z
    f_shape = wz / wz.sum()

    mp = {}
    for s in range(1, N_STOREYS + 1):
        mp[s] = 2 * column_mp(axial(s, False)) + (N_BAYS - 1) * column_mp(axial(s, True))
    say('  sum of column Mp per storey (fibre section, gravity axial): '
        + ', '.join(f'storey {s}: {v:.0f}' for s, v in mp.items()) + ' kN m')

    # beam sway: hinges at every beam end plus column bases
    internal = N_STOREYS * N_BAYS * (m_neg + m_pos) + mp[1]
    v_beam = internal / (f_shape * z).sum()
    say(f'  beam-sway mechanism V = {v_beam:.0f} kN')
    v_storey = {}
    for s in range(1, N_STOREYS + 1):
        v_storey[s] = 2 * mp[s] / (h * f_shape[s - 1:].sum())
        say(f'  storey {s} column-sway mechanism V = {v_storey[s]:.0f} kN')
    v_min = min([v_beam] + list(v_storey.values()))
    say(f'  lowest mechanism {v_min:.0f} kN, pushover peak {vmax_pushover:.0f} kN,'
        f' ratio {vmax_pushover / v_min:.3f}')
    say()


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    check_portal()
    t_el, _ = check_elastic_frame()
    check_sections()
    curve = check_nonlinear(t_el)
    check_mechanism(curve["base_shear"].max())
    (root / 'notes' / 'verification_output.txt').write_text('\n'.join(report) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(100 * curve['roof_drift'], curve['base_shear'], 'k-', lw=1.2)
    ax.set_xlabel('roof drift (%)')
    ax.set_ylabel('base shear (kN)')
    ax.set_title('base case pushover')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / 'figures' / 'base_case_pushover.png', dpi=150)
