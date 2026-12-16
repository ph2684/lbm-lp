"""v13 drift: ``_colz``, the column kernel ``v11_controls._colx`` with finer operation-group masks and an optional
compensated store (notes/v13-drift-prereg.md).

``_colx`` is not changed.  ``_colz`` performs the same operations in the same order with the same SR draws; with
``mask`` in {1..7} (the coarse groups EQ, REL, STO of ``_colx``) it is bit-identical to ``_colx``
(``tests/test_v13_drift_colz.py``).  The bit EQ (1) stands for SUM | DIV | U2 | PR:

* SUM: the moment sums m, j_x, j_y
* DIV: R = 36 + m, drho = m / 36, rho = R / 36, u = j / R
* U2:  the u^2 terms (u_x u_x, u_y u_y, their sum, c15 u^2; moment path: t3, meq_e, meq_eps, meq_pxx)
* PR:  the rest of the polynomial (c = c_x u_x + c_y u_y, c45 c, + 3, * c, - b, rho P, drho +, K *; moment path:
       u_x u_y and meq_pxy)
* REL (2), STO (4): as in ``_colx``
* CST (128): compensated store (a diagnostic): the stored populations are rounded in the order 0, 1, 3, 5, 6, 7, 8,
  then the y-momentum of their store rounding errors r = sum_i c_iy (v_i - fl(v_i)) is added half to v_2 and minus
  half to v_4 before those two are rounded, so the node's j_y (and mass, j_x) are those of the unrounded values up to
  the rounding of G_2 and G_4.  Only the population-store paths (coll 0, 2, 3, 4).
"""
from __future__ import annotations

import numba as nb
import numpy as np

from v11_controls import _r, _ra

SUM, DIV, U2, PR, CST = 8, 16, 32, 64, 128
EQALL = SUM | DIV | U2 | PR


@nb.njit(cache=True)
def _cstore(g, r, y, NY, stb, sti, fm, sr, st, cy):
    """Compensated store of the nine values stb[i] + sti[i] (see the module docstring)."""
    res = 0.0
    for i in (0, 1, 3, 5, 6, 7, 8):
        v = _ra(stb[i], sti[i], fm, sr, st, 1)
        res += cy[i] * ((stb[i] + sti[i]) - v)
        g[i, r, (y + cy[i]) % NY] = v
    g[2, r, (y + 1) % NY] = _r(stb[2] + sti[2] + 0.5 * res, fm, sr, st, 1)
    g[4, r, (y - 1) % NY] = _r(stb[4] + sti[4] - 0.5 * res, fm, sr, st, 1)


@nb.njit(cache=True, error_model="numpy")
def _colz(f, g, nsteps, fm, sr, st, K, sigma, sigma_m, c45, c15, qmode, coll, mask, M, NM, ODD, MI):
    """``v11_controls._colx`` with the finer masks of the module docstring."""
    nR, NY = f.shape[1], f.shape[2]
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    opp = (0, 3, 4, 1, 2, 7, 8, 5, 6)
    c3 = 3.0
    if mask & 1:
        mask = mask | EQALL
    osum, odiv, ou2, opr = (mask >> 3) & 1, (mask >> 4) & 1, (mask >> 5) & 1, (mask >> 6) & 1
    orl, osto, cst = (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 7) & 1
    fi = np.empty(9)
    feq = np.empty(9)
    neq = np.empty(9)
    mom = np.empty(9)
    meq = np.empty(9)
    bk = np.empty(9)
    stb = np.empty(9)
    sti = np.empty(9)
    trt = sigma_m >= 0.0
    lin = c45 == 0.0 and c15 == 0.0
    kb = 2.0 if coll == 2 else 1.0
    for t in range(nsteps):
        for r in range(nR):
            for y in range(NY):
                for i in range(9):
                    fi[i] = f[i, r, y]
                m = fi[0]
                for i in range(1, 9):
                    m = _ra(m, fi[i], fm, sr, st, osum)
                jx = fi[1]
                jx = _ra(jx, -fi[3], fm, sr, st, osum)
                jx = _ra(jx, fi[5], fm, sr, st, osum)
                jx = _ra(jx, -fi[6], fm, sr, st, osum)
                jx = _ra(jx, -fi[7], fm, sr, st, osum)
                jx = _ra(jx, fi[8], fm, sr, st, osum)
                jy = fi[2]
                jy = _ra(jy, -fi[4], fm, sr, st, osum)
                jy = _ra(jy, fi[5], fm, sr, st, osum)
                jy = _ra(jy, fi[6], fm, sr, st, osum)
                jy = _ra(jy, -fi[7], fm, sr, st, osum)
                jy = _ra(jy, -fi[8], fm, sr, st, osum)
                if coll == 1 or coll >= 3:
                    for k in (1, 2, 4, 6, 7, 8):
                        acc = 0.0
                        first = True
                        for i in range(9):
                            if M[k, i] != 0.0:
                                if first:
                                    acc = M[k, i] * fi[i]
                                    first = False
                                else:
                                    acc = _ra(acc, M[k, i] * fi[i], fm, sr, st, orl)
                        mom[k] = acc
                    mom[0], mom[3], mom[5] = m, jx, jy
                    R = _ra(36.0, m, fm, sr, st, odiv)
                    ux = _r(jx / R, fm, sr, st, odiv)
                    uy = _r(jy / R, fm, sr, st, odiv)
                    uxx = _r(ux * ux, fm, sr, st, ou2)
                    uyy = _r(uy * uy, fm, sr, st, ou2)
                    if lin:
                        meq[1], meq[2], meq[7], meq[8] = -2.0 * m, m, 0.0, 0.0
                    else:
                        usq = _ra(uxx, uyy, fm, sr, st, ou2)
                        t3 = _r(3.0 * _r(R * usq, fm, sr, st, ou2), fm, sr, st, ou2)
                        meq[1] = _ra(t3, -2.0 * m, fm, sr, st, ou2)
                        meq[2] = _ra(m, -t3, fm, sr, st, ou2)
                        meq[7] = _r(R * _ra(uxx, -uyy, fm, sr, st, ou2), fm, sr, st, ou2)
                        meq[8] = _r(R * _r(ux * uy, fm, sr, st, opr), fm, sr, st, opr)
                    meq[4], meq[6] = -jx, -jy
                    if coll >= 3:
                        for k in (1, 2, 4, 6, 7, 8):
                            s = sigma_m if (trt and ODD[k] == 1) else sigma
                            nk = _ra(mom[k], -meq[k], fm, sr, st, orl)
                            mom[k] = _ra(_r(s * nk, fm, sr, st, orl), -2.0 * nk, fm, sr, st, orl)
                            if coll == 4:
                                bk[k] = _r(mom[k] / NM[k], fm, sr, st, orl)
                        for i in range(9):
                            acc = 0.0
                            first = True
                            for k in (1, 2, 4, 6, 7, 8):
                                if M[k, i] != 0.0:
                                    if coll == 4:
                                        term = M[k, i] * bk[k]
                                    else:
                                        term = _r(MI[i, k] * mom[k], fm, sr, st, orl)
                                    if first:
                                        acc = term
                                        first = False
                                    else:
                                        acc = _ra(acc, term, fm, sr, st, orl)
                            if cst:
                                stb[i], sti[i] = fi[i], acc
                            else:
                                g[i, r, (y + cy[i]) % NY] = _ra(fi[i], acc, fm, sr, st, osto)
                        if cst:
                            _cstore(g, r, y, NY, stb, sti, fm, sr, st, cy)
                        continue
                    for k in (1, 2, 4, 6, 7, 8):
                        s = sigma_m if (trt and ODD[k] == 1) else sigma
                        nk = _ra(mom[k], -meq[k], fm, sr, st, orl)
                        v = _ra(_r(s * nk, fm, sr, st, orl), -nk, fm, sr, st, orl)
                        mom[k] = _ra(meq[k], v, fm, sr, st, orl)
                    for k in range(9):
                        bk[k] = _r(mom[k] / NM[k], fm, sr, st, orl)
                    for i in range(9):
                        acc = 0.0
                        first = True
                        last = 8
                        while M[last, i] == 0.0:
                            last -= 1
                        for k in range(9):
                            if M[k, i] != 0.0:
                                if first:
                                    acc = M[k, i] * bk[k]
                                    first = False
                                else:
                                    acc = _ra(acc, M[k, i] * bk[k], fm, sr, st, osto if k == last else orl)
                        g[i, r, (y + cy[i]) % NY] = acc
                    continue
                R = _ra(36.0, m, fm, sr, st, odiv)
                drho = _r(m / 36.0, fm, sr, st, odiv)
                rho = _r(R / 36.0, fm, sr, st, odiv)
                ux = _r(jx / R, fm, sr, st, odiv)
                uy = _r(jy / R, fm, sr, st, odiv)
                usq = _ra(_r(ux * ux, fm, sr, st, ou2), _r(uy * uy, fm, sr, st, ou2), fm, sr, st, ou2)
                b = _r(c15 * usq, fm, sr, st, ou2)
                for i in range(9):
                    if cx[i] == 0:
                        c = cy[i] * uy
                    elif cy[i] == 0:
                        c = cx[i] * ux
                    else:
                        c = _ra(cx[i] * ux, cy[i] * uy, fm, sr, st, opr)
                    if qmode == 0:
                        a = _ra(_r(c45 * c, fm, sr, st, opr), c3, fm, sr, st, opr)
                        a = _r(a * c, fm, sr, st, opr)
                        P = _ra(a, -b, fm, sr, st, opr)
                    else:
                        aq = _r(_r(c45 * c, fm, sr, st, opr) * c, fm, sr, st, opr)
                        P = _ra(_r(c3 * c, fm, sr, st, opr), _ra(aq, -b, fm, sr, st, opr), fm, sr, st, opr)
                    feq[i] = _r(K[i] * _ra(drho, _r(rho * P, fm, sr, st, opr), fm, sr, st, opr), fm, sr, st, opr)
                for i in range(9):
                    neq[i] = _ra(fi[i], -feq[i], fm, sr, st, orl)
                if coll == 2:
                    dm = neq[0]
                    for i in range(1, 9):
                        dm = _ra(dm, neq[i], fm, sr, st, orl)
                    dx = neq[1]
                    dx = _ra(dx, -neq[3], fm, sr, st, orl)
                    dx = _ra(dx, neq[5], fm, sr, st, orl)
                    dx = _ra(dx, -neq[6], fm, sr, st, orl)
                    dx = _ra(dx, -neq[7], fm, sr, st, orl)
                    dx = _ra(dx, neq[8], fm, sr, st, orl)
                    dy = neq[2]
                    dy = _ra(dy, -neq[4], fm, sr, st, orl)
                    dy = _ra(dy, neq[5], fm, sr, st, orl)
                    dy = _ra(dy, neq[6], fm, sr, st, orl)
                    dy = _ra(dy, -neq[7], fm, sr, st, orl)
                    dy = _ra(dy, -neq[8], fm, sr, st, orl)
                    pm = _r(dm / 36.0, fm, sr, st, orl)
                    px = _r(dx / 12.0, fm, sr, st, orl)
                    py = _r(dy / 12.0, fm, sr, st, orl)
                    for i in range(9):
                        if cx[i] == 0:
                            cp = cy[i] * py
                        elif cy[i] == 0:
                            cp = cx[i] * px
                        else:
                            cp = _ra(cx[i] * px, cy[i] * py, fm, sr, st, orl)
                        mom[i] = _ra(neq[i], -_r(K[i] * _ra(pm, cp, fm, sr, st, orl), fm, sr, st, orl), fm, sr,
                                     st, orl)
                    for i in range(9):
                        neq[i] = mom[i]
                        feq[i] = fi[i]
                for i in range(9):
                    if trt:
                        sp = _r(0.5 * _ra(neq[i], neq[opp[i]], fm, sr, st, orl), fm, sr, st, orl)
                        am = _r(0.5 * _ra(neq[i], -neq[opp[i]], fm, sr, st, orl), fm, sr, st, orl)
                        vs = _ra(_r(sigma * sp, fm, sr, st, orl), -kb * sp, fm, sr, st, orl)
                        va = _ra(_r(sigma_m * am, fm, sr, st, orl), -kb * am, fm, sr, st, orl)
                        w = _ra(vs, va, fm, sr, st, orl)
                    else:
                        w = _ra(_r(sigma * neq[i], fm, sr, st, orl), -kb * neq[i], fm, sr, st, orl)
                    if cst:
                        stb[i], sti[i] = feq[i], w
                    else:
                        g[i, r, (y + cy[i]) % NY] = _ra(feq[i], w, fm, sr, st, osto)
                if cst:
                    _cstore(g, r, y, NY, stb, sti, fm, sr, st, cy)
        for i in range(9):
            for r in range(nR):
                for y in range(NY):
                    f[i, r, y] = g[i, r, y]
    return nsteps
