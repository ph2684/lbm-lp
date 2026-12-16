"""Exact check of the steady channel solution, Eq. (7) of the paper (Appendix B).

Solves the steady D2Q9 BGK update with Guo forcing and half-way bounce-back,
linearized in the force F, exactly in rational arithmetic with tau symbolic,
for H = 3, 4, 5 fluid nodes, and prints u_j minus Eq. (7) (expected: all zero).

    uv run --no-project --with sympy python paper/scripts/slip_check.py
"""
import sympy as sp
tau, F = sp.symbols('tau F', positive=True)
w = [sp.Rational(4,9)]+[sp.Rational(1,9)]*4+[sp.Rational(1,36)]*4
c = [(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1)]
opp = [c.index((-a,-b)) for a,b in c]
om = 1/tau
def solve(H):
    g = sp.symbols(f'g0:{9*H}')
    G = lambda i,j: g[9*j+i]
    eqs=[]
    post={}
    for j in range(H):
        rho = sum(G(i,j) for i in range(9))  # deviation of density
        jx = sum(c[i][0]*G(i,j) for i in range(9)) + F/2
        jy = sum(c[i][1]*G(i,j) for i in range(9))
        for i in range(9):
            feq = w[i]*(rho + 3*(c[i][0]*jx + c[i][1]*jy))
            S = w[i]*3*c[i][0]*F
            post[(i,j)] = G(i,j) - om*(G(i,j)-feq) + (1-om/2)*S
    for j in range(H):
        for i in range(9):
            src = j - c[i][1]
            if 0 <= src < H: val = post[(i,src)]
            else: val = post[(opp[i], j)]
            eqs.append(sp.Eq(G(i,j), val))
    eqs[0] = sp.Eq(sum(g), 0)  # fix mass (replace one redundant equation)
    sol = sp.solve(eqs, g, dict=True)[0]
    nu = (tau - sp.Rational(1,2))/3
    out=[]
    for j in range(H):
        ux = sp.simplify(sum(c[i][0]*sol[G(i,j)] for i in range(9)) + F/2)
        y = j + sp.Rational(1,2)
        Lam = (tau-sp.Rational(1,2))**2
        pred = F/(2*nu)*y*(H-y) + F*(16*Lam-3)/(24*nu)
        out.append(sp.simplify(ux - pred))
    return out
for H in (3,4,5):
    print(H, solve(H))
