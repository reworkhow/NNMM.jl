"""Independent algebra check (NumPy). This does NOT execute the Julia package.
Run: python test/check_observed_likelihood.py
"""
import json
from itertools import product
import numpy as np

rng = np.random.default_rng(915)
R = np.array([[1.4, .6], [.6, .9]])
G = np.array([[.8, -.25], [-.25, 1.1]])
obs = np.array([[1, 0], [1, 1], [0, 1]], dtype=bool)
y = np.array([[.7, 0], [-.1, .8], [0, -.5]])
x = np.array([.3, 1.2, -.4])
Ps = []
for row in obs:
    O = np.flatnonzero(row)
    P = np.zeros((2, 2))
    P[np.ix_(O, O)] = np.linalg.inv(R[np.ix_(O, O)])
    Ps.append(P)
L = sum(xi**2 * P for xi, P in zip(x, Ps))
r = sum(xi * (P @ yi) for xi, P, yi in zip(x, Ps, y))

def loglike(b):
    total = 0.
    for xi, yi, row in zip(x, y, obs):
        O = np.flatnonzero(row)
        e = yi[O] - xi * b[O]
        total -= .5 * e @ np.linalg.solve(R[np.ix_(O, O)], e)
    return total

b = np.array([.2, -.3])
error = abs(loglike(b) - loglike(np.zeros(2)) - (r @ b - .5 * b @ L @ b))
assert error < 1e-12
assert abs(Ps[0][0, 0] - 1 / R[0, 0]) < 1e-12
assert abs(Ps[0][0, 0] - np.linalg.inv(R)[0, 0]) > .1
# Exact integrated posterior over four indicator patterns.
Q = np.linalg.inv(G)
pi = np.array([.35, .65])
patterns = np.array(list(product([0, 1], repeat=2)))
logs, means = [], []
for d in patterns:
    C = Q + L * np.outer(d, d)
    rhs = d * r
    m = np.linalg.solve(C, rhs)
    logs.append(np.where(d, np.log1p(-pi), np.log(pi)).sum()
                + .5 * (rhs @ m - np.linalg.slogdet(C)[1]))
    means.append(d * m)
w = np.exp(logs - np.max(logs)); w /= w.sum()
exact_pip = w @ patterns; exact_mean = w @ means
b = np.zeros(2); a = np.zeros(2)
sum_pip = np.zeros(2); sum_a = np.zeros(2)
for it in range(55000):
    delta = np.zeros(2)
    for k in range(2):
        q = Q[k, k]; mu = b[k] - Q[k] @ b / q
        prec = q + L[k, k]
        rhs = q * mu + r[k] - L[k] @ a + L[k, k] * a[k]
        m = rhs / prec
        logbf = .5 * (np.log(q / prec) + rhs * m - q * mu**2)
        u = rng.random()
        inc = np.log(u) - np.log1p(-u) < np.log1p(-pi[k]) - np.log(pi[k]) + logbf
        b[k] = m + rng.normal() / np.sqrt(prec) if inc else mu + rng.normal() / np.sqrt(q)
        a[k] = b[k] if inc else 0.
        delta[k] = inc
    if it >= 5000:
        sum_pip += delta; sum_a += a
sample_pip = sum_pip / 50000; sample_mean = sum_a / 50000
assert np.max(abs(sample_pip - exact_pip)) < .015
assert np.max(abs(sample_mean - exact_mean)) < .02
# Random block Hessian against an independently stacked observed-row design.
Xs = [rng.normal(size=(3, 2)), rng.normal(size=(3, 2))]
Qrow = np.zeros((4, 4)); rhsrow = np.zeros(4)
Qstack = np.zeros((4, 4)); rhsstack = np.zeros(4)
for i, (P, yi, row) in enumerate(zip(Ps, y, obs)):
    for j in range(2):
        jr = slice(2*j, 2*j+2)
        rhsrow[jr] += Xs[j][i] * (P @ yi)[j]
        for k in range(2):
            kr = slice(2*k, 2*k+2)
            Qrow[jr, kr] += P[j,k] * np.outer(Xs[j][i], Xs[k][i])
    O = np.flatnonzero(row); H = np.zeros((len(O), 4))
    for j, k in enumerate(O):
        H[j, 2*k:2*k+2] = Xs[k][i]
    Pinv = np.linalg.inv(R[np.ix_(O,O)])
    Qstack += H.T @ Pinv @ H
    rhsstack += H.T @ Pinv @ yi[O]
assert np.allclose(Qrow, Qstack)
assert np.allclose(rhsrow, rhsstack)
print(json.dumps(dict(
    scope="Independent equations only; does not execute Julia",
    likelihood_error=error,
    exact_pip=exact_pip.tolist(), coordinate_pip=sample_pip.tolist(),
    exact_effect_mean=exact_mean.tolist(), coordinate_effect_mean=sample_mean.tolist(),
    random_block_hessian_error=float(np.max(abs(Qrow-Qstack))),
    status="passed"), indent=2))
