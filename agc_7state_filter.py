"""
7-state filter for estimating FDI attacks in a two-area AGC system.

The control centre calculates the two integral-control states itself, so they are
KNOWN INPUTS here and only the seven physical states are estimated. All error
modes decay and the LMI is feasible:

    x = [f1, Pt1, Pg1, f2, Pt2, Pg2, Ptie]
    dx/dt = A x + A_I I + B u + D1 w
    y     = C x + W a + D2 w          y = [Ptie, f1, f2],  a = [a_f1, a_f2, a_Ptie]

With all three measurements open to attack, W is square and invertible, and the
filter equations have exactly one solution (taking J = I):

    dz/dt = A z + A_I I + B u,        a_hat = W^-1 (y - C z)

The error eigenvalues are those of A (stable). The filter is therefore a model
run in parallel with the grid: THE MEASUREMENTS DO NOT CORRECT THE STATE, so an
error in the load u appears as a false attack. See `python agc_7state_filter.py`.

Needs numpy, scipy, matplotlib and cvxpy.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import cont2discrete

TS = 0.01                                   # sampling time [s]


def agc_model():
    """Continuous two-area AGC system with states x and the integrals I1, I2."""
    Ps = 2.0
    R1, R2 = 0.05, 0.0625
    D1, D2 = 0.6, 0.3
    H1, H2 = 5.0, 4.0
    Tg1, Tg2 = 0.2, 0.3
    Tt1, Tt2 = 0.5, 0.6
    K1, K2 = 0.3, 0.3
    B1 = 20.6                               # D1 + 1/R1
    B2 = 16.3                               # D2 + 1/R2
    A = np.array([
        [-D1/(2*H1), 1/(2*H1), 0, 0, 0, 0, -1/(2*H1), 0, 0],
        [0, -1/Tt1, 1/Tt1, 0, 0, 0, 0, 0, 0],
        [-1/(R1*Tg1), 0, -1/Tg1, 0, 0, 0, 0, 1/Tg1, 0],
        [0, 0, 0, -D2/(2*H2), 1/(2*H2), 0, 1/(2*H2), 0, 0],
        [0, 0, 0, 0, -1/Tt2, 1/Tt2, 0, 0, 0],
        [0, 0, 0, -1/(R2*Tg2), 0, -1/Tg2, 0, 0, 1/Tg2],
        [Ps, 0, 0, -Ps, 0, 0, 0, 0, 0],
        [-K1*B1, 0, 0, 0, 0, 0, -K1, 0, 0],
        [0, 0, 0, -K2*B2, 0, 0, K2, 0, 0],
    ])
    B = np.zeros((9, 2))
    B[0, 0], B[3, 1] = -1/(2*H1), -1/(2*H2)
    V = np.zeros((9, 3))                    # how the attack enters the integrals
    V[7], V[8] = [-K1*B1, 0, -K1], [0, -K2*B2, K2]
    C = np.zeros((3, 9))
    C[0, 6] = C[1, 0] = C[2, 3] = 1.0
    W = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    return A, B, V, C, W


A9, B9, V9, C9, W = agc_model()
A, A_I, B, C = A9[:7, :7], A9[:7, 7:], B9[:7], C9[:, :7]
W_INV = np.linalg.inv(W)
K_AGC = A9[7:, :7] @ np.linalg.pinv(C)      # dI/dt = K_AGC @ y
LOAD = np.array([0.0, -0.1])                # load step in areas 1 and 2 [p.u.]


# -------------------------------------------------------------------- LMI and bound
def noise_model(kind):
    """'shared': one noise signal in every state and output. 'independent': one each."""
    if kind == "shared":
        return np.ones((7, 1)), np.ones((3, 1))
    return np.hstack([np.eye(7), np.zeros((7, 3))]), np.hstack([np.zeros((3, 7)), np.eye(3)])


def error_system(kind):
    """error' = A e - D1 w,  estimation error = K e + L D2 w."""
    D1, D2 = noise_model(kind)
    K = np.vstack([np.eye(7), -W_INV @ C])
    L = np.vstack([np.zeros((7, 3)), W_INV])
    return A, -D1, K, L @ D2


def solve_lmi(kind="shared", delta=None):
    """Smallest delta for which the LMI holds (delta=None), or t_min for a given delta."""
    import cvxpy as cp
    E, Bn, K, Dn = error_system(kind)
    m, q = Bn.shape[1], K.shape[0]
    P = cp.Variable((7, 7), symmetric=True)
    s = cp.Variable()
    g = s if delta is None else delta**2
    lmi = cp.bmat([[P @ E + E.T @ P, P @ Bn, K.T],
                   [Bn.T @ P, -g * np.eye(m), Dn.T],
                   [K, Dn, -np.eye(q)]])
    lmi = (lmi + lmi.T) / 2
    n = 7 + m + q
    bound = cp.norm(P, "fro") <= 1e6
    if delta is None:
        cp.Problem(cp.Minimize(s), [lmi << 0, P >> 0, bound]).solve(solver=cp.CLARABEL)
        return float(np.sqrt(s.value))
    cp.Problem(cp.Minimize(s), [lmi << s * np.eye(n), P >> -s * np.eye(7), s >= -1, bound]).solve(solver=cp.CLARABEL)
    return float(s.value)


def peak_gain(kind="shared"):
    """H-infinity norm from a frequency sweep, independent of the LMI."""
    E, Bn, K, Dn = error_system(kind)
    w = np.r_[0, np.logspace(-3, 3, 6001)]
    return max(np.linalg.norm(K @ np.linalg.solve(1j * x * np.eye(7) - E, Bn) + Dn, 2) for x in w)


# -------------------------------------------------------------------------- filters
Ad, _Bd = cont2discrete((A, np.hstack([B, A_I]), C, np.zeros((3, 4))), TS)[:2]
Bd, A_Id = _Bd[:, :2], _Bd[:, 2:]


def filter7(y, integral, load=LOAD):
    """Attack estimate (3 x N). `integral[:, k]` is the mean integral output over step k."""
    z, out = np.zeros(7), np.zeros((3, y.shape[1]))
    for k in range(y.shape[1]):
        if k:
            z = Ad @ z + Bd @ load + A_Id @ integral[:, k]
        out[:, k] = W_INV @ (y[:, k] - C @ z)
    return out


# ---------------------------------------------------------------------- simulations
def attacks():
    """name -> function(time, state) returning [a_f1, a_f2, a_Ptie]."""
    return {
        "ramp on f2": lambda t, x: [0, 1e-4 * t, 0],
        "ramp on f1 + pulse on Ptie": lambda t, x: [1e-4 * t, 0, 0.01 * (10 <= t < 20)],
        "step + sine on f1": lambda t, x: [0.01 + 0.005 * np.sin(t) * (t > 10), 0, 0],
        "state-dependent on f2": lambda t, x: [0, 0.33 * x[3] * (t >= 20), 0],
        "no attack": lambda t, x: [0, 0, 0],
    }


def simulate(attack, load=LOAD, x0=None, seconds=30, seed=0):
    """Attacked AGC system. Returns states, outputs, attack."""
    n = round(seconds / TS)
    rng = np.random.default_rng(seed)
    noise = lambda c: (5e-7 * rng.standard_normal((n, c)) + 9.75e-7 * rng.random((n, c))) / 4
    w, v = noise(9), noise(3)
    w[:, 7:] = 0                           # the controller integrates without process noise
    F, G = cont2discrete((A9, np.hstack([B9, V9]), C9, np.zeros((3, 5))), TS)[:2]
    x, a = np.zeros((9, n)), np.zeros((3, n))
    x[:, 0] = 0 if x0 is None else x0
    a[:, 0] = attack(0.0, x[:, 0])
    for k in range(1, n):
        a[:, k] = attack(k * TS, x[:, k - 1])
        x[:, k] = F @ x[:, k - 1] + G @ np.r_[load, a[:, k]] + w[k]
    return x, C9 @ x + W @ a + v.T, a


def estimate(x, y, load=LOAD):
    """Run the filter. It receives the controller integrals x[7:9]."""
    integral = x[7:].copy()
    integral[:, 1:] = (x[7:, 1:] + x[7:, :-1]) / 2
    return filter7(y, integral, load)


def closed_loop(attack, compensate, load=LOAD, assumed_load=LOAD, seconds=60):
    """Real-time mitigation: the controller integrates y minus the current attack estimate."""
    n = round(seconds / TS)
    x, z, i = np.zeros(7), np.zeros(7), np.zeros(2)
    out = np.zeros((7, n))
    for k in range(n):
        a = W @ np.asarray(attack(k * TS, x), float)
        y = C @ x + a
        used = y - W @ (W_INV @ (y - C @ z)) if compensate else y
        out[:, k] = x
        x = Ad @ x + Bd @ load + A_Id @ i
        z = Ad @ z + Bd @ assumed_load + A_Id @ i
        i = i + TS * K_AGC @ used
    return out


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def study():
    """All numbers used in the README."""
    r = {"eig": np.linalg.eigvals(A), "bound": {}, "attacks": {}, "load": {}, "loop": {}}
    for kind in ("shared", "independent"):
        d = solve_lmi(kind)
        r["bound"][kind] = (d, peak_gain(kind), solve_lmi(kind, 1.02 * d))
    for name, f in attacks().items():
        x, y, a = simulate(f)
        r["attacks"][name] = rmse(estimate(x, y) - a)

    # filter switched on while the grid already carries the load (states not zero)
    x0 = -np.linalg.solve(A9, B9 @ LOAD)
    x, y, a = simulate(attacks()["ramp on f1 + pulse on Ptie"], x0=x0, seconds=60)
    r["running"] = (a, estimate(x, y))

    # load known only approximately, no attack at all
    for err in (0.01, 0.05, 0.10):
        x, y, a = simulate(attacks()["no attack"], load=LOAD * (1 + err), seconds=60)
        r["load"][err] = estimate(x, y)[:, -1]

    pulse = attacks()["ramp on f1 + pulse on Ptie"]
    none = attacks()["no attack"]
    r["loop"] = {
        "no attack": closed_loop(none, False),
        "attack, no compensation": closed_loop(pulse, False),
        "attack, compensated": closed_loop(pulse, True),
        "attack, compensated, load 5 % off": closed_loop(pulse, True, load=1.05 * LOAD),
    }
    return r


def report(r):
    print("Largest real part of the error eigenvalues: %.4f" % r["eig"].real.max())
    for kind, (d, g, t) in r["bound"].items():
        print(f"{kind:12s} noise: LMI feasible for delta > {d:.2f} (frequency sweep {g:.2f}); t_min at 1.02 x: {t:.2e}")
    print("\nRMSE of the attack estimate [p.u.]")
    for k, v in r["attacks"].items():
        print(f"  {k:34s} {v:.2e}")
    a, e = r["running"]
    print("\nFilter started while the grid is running: error after 60 s [f1, f2, Ptie]")
    print(" ", e[:, -1] - a[:, -1])
    print("\nNo attack, but the load is larger than assumed: false attack after 60 s [f1, f2, Ptie]")
    for k, v in r["load"].items():
        print(f"  {k:4.0%}  {v}")
    print("\nReal-time mitigation, final values at 60 s [f1, f2, Ptie]")
    for k, x in r["loop"].items():
        print(f"  {k:36s} {x[[0, 3, 6], -1]}")


def figure(r):
    import matplotlib.pyplot as plt
    fig, (p, q) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    a, e = r["running"]
    t = TS * np.arange(a.shape[1])
    p.plot(t, 1e3 * (e[2] - a[2]), color="#1f6fb4")
    p.set(xlabel="Time (s)", ylabel="Error of estimated tie-line\nattack (10$^{-3}$ p.u.)")
    p.set_title("Started on a running grid, the\nestimation error dies out", loc="left")
    look = {"no attack": ("#6b6b6b", "-", "No attack"),
            "attack, no compensation": ("#c8501e", "--", "Attack, not compensated"),
            "attack, compensated": ("#1f6fb4", ":", "Compensated"),
            "attack, compensated, load 5 % off": ("#7b3fa0", "-.", "Compensated, load 5 % off")}
    for k, (c, ls, label) in look.items():
        y = 1e3 * r["loop"][k][6]
        q.plot(TS * np.arange(len(y)), y, color=c, ls=ls, label=label, lw=2.4 if ls == ":" else 1.3, zorder=3 if ls == ":" else 2)
    q.set(xlabel="Time (s)", ylabel="Tie-line power deviation\n(10$^{-3}$ p.u.)")
    q.set_title("Compensation works only if the\nload is known", loc="left")
    for ax in (p, q):
        ax.margins(x=0.02, y=0.06)
    q.set_ylim(-95, 5)
    q.legend(loc="lower left", frameon=False, fontsize=7.5)
    fig.tight_layout(w_pad=2.5)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--save-dir", default="results", help="folder for the figure")
    args = ap.parse_args()
    np.set_printoptions(precision=6, suppress=True)
    r = study()
    report(r)
    import matplotlib
    matplotlib.use("Agg")
    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    figure(r).savefig(out / "agc_7state.png", dpi=200)


if __name__ == "__main__":
    main()
