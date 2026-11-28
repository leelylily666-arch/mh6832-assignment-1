"""Task 1: synchronous value iteration, initialized at zero."""
from pathlib import Path
import json
import os
import numpy as np
import argparse

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mh6832-matplotlib')
L, H, X0 = 20, 40, 30
ALPHA, GAMMA = 0.03, 0.95
GRID = np.arange(L, H, dtype=int)
P_UP = 0.35 + 0.02 * np.arange(10)
UP_CENTS, DOWN_CENTS = 20, -12
PORTFOLIOS = np.array([[2]*10, [3]*10, [0]*9+[20],
                       [0]*9+[30], [10]+[0]*8+[10]], dtype=int)
LABELS = np.array(['A', 'B', 'C', 'D', 'E'])
COST = PORTFOLIOS.sum(axis=1)
FEASIBLE = COST[None, :] <= GRID[:, None]
M, NA, S0 = len(GRID), len(PORTFOLIOS), X0-L
OUT = Path(__file__).resolve().parent / 'results'


def utility(y):
    return -np.expm1(-ALPHA * y)


def projection(y_cents):
    """Return 0..m-1 for continuation, m for Low, and m+1 for High."""
    y = np.asarray(y_cents)
    return np.where(y < 100*L, M, np.where(y >= 100*H, M+1, y//100-L)).astype(int)


def build_model():
    bits = (np.arange(2**10)[:, None] >> np.arange(10)) & 1
    prob = np.prod(np.where(bits, P_UP, 1-P_UP), axis=1)
    profits = (DOWN_CENTS + (UP_CENTS-DOWN_CENTS)*bits) @ PORTFOLIOS.T
    reward = np.zeros((M, NA))
    transition = np.zeros((M, NA, M))
    exits = np.zeros((M, NA, 2))
    for s, x in enumerate(GRID):
        for a in range(NA):
            y = 100*x + profits[:, a]
            dest = projection(y)
            reward[s, a] = prob @ utility(y/100)
            mass = np.bincount(dest, weights=prob, minlength=M+2)
            transition[s, a], exits[s, a] = mass[:M], mass[M:]
    return reward, transition, exits


def action_values(value, model):
    r, p, _ = model
    return np.where(FEASIBLE, r + GAMMA*np.einsum('sak,k->sa', p, value), -np.inf)


def save_json(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42,
                         'savefig.bbox': 'tight'})
    return plt


def solve(model, eta=1e-10):
    value = np.zeros(M)
    trace = [0.]
    for sweep in range(1, 100001):
        updated = action_values(value, model).max(axis=1)
        delta = float(np.max(np.abs(updated-value)))
        value = updated
        trace.append(float(value[S0]))
        if delta <= eta:
            break
    else:
        raise RuntimeError('Value iteration did not meet its tolerance.')
    q = action_values(value, model)
    return value, q.argmax(axis=1), trace, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eta', type=float, default=1e-10)
    args = parser.parse_args()
    if args.eta <= 0:
        parser.error('--eta must be positive')
    model = build_model()
    v, g, trace, delta = solve(model, args.eta)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/'task1.npz', value=v, greedy=g, trace=trace)
    result = dict(eta=args.eta, sweeps=len(trace)-1, value_x0=float(v[S0]),
                  portfolio_x0=str(LABELS[g[S0]]), final_delta=delta,
                  contraction_error_bound=GAMMA*delta/(1-GAMMA))
    save_json('task1.json', result)
    plt = plotting()
    fig, ax = plt.subplots(figsize=(2.8, 1.4))
    ax.plot(np.arange(len(trace)), trace, color='#155e75', lw=1.8)
    ax.set(xlabel='Sweep k', ylabel=r'$v_k(30)$')
    ax.grid(alpha=.2)
    fig.savefig(OUT/'figure1.pdf'); fig.savefig(OUT/'figure1.png', dpi=180)
    plt.close(fig)
    print(result)


if __name__ == '__main__':
    main()
