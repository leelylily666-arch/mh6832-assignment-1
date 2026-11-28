"""Task 2: exact linear-system evaluation and conservative greedy improvement."""
from pathlib import Path
import json
import os
import numpy as np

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


def policy_matrix(greedy, epsilon=0.):
    pi = epsilon*FEASIBLE / FEASIBLE.sum(axis=1, keepdims=True)
    pi[np.arange(M), greedy] += 1-epsilon
    return pi


def evaluate(pi, model):
    r, p, _ = model
    pp = np.einsum('sa,sak->sk', pi, p)
    rr = np.einsum('sa,sa->s', pi, r)
    return np.linalg.solve(np.eye(M)-GAMMA*pp, rr)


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
TIE_TOL = 1e-12


def solve_policy_iteration(model):
    greedy = np.full(M, 2, dtype=int)  # C costs 20 and is feasible everywhere.
    policies, values = [], []
    for _ in range(1000):
        value = evaluate(policy_matrix(greedy), model)
        policies.append(greedy.copy()); values.append(value.copy())
        q = action_values(value, model)
        best = q.argmax(axis=1)
        # Retain the existing action whenever it is within numerical tie tolerance.
        improve = q[np.arange(M), best] > q[np.arange(M), greedy]+TIE_TOL
        if not improve.any():
            break
        greedy = np.where(improve, best, greedy)
    else:
        raise RuntimeError('Policy iteration failed to stabilize.')
    return value, greedy, np.array(policies), np.array(values)


def main():
    model = build_model()
    v, g, policies, values = solve_policy_iteration(model)
    vv, vg, _, _ = solve(model)
    diff = float(np.max(np.abs(v-vv)))
    assert diff < 2e-9
    residual = float(np.max(np.abs(action_values(v, model).max(axis=1)-v)))
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/'task2.npz', value=v, greedy=g, policies=policies, values=values)
    selected = sorted(set([0, 1, len(policies)//2, len(policies)-1]))
    wealths = [20, 23, 30, 35, 39]
    rows = [dict(round=j, value_x0=float(values[j, S0]),
                 **{str(x):str(LABELS[policies[j, x-GRID[0]]]) for x in wealths})
            for j in selected]
    result = dict(tie_tolerance=TIE_TOL, evaluations=len(values),
                  improvement_rounds=len(values)-1, value_x0=float(v[S0]),
                  portfolio_x0=str(LABELS[g[S0]]), vi_max_difference=diff,
                  vi_policy_differences=int(np.count_nonzero(vg!=g)),
                  bellman_residual=residual, table1=rows)
    save_json('task2.json', result)
    import csv
    with (OUT/'table1.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    plt = plotting()
    fig, ax = plt.subplots(figsize=(2.8, 1.4))
    ax.plot(np.arange(len(values)), values[:, S0], 'o-', color='#9a3412', lw=1.6, ms=4)
    ax.set(xlabel='Policy round j (initial policy j = 0)', ylabel=r'$v^{\pi_j}(30)$')
    ax.set_xticks(np.arange(len(values))); ax.grid(alpha=.2)
    fig.savefig(OUT/'figure2.pdf'); fig.savefig(OUT/'figure2.png', dpi=180)
    plt.close(fig)
    print(result)


if __name__ == '__main__':
    main()
