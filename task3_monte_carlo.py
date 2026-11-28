"""Task 3: first-visit MC exploring starts and fixed-epsilon on-policy control.

Learning uses only sampled stock returns. The enumerated law is used solely
for frozen-policy checkpoint evaluation and the requested numerical benchmark.
"""
from pathlib import Path
import json
import os
import numpy as np
import argparse
import csv
import math
import time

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
PAIRS = np.argwhere(FEASIBLE)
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


def exact_exit_statistics(pi, model):
    _, p, e = model
    pp = np.einsum('sa,sak->sk', pi, p)
    ee = np.einsum('sa,sak->sk', pi, e)
    n = np.eye(M)-pp
    return np.linalg.solve(n, ee)[S0], float(np.linalg.solve(n, np.ones(M))[S0])


class ReturnSampler:
    """Sample all ten independent stock returns. Never sample the MDP kernel.

    Batching the return draws is only a speed optimization. Training still
    finishes and updates each episode before starting the next episode.
    """
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.i = 0
        self.profits = np.empty((0, NA), dtype=np.int64)

    def next_profit(self, action):
        if self.i == len(self.profits):
            bits = self.rng.random((65536, 10)) < P_UP
            self.profits = (DOWN_CENTS + (UP_CENTS-DOWN_CENTS)*bits.astype(int)) @ PORTFOLIOS.T
            self.i = 0
        value = int(self.profits[self.i, action])
        self.i += 1
        return value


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
ACTIONS = [np.flatnonzero(row) for row in FEASIBLE]
CHECKPOINTS = [100, 1000, 5000, 10000, 25000, 50000, 100000, 200000]
RUNS = [('ES', 0., 20261128), ('eps005', .05, 20261129), ('eps020', .20, 20261130)]


def simulate_episode(greedy, epsilon, rng, sampler, exploring_starts=False,
                     keep_trajectory=True, uniform=False):
    if exploring_starts:
        state, first_action = map(int, PAIRS[int(rng.integers(len(PAIRS)))])
    else:
        state, first_action = S0, -1
    states, actions, rewards = [], [], []
    weeks = 0
    while True:  # No time limit or truncation: every trajectory runs to exit.
        if weeks == 0 and exploring_starts:
            action = first_action
        elif uniform or (epsilon > 0 and rng.random() < epsilon):
            available = ACTIONS[state]
            action = int(available[int(rng.integers(len(available)))])
        else:
            action = int(greedy[state])
        y = 100*(state+L) + sampler.next_profit(action)
        if keep_trajectory:
            states.append(state); actions.append(action)
            rewards.append(-math.expm1(-ALPHA*(y/100)))
        weeks += 1
        if y < 100*L or y >= 100*H:
            return states, actions, rewards, weeks, int(y >= 100*H)
        state = y//100-L


def discounted_returns(rewards):
    returns = [0.]*len(rewards)
    total = 0.
    for t in range(len(rewards)-1, -1, -1):
        total = rewards[t]+GAMMA*total
        returns[t] = total
    return returns


def first_visit_update(q, counts, greedy, states, actions, rewards):
    """Forward first-visit scan after calculating returns by a backward pass."""
    returns = discounted_returns(rewards)
    seen = set()
    visited_states = set()
    for s, a, ret in zip(states, actions, returns):
        key = s*NA+a
        if key not in seen:
            seen.add(key); visited_states.add(s)
            counts[s, a] += 1
            q[s, a] += (ret-q[s, a])/counts[s, a]
    # All changes are delayed until after the episode. Fixed tie rule: A<B<C<D<E.
    for s in visited_states:
        greedy[s] = int(q[s].argmax())


def train(name, epsilon, seed, episodes, checkpoints, model, benchmark):
    decision_seed, return_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(decision_seed)
    sampler = ReturnSampler(return_seed)
    q = np.where(FEASIBLE, 0., -np.inf)
    counts = np.zeros((M, NA), dtype=np.int64)
    greedy = np.zeros(M, dtype=int)
    records, frozen = [], []
    total_steps, longest = 0, 0
    started = time.monotonic()
    for episode in range(1, episodes+1):
        ss, aa, rr, weeks, _ = simulate_episode(greedy, epsilon, rng, sampler, name=='ES')
        first_visit_update(q, counts, greedy, ss, aa, rr)
        total_steps += weeks; longest = max(longest, weeks)
        if episode in checkpoints:
            pi = policy_matrix(greedy, epsilon)
            value = float(evaluate(pi, model)[S0])
            record = dict(episode=episode, value_x0=value, gap=benchmark-value,
                          greedy_x0=str(LABELS[greedy[S0]]))
            records.append(record); frozen.append(greedy.copy())
            print(name, record, 'elapsed_s', round(time.monotonic()-started, 1), flush=True)
    np.savez(OUT/f'{name}.npz', q=q, counts=counts, greedy=greedy,
             frozen=np.array(frozen), checkpoints=np.array(checkpoints))
    return greedy, dict(name=name, epsilon=epsilon, seed=seed, episodes=episodes,
                        total_training_weeks=total_steps, longest_episode=longest,
                        visited_pairs=int(np.count_nonzero(counts)),
                        feasible_pairs=len(PAIRS), checkpoints=records)


def test_policy(greedy, epsilon, episodes, seed, model):
    dseed, rseed = np.random.SeedSequence(seed).spawn(2)
    rng, sampler = np.random.default_rng(dseed), ReturnSampler(rseed)
    lengths = np.empty(episodes, dtype=int)
    high = 0
    for n in range(episodes):
        _, _, _, lengths[n], exit_high = simulate_episode(
            greedy, epsilon, rng, sampler, keep_trajectory=False)
        high += exit_high
    upper = high/episodes
    exact_exit, exact_weeks = exact_exit_statistics(policy_matrix(greedy, epsilon), model)
    return dict(episodes=episodes, seed=seed, lower_exit=(episodes-high)/episodes,
                upper_exit=upper, mean_weeks=float(lengths.mean()),
                mean_weeks_se=float(lengths.std(ddof=1)/np.sqrt(episodes)),
                exit_fraction_se=float(np.sqrt(upper*(1-upper)/episodes)),
                maximum_weeks=int(lengths.max()), exact_lower_exit=float(exact_exit[0]),
                exact_upper_exit=float(exact_exit[1]), exact_mean_weeks=exact_weeks)


def pilot(episodes=1000):
    records = []
    for i, (name, greedy, uniform) in enumerate([
            ('A everywhere', np.zeros(M, dtype=int), False),
            ('C everywhere', np.full(M, 2, dtype=int), False),
            ('uniform feasible', np.zeros(M, dtype=int), True)]):
        dseed, rseed = np.random.SeedSequence(20261000+i).spawn(2)
        rng, sampler = np.random.default_rng(dseed), ReturnSampler(rseed)
        lengths = []
        for _ in range(episodes):
            *_, weeks, _exit = simulate_episode(greedy, 0., rng, sampler,
                keep_trajectory=False, uniform=uniform)
            lengths.append(weeks)
        records.append(dict(policy=name, seed=20261000+i, episodes=episodes,
                            mean_weeks=float(np.mean(lengths)),
                            p95_weeks=float(np.percentile(lengths, 95)),
                            maximum_weeks=int(max(lengths))))
    save_json('pilot.json', records)
    print('pilot:', records, flush=True)
    return records


def plot_results(results, checkpoints):
    plt = plotting()
    fig, ax = plt.subplots(figsize=(5.2, 1.95))
    styles = [('ES', '#155e75', 'o'), (r'$\epsilon=0.05$', '#b45309', 's'),
              (r'$\epsilon=0.20$', '#7e22ce', '^')]
    for result, (label, color, marker) in zip(results, styles):
        ax.plot(checkpoints, [r['gap'] for r in result['checkpoints']],
                label=label, color=color, marker=marker, lw=1.5, ms=3.5)
    ax.set(xscale='log', xlabel='Completed training episodes n (log scale)',
           ylabel=r'$v^*(30)-v^{\pi_n}(30)$')
    ax.axhline(0, color='grey', lw=.7); ax.grid(alpha=.2)
    ax.legend(frameon=False, loc='upper right', ncol=3, fontsize=8)
    fig.savefig(OUT/'figure3.pdf'); fig.savefig(OUT/'figure3.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=200000)
    parser.add_argument('--test-episodes', type=int, default=20000)
    args = parser.parse_args()
    if args.episodes < 100 or args.test_episodes < 2:
        parser.error('Use at least 100 training episodes and 2 test episodes.')
    OUT.mkdir(exist_ok=True)
    checkpoints = sorted(set([n for n in CHECKPOINTS if n <= args.episodes]+[args.episodes]))
    model = build_model()
    benchmark = float(solve_policy_iteration(model)[0][S0])
    pilots = pilot()
    trained, results = {}, []
    for name, epsilon, seed in RUNS:
        trained[name], result = train(name, epsilon, seed, args.episodes,
                                     checkpoints, model, benchmark)
        results.append(result)
    tests = []
    for name, epsilon, seed in [('ES', 0., 20261201), ('eps005', .05, 20261202)]:
        row = test_policy(trained[name], epsilon, args.test_episodes, seed, model)
        row.update(policy=name, epsilon=epsilon,
                   greedy_x0=str(LABELS[trained[name][S0]]))
        tests.append(row)
        print('fresh test:', row, flush=True)
    save_json('task3.json', dict(benchmark=benchmark, runs=results, table2=tests, pilot=pilots))
    with (OUT/'table2.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(tests[0]))
        writer.writeheader(); writer.writerows(tests)
    with (OUT/'checkpoints.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['run','episode','value_x0','gap','greedy_x0'])
        writer.writeheader()
        for result in results:
            writer.writerows(dict(run=result['name'], **r) for r in result['checkpoints'])
    plot_results(results, checkpoints)


if __name__ == '__main__':
    main()
