# MH6832 Assignment 1

## Files and tasks

- `task1_value_iteration.py`: synchronous value iteration from zero, producing Figure 1 (value at initial wealth versus sweep).
- `task2_policy_iteration.py`: exact policy evaluation and conservative greedy improvement, producing Figure 2 and Table 1.
- `task3_monte_carlo.py`: first-visit Monte Carlo control with exploring starts and two fixed epsilon-greedy policies, producing Figure 3 and Table 2.

Each file contains the shared market definition and every solver it needs. Each task can run independently; no extra helper code or input dataset is required.

## Dependencies and setup

Reference environment: CPython 3.13.15, NumPy 2.5.1, Matplotlib 3.11.1, CPU only. From this repository's root directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.1 matplotlib==3.11.1
```

On Windows activate the environment with `.venv\Scripts\activate` instead.

## Exact reproduction commands

```sh
python task1_value_iteration.py --eta 1e-10
python task2_policy_iteration.py
python task3_monte_carlo.py --episodes 200000 --test-episodes 20000
```

These commands create `results/` automatically beside the code files. No precomputed results are needed. Each figure is written as PDF and PNG. `task1.json`, `task2.json` and `task3.json` record the numerical results. `table1.csv` and `table2.csv` reproduce the report's tables; Table 2's required fields are `policy`, `episodes`, `lower_exit`, `upper_exit` and `mean_weeks`. `checkpoints.csv` contains the Figure 3 data and greedy choices. Additional generated arrays retain the computed policies and estimates; these are outputs, not input dependencies.

## Market and algorithm settings

Ten stocks start at price 100, with mutually independent weekly returns across stocks and time: +0.20 with probability p_i=0.35+0.02(i-1), i=1,...,10, otherwise -0.12. The grid is {20,...,39}, L=20, H=40, initial wealth 30, alpha=0.03 and gamma=0.95.

Dollar portfolio menu (e_i is a coordinate vector; 1 is the ten-dimensional ones vector): A=2*1; B=3*1; C=20*e_10; D=30*e_10; E=10*(e_1+e_10). Costs are 20,30,20,30,20. Thus A,C,E are always feasible; B,D require wealth at least 30. B has higher mean dollar gain and variance than A: (0.624,2.2404096) versus (0.416,0.9957376). Three all-up weeks under A reach High from 30 with positive probability.

Integer cents enforce exact floor projection. Utility 1-exp(-0.03*Y) uses wealth BEFORE projection, including the terminal trade. Terminal future rewards are zero, and no residual is carried into the next budget. Exact evaluation enumerates all 1024 stock-return vectors. Seven consecutive all-down weeks force exit, so episodes are simulated to exit without truncation.

Task 1 uses zero initial values and maximum update tolerance 1e-10. Task 2 starts with C at every state, evaluates via a linear solve, and retains the current action within a 1e-12 tie tolerance.

Each Task 3 run starts with its own zero feasible Q estimates and initial greedy action A everywhere. Ties select A<B<C<D<E. First-visit sample means and policy improvements occur only after each completed episode; unvisited states retain their previous policy. Exploring starts samples uniformly over all 80 feasible initial state-action pairs. Both epsilon-greedy runs start at wealth 30 and explore from their first action. Training samples all ten stock returns weekly and does not use the enumerated kernel.

| Run | Master seed | Training episodes |
|---|---:|---:|
| Exploring starts | 20261128 | 200000 |
| epsilon=0.05 | 20261129 | 200000 |
| epsilon=0.20 | 20261130 | 200000 |

Each master seed spawns independent NumPy streams for decisions and stock returns. Figure 3 checkpoints are 100,1000,5000,10000,25000,50000,100000,200000 completed episodes. Frozen policies are evaluated exactly under the known law from wealth 30, using the PI value as benchmark. ES evaluation is deterministic; both epsilon policies retain exploration.

A 1000-episode pilot for A everywhere, C everywhere and uniform feasible actions uses seeds 20261000,20261001,20261002. Respective mean/max durations are 95.388/580, 9.552/57, 15.435/112 weeks.

Table 2 uses 20000 fresh episodes per frozen final policy from wealth 30: ES with seed 20261201 and epsilon=0.05 with seed 20261202. Test draws are independent of training.

## Values to reproduce

- Figure 1: 374 sweeps, final value 11.073219991693, greedy portfolio B.
- Figure 2: initial policy value 4.336711870516; four improvement rounds yield benchmark 11.073219993216 and portfolio B. Maximum VI-PI value difference across all states is 1.5389e-9; greedy policies agree everywhere.
- Figure 3 final gaps: ES 0.090591640270; epsilon=0.05 0.611251526340; epsilon=0.20 1.729359702312. First-to-last greedy choices at wealth 30 are B-to-B, A-to-B, E-to-A, respectively.
- Table 2 ES: Low 0.33545, High 0.66455, mean 107.84715 weeks.
- Table 2 epsilon=0.05: Low 0.34640, High 0.65360, mean 78.98190 weeks.

Source: MH6832 Assignment 1 brief; algorithms specified there follow Sutton and Barto (2018), sections 4.1-4.4 and 5.3-5.4.
