# Distributed spectral optimization

How much does one node need to know before it can improve an entire network?

Each node can redistribute a fixed budget among nearby edges. The cost depends on the spectrum of the **whole graph**. A node estimates a few global quantities through neighbor messages, then checks whether the predicted decrease covers the estimation error and a required margin. If the check fails, the weights stay put.

![At 200 pairwise averages the predicted decrease of 18,235 falls short of 29,653. At 400 averages the new prediction of 15,766 clears 12,145.](docs/figures/decision.png)

In this example the **smaller prediction wins**. Both runs start at node 0 on the same 24-node graph with the same random stream. Each run computes its own candidate. After 400 pairwise averages the error bound is small enough to certify the new move.

## Try the first decision

From the repository root, use Python 3.11 or later. The solver needs NumPy and SciPy. The examples generate their graphs locally.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[test]"
python examples/quickstart.py
python -m pytest -q
```

```text
Averages   Predicted drop    Error bound   Required margin   Decision
     200        18,235.31      24,509.67          5,143.09   REJECT
     400        15,765.89       7,688.12          4,456.42   ACCEPT
```

[The short example](examples/quickstart.py) sets up the graph, selects the projected step and runs the decision rule. To regenerate the figure, install the optional plotting dependency and run the plotting script.

```bash
python -m pip install ".[plot]"
python examples/plot_decision.py --output docs/figures/decision.png
```

## What does more communication buy?

[Run the paired experiment](examples/communication_tradeoff.py) to compare five averaging caps with a full-information control. Each policy visits each node once in the same order. After every visit an independent evaluator recomputes the cost from all eigenvalues and checks the edge constraints. The control recomputes the second moment from the whole graph. The distributed runs estimate it from neighbor exchanges.

```bash
python examples/communication_tradeoff.py --csv results/comparison.csv
```

The table shows medians over eight synthetic graphs with 24 nodes each. Cost reduction is measured relative to each graph's own initial cost. Higher is better.

| Pairwise averages allowed per visit | Updates accepted out of 24 | Scalars transmitted | Cost reduction |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 142,416 | 0.00% |
| 50 | 14 | 144,816 | 33.50% |
| 200 | 20.5 | 469,968 | 35.67% |
| 400 | 21.5 | 861,746 | 36.66% |
| 30,000 | 23 | 1,994,257 | 39.10% |
| Full information | 23 | — | 39.10% |

Even with zero averages, nodes exchange minima and maxima to bound uncertainty. The full-information control recomputes the second spectral moment centrally each time, so its communication cost is omitted. The last two rows agree to two decimal places on this small sample. Individual runs differ.

The run uses geometric graph seeds 1131–1138, paired gossip seeds 32–39, unit initial weights, a 0.1 weight floor and the `degree4` objective. The CSV contains all 48 runs. These examples are separate from the larger research experiments.

## Use your own graph

Supply a symmetric NumPy adjacency matrix for a connected, undirected graph with at least two nodes and a zero diagonal. Zeros mark absent edges. Existing edge weights must meet the lower bound. The fixed grid below accepts unit weights and other exact multiples of $2^{-41}$, with fewer than $2^{53}$ total grid units.

```python
from distributed_opt import Tier1Config, Tier1Solver
from distributed_opt.graph import make_connected_rgg

adjacency, _ = make_connected_rgg(n=24, seed=1131)
config = Tier1Config(
    certificate_policy="post_armijo",
    step_policy="feasible_prox",
    max_pairwise_events=400,
    eps_absolute=1e-12,
    formal_weight_quantum=2.0**-41,
)
solver = Tier1Solver.from_graph(adjacency, config, seed=32)
visits = solver.run(sweeps=1, selection="round_robin")
print(solver.stats.accepted_steps, solver.stats.scalar_transmissions)
```

The simulator runs in one Python process. The sequential algorithm uses an induced neighborhood for each local computation. On small graphs this neighborhood can cover the whole network. In exact arithmetic, with a valid error bound, every accepted nonzero step lowers the objective. The floating-point checks measure numerical behavior. They provide no guarantee of global optimality.

## Explore the implementation

- [Algorithm and cost model](docs/algorithm.md) derives the local change formula, error bound and acceptance test.
- [Neighbor messaging](src/distributed_opt/gossip.py) tracks local contributions and bounds the unknown moments.
- [Projection](src/distributed_opt/projection.py) enforces the weight budget and edge floors.
- [Solver](src/distributed_opt/solver.py) selects candidates and records accepted and rejected moves.
- [Tests](tests/) cover consensus, projection, numerical edge cases and the example decisions.

Based on joint research by Jitian Liu and Subhrajit Bhattacharya on distributed optimization of bivariate polynomial graph spectral functions.
