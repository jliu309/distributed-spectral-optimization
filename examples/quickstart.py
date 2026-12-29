"""Run two first visits from the same graph and random stream."""

from distributed_opt import OBJECTIVES, Tier1Config, Tier1Solver
from distributed_opt.graph import make_connected_rgg


def settings(cap: int) -> Tier1Config:
    return Tier1Config(
        objective=OBJECTIVES["degree4"],
        gossip_mode="adaptive",
        max_pairwise_events=cap,
        target_rel_eps=1e-3,
        eps_absolute=1e-12,
        step_policy="feasible_prox",
        certificate_policy="post_armijo",
        certificate_decrease_c=0.125,
        formal_weight_quantum=2.0**-41,
    )


def first_visits():
    graph, _ = make_connected_rgg(n=24, seed=1131)
    for cap in (200, 400):
        # Restart both the graph and the message stream for each decision.
        solver = Tier1Solver.from_graph(graph, settings(cap), seed=32)
        yield solver.step(center=0)


if __name__ == "__main__":
    print("Averages   Predicted drop    Error bound   Required margin   Decision")
    for step in first_visits():
        print(
            f"{step['pairwise_events_epoch']:8d}"
            f"{-step['model_value']:17,.2f}"
            f"{step['gossip_margin']:15,.2f}"
            f"{step['certificate_decrease_margin']:18,.2f}   "
            f"{'ACCEPT' if step['accepted'] else 'REJECT'}"
        )
