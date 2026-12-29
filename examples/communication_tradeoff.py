"""Compare communication caps and a full-information control on matched graphs."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

import numpy as np
from quickstart import settings

from distributed_opt import EnvelopeCertificate, Tier1Solver
from distributed_opt.graph import laplacian, make_connected_rgg


class FullInformation(Tier1Solver):
    """Centralized control that recomputes the selected moments on every visit."""

    def _certificate(self, center: int) -> EnvelopeCertificate:
        # For degree4, the only unknown input is tr(L^2) = ||L||_F^2.
        if self.config.objective.gossip_rows != (2,):
            raise ValueError("this baseline requires only the second moment")
        moment = np.array([np.square(laplacian(self.adjacency)).sum()])
        return EnvelopeCertificate(
            center=center,
            aggregate_estimate=moment,
            lower=moment / self.n,
            upper=moment / self.n,
            coordinate_bounds=np.zeros(1),
            eps_l2=0.0,
            relative_eps=0.0,
            protocol_rounds=0,
            computation_rounds=0,
            pairwise_events_used=0,
            mode="centralized",
        )


def objective(graph: np.ndarray) -> float:
    """Independent audit from the full spectrum, never used to choose a step."""
    eigenvalues = np.linalg.eigvalsh(laplacian(graph))
    gaps = eigenvalues[:, None] - eigenvalues[None, :]
    return float(np.sum(gaps**4 - gaps**2))


@dataclass(frozen=True)
class Result:
    graph_seed: int
    gossip_seed: int
    cap: int | str
    accepted: int
    scalars: int | None
    initial_cost: float
    final_cost: float
    drop_percent: float


def sweep(seed: int, cap: int | None) -> Result:
    graph, _ = make_connected_rgg(n=24, seed=seed)
    gossip_seed = 32 + seed - 1131
    model = FullInformation if cap is None else Tier1Solver
    solver = model.from_graph(graph, settings(cap or 0), seed=gossip_seed)
    initial = cost = objective(graph)
    for center in range(len(graph)):
        before = solver.adjacency.copy()
        record = solver.step(center)
        after = solver.adjacency
        updated_cost = objective(after)
        if record["accepted"]:
            if updated_cost > cost + 1e-9:
                raise ArithmeticError(
                    f"cost increased at node {center} on graph {seed}"
                )
        elif not np.array_equal(before, after):
            raise ArithmeticError("a rejected move changed edge weights")
        if not np.array_equal(after > 0, graph > 0) or after.sum() != graph.sum():
            raise ArithmeticError("topology or total weight changed")
        if after[graph > 0].min() < solver.config.weight_floor:
            raise ArithmeticError("edge weight below the requested floor")
        cost = updated_cost
    return Result(
        seed,
        gossip_seed,
        "full" if cap is None else cap,
        solver.stats.accepted_steps,
        None if cap is None else solver.stats.scalar_transmissions,
        initial,
        cost,
        100 * (initial - cost) / initial,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="save one row per graph and policy")
    args = parser.parse_args()
    rows = []
    print("Medians across eight graphs, one visit per node")
    print("     Cap    Accepted      Scalars    Cost reduction")
    for cap in [0, 50, 200, 400, 30_000, None]:
        group = [sweep(seed, cap) for seed in range(1131, 1139)]
        rows.extend(group)
        accepted = median(r.accepted for r in group)
        drop = median(r.drop_percent for r in group)
        counts = [r.scalars for r in group if r.scalars is not None]
        traffic = f"{median(counts):,.0f}" if counts else "n/a"
        print(f"{group[0].cap!s:>8}  {accepted:10.1f}  {traffic:>11}  {drop:15.2f}%")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(asdict(rows[0])))
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)


if __name__ == "__main__":
    main()
