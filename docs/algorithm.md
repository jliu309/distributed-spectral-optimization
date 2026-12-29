# How one node certifies a network-wide decrease

This note follows the sequential `Tier1Solver` with round-robin visits, adaptive gossip, `feasible_prox` and `post_armijo`. A single Python process simulates the nodes. The acceptance decision uses local graph data and messages between neighbors.

## What can change?

Consider a fixed, connected, undirected graph with $n$ nodes, $m$ edges and weighted Laplacian $L$. The active node can redistribute weight among edges induced by itself and its neighbors. The edge displacement $\delta$ must sum to zero and keep each weight at or above its lower bound. Thus the total weight $W$ stays fixed.

Define $v_k=\operatorname{tr}(L^k)$ for $k=0,\ldots,d$. The solver minimizes $J(v)=v^\top C v$ with $v_0=n$ and $v_1=2W$. Summing over all ordered pairs of eigenvalues of $L$ gives the `degree4` objective

$$
J=\sum_{a,b=1}^n \left[(\lambda_a-\lambda_b)^4-(\lambda_a-\lambda_b)^2\right].
$$

Let $\Delta$ be the change in $v$ caused by $\delta$. With $S=C+C^\top$, expansion gives the **exact change**

$$
\Delta J=\Delta^\top S v+\Delta^\top C\Delta.
$$

The node computes $\Delta$ on the subgraph induced by the $d$-hop neighborhood of its writable vertices. In the trace expansion, only products containing a changed Laplacian entry survive subtraction. Each such product has at most $d-1$ other factors, so this neighborhood also covers the incident edges needed for its diagonal entries. On small graphs the neighborhood may span the entire network.

## Which moments need messages?

Since $\Delta_0=\Delta_1=0$, the node only needs unknown moments indexed by $A=\lbrace k\ge 2:\exists j\ge 2,\ S_{kj}\ne 0\rbrace$. For `degree4`, $A=\lbrace 2\rbrace$ even though the node computes changes through order four.

Each node $i$ initializes its vector $s_i$ with $(L^k)_{ii}$ for $k\in A$. Randomly selected edge endpoints replace their vectors by their average, preserving $\sum_i s_i=v_A$. After an accepted step the active node adds $\Delta_A$ to its vector to maintain this identity.

The active node estimates $\hat v_A=ns_i$. Neighbor exchanges propagate the componentwise minima $\ell$ and maxima $u$ of a frozen snapshot. The mean lies between them, so

$$
\|v_A-\hat v_A\|_2\le n\|\max(s_i-\ell,u-s_i)\|_2.
$$

Adaptive gossip checks this bound after each batch of up to $m$ random exchanges. It stops at the relative error target or the event cap. The examples use the larger of this bound and $10^{-12}$ as $\epsilon$. Reaching the averaging cap can leave a wide bound, but the node can still test the step. The examples keep the envelope multiplier at one. A manually configured error bound would have to be justified independently.

## When does a step pass?

The node uses known $v_0,v_1$ and estimated $\hat v_A$ to predict the change $q=\Delta^\top S\hat v+\Delta^\top C\Delta$. Unused entries of $\hat v$ are zero. Cauchy–Schwarz gives

$$
|\Delta J-q|\le h=\epsilon\|(S\Delta)_A\|_2.
$$

The solver projects a gradient step onto the feasible block. It reduces the step size if the moment change is too large or the predicted reduction fails the Armijo test. For the first feasible nonzero candidate passing these checks, it tests **once** at step size $\alpha$ whether

$$
-q\ \ge\ h+\frac{0.125}{\alpha}\|\delta\|_2^2.
$$

The three terms are `-model_value`, `gossip_margin` and `certificate_decrease_margin`. Failure leaves the weights unchanged. In exact arithmetic, success implies $\Delta J<0$. This is a per-step guarantee. It does not establish convergence to a global optimum.

The examples use a $2^{-41}$ weight grid to check the budget in integer units. Moment and objective computations still use floating-point arithmetic. Numerical checks provide empirical evidence of descent.

## What counts as communication?

With $p=|A|$, each averaging event sends $2p$ scalars. Each min/max check costs $4pm(n-1)$ scalars, counting both directions on every edge for all $n-1$ protocol rounds, even if the simulator detects agreement earlier. `scalar_transmissions` includes every check. It excludes graph reads, scheduling and message headers.
