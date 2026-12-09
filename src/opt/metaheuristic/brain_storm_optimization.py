"""Brain Storm Optimization (BSO).

This module implements Brain Storm Optimization, a population-based
metaheuristic in which new candidate solutions are built by perturbing one
elite solution or by blending two of them, the way ideas converge in a
brainstorming session.

Reference:
    Shi, Y. (2011). Brain Storm Optimization Algorithm. In Advances in Swarm
    Intelligence (ICSI 2011), 303-309.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from opt.abstract import AbstractOptimizer


if TYPE_CHECKING:
    from collections.abc import Callable


class BrainStormOptimizer(AbstractOptimizer):
    r"""Brain Storm Optimization (BSO) optimization algorithm.

    Algorithm Metadata:
        | Property          | Value                                    |
        |-------------------|------------------------------------------|
        | Algorithm Name    | Brain Storm Optimization                 |
        | Acronym           | BSO                                      |
        | Year Introduced   | 2011                                     |
        | Authors           | Shi, Yuhui                               |
        | Algorithm Class   | Metaheuristic                            |
        | Complexity        | O(population_size $\times$ dim $\times$ max_iter) |
        | Properties        | Population-based, Derivative-free, Stochastic |
        | Implementation    | Python 3.10+                             |
        | COCO Compatible   | Yes                                      |

    Mathematical Formulation:
        BSO copies a brainstorming session: ideas gather around the best
        solutions, and a new idea comes from perturbing one cluster centre or
        from blending two of them.

        This implementation uses the top-$K$ individuals as cluster centres
        instead of running an explicit clustering step, which is a common
        simplified variant of the original algorithm:

        $$C_t = \{x_{(1)}, x_{(2)}, \dots, x_{(K)}\}$$

        New idea from a single centre (probability $p_{one}$):

        $$x_{new} = c_k + \xi_t \cdot \mathcal{N}(0, I)$$

        New idea from two centres (probability $1 - p_{one}$):

        $$x_{new} = \alpha \, c_a + (1 - \alpha) \, c_b + \xi_t \cdot \mathcal{N}(0, I)$$

        The noise scale shrinks as the run goes on:

        $$\xi_t = \eta \left(1 - \frac{t}{T}\right)$$

        Greedy replacement inside the population:

        $$x_i \leftarrow x_{new} \quad \text{if} \quad f(x_{new}) < f(x_i)$$

        where:
            - $c_k$ is the $k$-th cluster centre, taken from the top-$K$ ideas
            - $K$ is `n_clusters`
            - $p_{one} = 0.5$ is the probability of using a single centre
            - $\alpha \in [0, 1]$ is a random blend weight
            - $\xi_t$ is the noise scale at iteration $t$
            - $\eta$ is `step_size`
            - $T$ is `max_iter`
            - $\mathcal{N}(0, I)$ is a standard normal vector of length $dim$

        Constraint handling:
            - **Boundary conditions**: Clamping to bounds
            - **Feasibility enforcement**: Candidates are clamped before evaluation

    Hyperparameters:
        | Parameter              | Default | BBOB Recommended | Description                    |
        |------------------------|---------|------------------|--------------------------------|
        | population_size        | 30      | 10*dim           | Number of ideas in the population |
        | n_clusters             | 5       | 5                | Number of elite cluster centres |
        | step_size              | 0.15    | 0.1-0.3          | Initial noise scale $\eta$     |
        | max_iter               | 300     | 10000            | Maximum iterations             |

        **Sensitivity Analysis**:
            - `step_size`: **High** impact - sets how far new ideas jump
            - `n_clusters`: **Medium** impact - more centres keep more diversity
            - `population_size`: **Medium** impact on search quality
            - Recommended ranges: `n_clusters` $\in [3, 10]$, `step_size` $\in [0.05, 0.5]$

    COCO/BBOB Benchmark Settings:
        **Search Space**:
            - Dimensions tested: `2, 3, 5, 10, 20, 40`
            - Bounds: Function-specific (typically `[-5, 5]` or `[-100, 100]`)
            - Instances: **15** per function (BBOB standard)

        **Evaluation Budget**:
            - Budget: $\text{dim} \times 10000$ function evaluations
            - Independent runs: **15** (for statistical significance)
            - Seeds: `0-14` (reproducibility requirement)

        **Performance Metrics**:
            - Target precision: `1e-8` (BBOB default)
            - Success rate at precision thresholds: `[1e-8, 1e-6, 1e-4, 1e-2]`
            - Expected Running Time (ERT) tracking

    Example:
        Basic usage with a BBOB benchmark function:

        >>> from opt.metaheuristic.brain_storm_optimization import BrainStormOptimizer
        >>> from opt.benchmark.functions import shifted_ackley
        >>> optimizer = BrainStormOptimizer(
        ...     func=shifted_ackley, dim=2, lower_bound=-5, upper_bound=5, max_iter=50, seed=42
        ... )
        >>> solution, fitness = optimizer.search()
        >>> len(solution) == 2
        True
        >>> isinstance(fitness, float)
        True

        For COCO/BBOB benchmarking with full statistical analysis,
        see `benchmarks/run_benchmark_suite.py`.

    Args:
        func (Callable[[ndarray], float]): Objective function to minimize. Must accept
            a numpy array and return a scalar. BBOB functions live in
            `opt.benchmark.functions`.
        dim (int): Problem dimensionality. BBOB standard dimensions: 2, 3, 5, 10, 20, 40.
        lower_bound (float): Lower bound of the search space. BBOB typical: -5.
        upper_bound (float): Upper bound of the search space. BBOB typical: 5.
        max_iter (int, optional): Maximum iterations. Defaults to 300.
        population_size (int, optional): Number of ideas. BBOB recommendation: 10*dim.
            Defaults to 30.
        n_clusters (int, optional): Number of elite cluster centres. Defaults to 5.
        step_size (float, optional): Initial noise scale. Defaults to 0.15.
        seed (int | None, optional): Random seed for reproducibility. BBOB requires
            seeds 0-14 for 15 runs. If None, seed 0 is used. Defaults to None.

    Attributes:
        func (Callable[[ndarray], float]): The objective function being optimized.
        lower_bound (float): Lower search space boundary.
        upper_bound (float): Upper search space boundary.
        dim (int): Problem dimensionality.
        max_iter (int): Maximum number of iterations.
        seed (int): Random seed used for reproducibility.
        population_size (int): Number of ideas in the population.
        n_clusters (int): Number of elite cluster centres.
        step_size (float): Initial noise scale.
        rng (np.random.Generator): Random generator built from `seed`.

    Methods:
        search() -> tuple[np.ndarray, float]:
            Run the optimization and return the best solution and its fitness.

    Returns:
        tuple[np.ndarray, float]:
        Best solution found and its fitness value

    Raises:
        ValueError: If the search space is invalid or a function evaluation fails.

    Notes:
        - Every random draw comes from `self.rng`, built from `self.seed`
        - Every objective call goes through `self.func`
        - Top-$K$ elites stand in for explicit clustering; say so when comparing
          against the original paper

    References:
        [1] Shi, Y. (2011). "Brain Storm Optimization Algorithm."
            _Advances in Swarm Intelligence (ICSI 2011)_, 303-309.
            https://doi.org/10.1007/978-3-642-21515-5_36

        [2] Hansen, N., Auger, A., Ros, R., Mersmann, O., Tusar, T., Brockhoff, D. (2021).
            "COCO: A platform for comparing continuous optimizers in a black-box setting."
            _Optimization Methods and Software_, 36(1), 114-144.
            https://doi.org/10.1080/10556788.2020.1808977

        **COCO Data Archive**:
            - Benchmark results: https://coco-platform.org/testsuites/bbob/data-archive.html
            - Algorithm data: No BBOB profile published yet
            - Code repository: https://github.com/Anselmoo/useful-optimizer

        **Implementation**:
            - Original paper code: MATLAB versions available from the author
            - This implementation: top-$K$ elites as cluster centres, no explicit clustering

    See Also:
        ParticleSwarm: Population-based global search with a social term
            BBOB Comparison: BSO perturbs elite centres; PSO moves every particle

        DifferentialEvolution: Population-based search with recombination
            BBOB Comparison: Both combine existing solutions; BSO blends elites only

        AbstractOptimizer: Base class for all optimizers
        opt.benchmark.functions: BBOB-compatible test functions

    Notes:
        **Computational Complexity**:
            - Time per iteration: $O(population\_size \times dim)$
            - Space complexity: $O(population\_size \times dim)$
            - Sorting the population each iteration adds $O(population\_size \log population\_size)$

        **BBOB Performance Characteristics**:
            - **Best function classes**: Multimodal functions with a few basins
            - **Weak function classes**: Ill-conditioned and high-dimensional problems
            - No published BBOB profile in this repository yet

        **Convergence Properties**:
            - Convergence rate: Sublinear; greedy replacement keeps the best idea found
            - Local vs Global: The noise scale falls with $1 - t/T$, so exploration turns
              into exploitation
            - Premature convergence risk: **Medium**; the elite set loses diversity

        **Reproducibility**:
            - **Deterministic**: Yes - the same seed gives the same result
            - **BBOB compliance**: `seed` drives every random draw
            - Initialization: Uniform random sampling in `[lower_bound, upper_bound]`

        **Implementation Details**:
            - Parallelization: Not supported in this implementation
            - Constraint handling: Clamping to bounds
            - Numerical stability: The noise scale reaches zero at the last iteration

        **Known Limitations**:
            - Explicit clustering from the original paper is replaced by top-$K$ elites
            - Convergence history is not recorded, so the benchmark suite cannot read
              convergence curves for this optimizer yet
            - Population size and `max_iter` are fixed at construction time

        **Version History**:
            - v0.2.0: Ported to the `src/` layout and documented
    """

    def __init__(
        self,
        func: Callable[[np.ndarray], float],
        dim: int,
        lower_bound: float,
        upper_bound: float,
        max_iter: int = 300,
        population_size: int = 30,
        n_clusters: int = 5,
        step_size: float = 0.15,
        seed: int | None = None,
    ) -> None:
        """Initialize the optimizer."""
        super().__init__(
            func=func,
            dim=dim,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            max_iter=max_iter,
        )

        self.population_size = population_size
        self.n_clusters = n_clusters
        self.step_size = step_size

        self.seed = 0 if seed is None else seed
        self.rng = np.random.default_rng(self.seed)

    def search(self) -> tuple[np.ndarray, float]:
        """Run the optimizer and return the best solution and its fitness."""
        dim = self.dim
        lower = np.full(dim, self.lower_bound)
        upper = np.full(dim, self.upper_bound)

        pop = self.rng.uniform(lower, upper, size=(self.population_size, dim))
        fitness = np.apply_along_axis(self.func, 1, pop)

        best_idx = np.argmin(fitness)
        best_x = pop[best_idx].copy()
        best_f = fitness[best_idx]

        for t in range(self.max_iter):
            order = np.argsort(fitness)
            pop = pop[order]
            fitness = fitness[order]

            centers = pop[: self.n_clusters]

            noise_scale = self.step_size * (1.0 - t / self.max_iter)

            for i in range(self.population_size):
                if self.rng.random() < 0.5:
                    center = centers[self.rng.integers(self.n_clusters)]
                    candidate = center + noise_scale * self.rng.normal(size=dim)
                else:
                    c1, c2 = centers[
                        self.rng.choice(self.n_clusters, size=2, replace=False)
                    ]
                    alpha = self.rng.random()
                    candidate = alpha * c1 + (1.0 - alpha) * c2
                    candidate += noise_scale * self.rng.normal(size=dim)

                candidate = np.clip(candidate, lower, upper)
                cand_f = self.func(candidate)

                if cand_f < fitness[i]:
                    pop[i] = candidate
                    fitness[i] = cand_f

                    if cand_f < best_f:
                        best_f = cand_f
                        best_x = candidate.copy()

        return best_x, best_f
