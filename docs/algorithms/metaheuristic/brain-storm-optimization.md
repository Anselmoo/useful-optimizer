# Brain Storm Optimization

<span class="badge badge-metaheuristic">Metaheuristic</span>

Brain Storm Optimization (BSO) optimization algorithm.

## Algorithm Overview

This module implements Brain Storm Optimization, a population-based
metaheuristic in which new candidate solutions are built by perturbing one
elite solution or by blending two of them, the way ideas converge in a
brainstorming session.

## Usage

```python
from opt.metaheuristic.brain_storm_optimization import BrainStormOptimizer
from opt.benchmark.functions import sphere

optimizer = BrainStormOptimizer(
    func=sphere,
    lower_bound=-5.12,
    upper_bound=5.12,
    dim=10,
    max_iter=500,
    population_size=50,
)

best_solution, best_fitness = optimizer.search()
print(f"Best solution: {best_solution}")
print(f"Best fitness: {best_fitness:.6e}")
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `func` | `Callable` | Required | Objective function to minimize. |
| `dim` | `int` | Required | Problem dimensionality. |
| `lower_bound` | `float` | Required | Lower bound of the search space. |
| `upper_bound` | `float` | Required | Upper bound of the search space. |
| `max_iter` | `int` | `300` | Maximum iterations. |
| `population_size` | `int` | `30` | Number of ideas. |
| `n_clusters` | `int` | `5` | Number of elite cluster centres. |
| `step_size` | `float` | `0.15` | Initial noise scale. |
| `seed` | `int  \|  None` | `None` | Random seed for reproducibility. |

## Algorithm Metadata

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

## Mathematical Formulation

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

## Hyperparameters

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

## COCO/BBOB Benchmark Settings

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

## Raises

ValueError: If the search space is invalid or a function evaluation fails.

## Notes

- Every random draw comes from `self.rng`, built from `self.seed`
- Every objective call goes through `self.func`
- Top-$K$ elites stand in for explicit clustering; say so when comparing
against the original paper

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

## References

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

## See Also

ParticleSwarm: Population-based global search with a social term
BBOB Comparison: BSO perturbs elite centres; PSO moves every particle

DifferentialEvolution: Population-based search with recombination
BBOB Comparison: Both combine existing solutions; BSO blends elites only

AbstractOptimizer: Base class for all optimizers
opt.benchmark.functions: BBOB-compatible test functions

## Benchmark Performance

Results of the benchmark suite for this optimizer, on the same evaluation budget as every other optimizer and compared with a random search baseline. See the [methodology](/benchmarks/methodology) for the protocol and statistics.

<ClientOnly>
  <BenchmarkCharts algorithm="BrainStormOptimizer" />
</ClientOnly>

## Related Pages

- [Metaheuristic Algorithms](/algorithms/metaheuristic/)
- [All Algorithms](/algorithms/)
- [Benchmark Functions](/api/benchmark-functions)

---

::: tip Source Code
View the implementation: [`brain_storm_optimization.py`](https://github.com/Anselmoo/useful-optimizer/blob/main/src/opt/metaheuristic/brain_storm_optimization.py)
:::
