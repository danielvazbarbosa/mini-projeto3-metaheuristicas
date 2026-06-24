import time
import numpy as np

def dh_matrix(theta, d, a, alpha):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha),  np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta),  np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0,              np.sin(alpha),                 np.cos(alpha),                  d],
        [0,              0,                             0,                              1],
    ])


# Parametros DH do ABB IRB140 (d, a, alpha)
DH_PARAMS = [
    (0.352, 0.070, -np.pi / 2),  # Junta 1
    (0.000, 0.360,  0.0),        # Junta 2
    (0.000, 0.000,  np.pi / 2),  # Junta 3
    (0.380, 0.000, -np.pi / 2),  # Junta 4
    (0.000, 0.000,  np.pi / 2),  # Junta 5
    (0.065, 0.000,  0.0),        # Junta 6
]


def forward_kinematics(thetas):
    T = np.eye(4)
    for i in range(6):
        d, a, alpha = DH_PARAMS[i]
        T = T @ dh_matrix(thetas[i], d, a, alpha)
    return T[0:3, 3]


JOINT_LIMITS_DEG = np.array([
    [-180.0, 180.0],   # Axis 1
    [ -90.0, 110.0],   # Axis 2
    [-230.0,  50.0],   # Axis 3
    [-200.0, 200.0],   # Axis 4
    [-120.0, 120.0],   # Axis 5
    [-400.0, 400.0],   # Axis 6
])
JOINT_LIMITS = np.radians(JOINT_LIMITS_DEG)
LOWER = JOINT_LIMITS[:, 0].copy()
UPPER = JOINT_LIMITS[:, 1].copy()
DIM = 6


def clamp(thetas):
    return np.clip(thetas, LOWER, UPPER)


def random_solution():
    return np.random.uniform(LOWER, UPPER)


class ObjectiveFunction:

    def __init__(self, target_pos):
        self.target_pos = np.asarray(target_pos, dtype=float)
        self.reset()

    def reset(self):
        self.n_evals = 0
        self.best_fitness = np.inf
        self.history = []  # (n_evals, best_so_far)

    def __call__(self, thetas):
        self.n_evals += 1
        pos = forward_kinematics(thetas)
        err = float(np.linalg.norm(pos - self.target_pos))
        if err < self.best_fitness:
            self.best_fitness = err
        self.history.append((self.n_evals, self.best_fitness))
        return err


def run_ga(obj, pop_size=50, generations=300, mutation_rate=0.15,
           mutation_strength=0.2, tournament_k=3):
    """Algoritmo Genetico. Orcamento ~ pop_size * generations avaliacoes."""
    population = np.array([random_solution() for _ in range(pop_size)])
    best_history = []  # melhor fitness por geracao (para grafico por iteracao)
    best_x, best_f = None, np.inf

    for _ in range(generations):
        costs = np.array([obj(ind) for ind in population])  # 1 aval por individuo

        gen_best_idx = int(np.argmin(costs))
        if costs[gen_best_idx] < best_f:
            best_f = float(costs[gen_best_idx])
            best_x = population[gen_best_idx].copy()
        best_history.append(best_f)

        # Nova populacao com elitismo
        new_pop = [population[gen_best_idx].copy()]
        while len(new_pop) < pop_size:
            p1 = _tournament(population, costs, tournament_k)
            p2 = _tournament(population, costs, tournament_k)
            c1, c2 = _crossover(p1, p2)
            new_pop.append(_mutate(c1, mutation_rate, mutation_strength))
            if len(new_pop) < pop_size:
                new_pop.append(_mutate(c2, mutation_rate, mutation_strength))
        population = np.array(new_pop)

    return best_x, best_f, best_history


def _tournament(population, costs, k):
    idx = np.random.choice(len(population), size=k, replace=False)
    return population[idx[int(np.argmin(costs[idx]))]]


def _crossover(p1, p2):
    cut = np.random.randint(1, len(p1))
    return (np.concatenate((p1[:cut], p2[cut:])),
            np.concatenate((p2[:cut], p1[cut:])))


def _mutate(ind, rate, strength):
    m = ind.copy()
    for i in range(len(m)):
        if np.random.rand() < rate:
            m[i] += np.random.normal(0, strength)
    return clamp(m)  # REPARO aos limites reais


def run_pso(obj, num_particles=30, max_iter=499, c1=2.0, c2=2.0,
            w_max=0.9, w_min=0.4):

    ranges = UPPER - LOWER
    v_max = 0.2 * ranges  # limite de velocidade proporcional a cada junta

    x = np.array([random_solution() for _ in range(num_particles)])
    v = np.random.uniform(-1, 1, (num_particles, DIM)) * v_max

    pbest = x.copy()
    pbest_fit = np.array([obj(p) for p in pbest])  # 1 aval por particula
    g_idx = int(np.argmin(pbest_fit))
    gbest = pbest[g_idx].copy()
    gbest_fit = float(pbest_fit[g_idx])

    best_history = []
    w_slope = (w_min - w_max) / max_iter
    w = w_max

    for _ in range(max_iter):
        r1 = np.random.rand(num_particles, DIM)
        r2 = np.random.rand(num_particles, DIM)
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        v = np.clip(v, -v_max, v_max)
        x = np.clip(x + v, LOWER, UPPER)  # REPARO aos limites reais

        fit = np.array([obj(p) for p in x])  # 1 aval por particula
        better = fit < pbest_fit
        pbest[better] = x[better]
        pbest_fit[better] = fit[better]

        cur = int(np.argmin(pbest_fit))
        if pbest_fit[cur] < gbest_fit:
            gbest_fit = float(pbest_fit[cur])
            gbest = pbest[cur].copy()

        best_history.append(gbest_fit)
        w += w_slope

    return gbest, gbest_fit, best_history


def run_bas(obj, max_iter=5000, d0=2.0, step_size0=0.5, decay_rate=0.999,
            x0=None):

    x = clamp(np.array(x0, dtype=float)) if x0 is not None else random_solution()
    d, step = d0, step_size0

    best_x = x.copy()
    best_f = obj(x)
    best_history = [best_f]

    for _ in range(max_iter):
        b = np.random.randn(DIM)
        b /= (np.linalg.norm(b) + 1e-12)

        x_right = clamp(x + d * b)
        x_left = clamp(x - d * b)
        f_right = obj(x_right)
        f_left = obj(x_left)

        x = clamp(x - step * np.sign(f_right - f_left) * b)
        cur_f = obj(x)
        if cur_f < best_f:
            best_f = cur_f
            best_x = x.copy()

        best_history.append(best_f)
        d *= decay_rate
        step *= decay_rate

    return best_x, best_f, best_history


def run_pso_bas(obj, pso_kwargs=None, bas_kwargs=None):
    pso_kwargs = pso_kwargs or dict(num_particles=30, max_iter=300)
    bas_kwargs = bas_kwargs or dict(max_iter=1500, d0=0.5, step_size0=0.1,
                                    decay_rate=0.999)
    gbest, _, hist_pso = run_pso(obj, **pso_kwargs)
    best_x, best_f, hist_bas = run_bas(obj, x0=gbest, **bas_kwargs)
    return best_x, best_f, hist_pso + hist_bas


def run_experiment(algo_fn, target_pos, n_runs=20, seed0=0, **kwargs):
    runs = []
    for r in range(n_runs):
        np.random.seed(seed0 + r)
        obj = ObjectiveFunction(target_pos)
        t0 = time.perf_counter()
        best_x, best_f, iter_hist = algo_fn(obj, **kwargs)
        elapsed = time.perf_counter() - t0
        runs.append({
            "best_f": best_f,
            "best_x": best_x,
            "time": elapsed,
            "n_evals": obj.n_evals,
            "eval_history": obj.history,   # (n_evals, best_so_far)
            "iter_history": iter_hist,     # melhor por iteracao/geracao
        })
    return runs


def summarize(name, runs):
    fits = np.array([r["best_f"] for r in runs])
    times = np.array([r["time"] for r in runs])
    evals = np.array([r["n_evals"] for r in runs])
    return {
        "algoritmo": name,
        "melhor": float(np.min(fits)),
        "pior": float(np.max(fits)),
        "media": float(np.mean(fits)),
        "desvio": float(np.std(fits)),
        "tempo_medio_s": float(np.mean(times)),
        "avaliacoes_medias": float(np.mean(evals)),
    }


def print_table(summaries):
    cols = ["algoritmo", "melhor", "pior", "media", "desvio",
            "tempo_medio_s", "avaliacoes_medias"]
    widths = {c: max(len(c), 12) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for s in summaries:
        row = []
        for c in cols:
            v = s[c]
            row.append((v if isinstance(v, str) else f"{v:.6g}").ljust(widths[c]))
        print(" | ".join(row))

def avg_iteration_curve(runs):
    hists = [np.asarray(r["iter_history"], dtype=float) for r in runs]
    L = min(len(h) for h in hists)
    mat = np.array([h[:L] for h in hists])
    return np.arange(1, L + 1), mat.mean(axis=0), mat.std(axis=0)


def avg_evaluation_curve(runs, n_points=300):
    max_common = min(r["eval_history"][-1][0] for r in runs)
    grid = np.linspace(1, max_common, n_points)
    curves = []
    for r in runs:
        ev = np.array([e for e, _ in r["eval_history"]], dtype=float)
        ft = np.array([f for _, f in r["eval_history"]], dtype=float)
        idx = np.clip(np.searchsorted(ev, grid, side="right") - 1, 0, len(ft) - 1)
        curves.append(ft[idx])
    curves = np.array(curves)
    return grid, curves.mean(axis=0), curves.std(axis=0)


if __name__ == "__main__":
    target = np.array([0.5, 0.3, 0.4])
    N = 5  # use 20+ nos experimentos finais

    print(f"Alvo: {target} | {N} execucoes por algoritmo (demo)\n")

    algos = {
        "GA":  (run_ga,  dict(pop_size=50, generations=120)),
        "PSO": (run_pso, dict(num_particles=30, max_iter=199)),
        "BAS": (run_bas, dict(max_iter=2000)),
    }

    summaries = []
    for name, (fn, kw) in algos.items():
        runs = run_experiment(fn, target, n_runs=N, **kw)
        s = summarize(name, runs)
        summaries.append(s)
        print(f"[{name}] avaliacoes/execucao ~ {s['avaliacoes_medias']:.0f}")

    print()
    print_table(summaries)