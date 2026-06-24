import matplotlib.pyplot as plt
import numpy as np

from metaheuristics import (
    forward_kinematics, JOINT_LIMITS,
    run_ga, run_pso, run_bas, run_pso_bas,
    run_experiment, summarize, print_table,
    avg_iteration_curve, avg_evaluation_curve,
)

TARGET = np.array([0.5, 0.3, 0.4])   # posicao (x, y, z) desejada [m]
N_RUNS = 20                          # >= 20 execucoes independentes

# Orcamento ~15000 avaliacoes em cada algoritmo:
#   GA : 50 * 300              = 15000
#   PSO: 30 * (499 + 1)        = 15000
#   BAS: 1 + 3 * 5000          ~ 15000
ALGOS = {
    "GA":      (run_ga,      dict(pop_size=50, generations=300)),
    "PSO":     (run_pso,     dict(num_particles=30, max_iter=499)),
    "BAS":     (run_bas,     dict(max_iter=5000)),
    "Hibrido": (run_pso_bas, dict()),
}
COR = {"GA": "#E8833A", "PSO": "#0D9488", "BAS": "#6366F1", "Hibrido": "#DB2777"}

# Execucao
results = {}
summaries = []
for name, (fn, kw) in ALGOS.items():
    print(f"Rodando {name} ({N_RUNS} execucoes)...")
    runs = run_experiment(fn, TARGET, n_runs=N_RUNS, **kw)
    results[name] = runs
    summaries.append(summarize(name, runs))

print("\n=== TABELA COMPARATIVA ===")
print_table(summaries)

# ANGULOS ARTICULARES ENCONTRADOS
# Para cada algoritmo, pega a MELHOR execucao (menor erro) e mostra a solucao.
print("\n=== ANGULOS ARTICULARES PARA A POSICAO-ALVO ===")
print(f"Alvo (x, y, z) = ({TARGET[0]:.4f}, {TARGET[1]:.4f}, {TARGET[2]:.4f}) m\n")

melhor_global = None
for name in ALGOS:
    melhor_run = min(results[name], key=lambda r: r["best_f"])
    q = melhor_run["best_x"]
    pos = forward_kinematics(q)
    erro = float(np.linalg.norm(pos - TARGET))
    q_deg = np.degrees(q)
    print(f"[{name}]  erro = {erro:.3e} m")
    print("   theta (graus): " + ", ".join(f"q{i+1}={a:+7.2f}" for i, a in enumerate(q_deg)))
    print(f"   posicao obtida: ({pos[0]:.5f}, {pos[1]:.5f}, {pos[2]:.5f}) m")
    if melhor_global is None or erro < melhor_global[0]:
        melhor_global = (erro, name, q_deg, pos)

erro, name, q_deg, pos = melhor_global
print("\n--- MELHOR SOLUCAO GLOBAL (cinematica inversa) ---")
print(f"Algoritmo: {name} | erro = {erro:.3e} m")
print("theta* (graus): " + ", ".join(f"q{i+1}={a:+7.2f}" for i, a in enumerate(q_deg)))
print("theta* (rad):   " + ", ".join(f"{np.radians(a):+.4f}" for a in q_deg))

# Graficos
plt.rcParams.update({"font.size": 12})

# 1) Convergencia por iteracao (3 algoritmos base)
fig1, ax1 = plt.subplots(figsize=(7.5, 4.6))
for nm in ["GA", "PSO", "BAS"]:
    it, mean, _ = avg_iteration_curve(results[nm])
    ax1.plot(it, mean, label=nm, color=COR[nm], linewidth=2.2)
ax1.set_yscale("log")
ax1.set_xlabel("Iteracao / Geracao")
ax1.set_ylabel(f"Melhor fitness (media de {N_RUNS} execucoes)")
ax1.set_title("Convergencia por iteracao")
ax1.grid(True, which="both", linestyle="--", alpha=0.35)
ax1.legend(frameon=False)
fig1.tight_layout()
fig1.savefig("conv_iteracoes.png", dpi=150)

# 2) Convergencia por avaliacoes (principal) -- inclui o hibrido
fig2, ax2 = plt.subplots(figsize=(7.5, 4.6))
for nm in ALGOS:
    ev, mean, _ = avg_evaluation_curve(results[nm])
    ax2.plot(ev, mean, label=nm, color=COR[nm], linewidth=2.2)
ax2.set_yscale("log")
ax2.set_xlabel("No de avaliacoes da funcao objetivo")
ax2.set_ylabel(f"Melhor fitness (media de {N_RUNS} execucoes)")
ax2.set_title("Convergencia por avaliacoes (comparacao justa)")
ax2.grid(True, which="both", linestyle="--", alpha=0.35)
ax2.legend(frameon=False)
fig2.tight_layout()
fig2.savefig("conv_avaliacoes.png", dpi=150)

# 3) Boxplot de robustez (fitness final das execucoes)
fig3, ax3 = plt.subplots(figsize=(7.5, 4.6))
nomes = list(ALGOS.keys())
dados = [[r["best_f"] for r in results[n]] for n in nomes]
bp = ax3.boxplot(dados, tick_labels=nomes, patch_artist=True,
                 medianprops=dict(color="black"))
for patch, n in zip(bp["boxes"], nomes):
    patch.set_facecolor(COR[n])
    patch.set_alpha(0.75)
ax3.set_yscale("log")
ax3.set_ylabel("Erro de posicao final (m)")
ax3.set_title("Robustez - dispersao entre execucoes")
ax3.grid(True, which="both", axis="y", linestyle="--", alpha=0.35)
fig3.tight_layout()
fig3.savefig("robustez_boxplot.png", dpi=150)

print("\nFiguras salvas: conv_iteracoes.png, conv_avaliacoes.png, robustez_boxplot.png")

plt.show()