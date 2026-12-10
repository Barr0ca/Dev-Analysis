import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata

# Valores críticos q_alpha do teste de Nemenyi, nível de 5% (DEMŠAR, 2006,
# Tabela 5), indexados pelo número de classificadores comparados.
NEMENYI_Q_005 = {
  2: 1.960,
  3: 2.343,
  4: 2.569,
  5: 2.728,
  6: 2.850,
  7: 2.949,
  8: 3.031,
  9: 3.102,
  10: 3.164,
}


def critical_difference(scores: dict) -> dict:
  """Teste de Friedman, postos médios e diferença crítica de Nemenyi.

  `scores` mapeia o nome de cada classificador às acurácias das partes da
  validação cruzada (um valor por parte). Cada parte é um bloco: dentro
  dele, a maior acurácia recebe posto 1 e os empates dividem os postos.
  """
  names = list(scores)
  k = len(names)
  if k not in NEMENYI_Q_005:
    raise ValueError("A tabela de Nemenyi cobre de 2 a 10 classificadores.")

  # Linhas = blocos (partes da validação cruzada), colunas = classificadores
  matrix = np.column_stack([np.asarray(scores[name], dtype=float) for name in names])
  blocks = matrix.shape[0]

  ranks = np.array([rankdata(-row) for row in matrix])
  average_ranks = pd.Series(ranks.mean(axis=0), index=names).sort_values()

  statistic, p_value = friedmanchisquare(*matrix.T)
  critical = NEMENYI_Q_005[k] * np.sqrt(k * (k + 1) / (6 * blocks))

  # Grupos de classificadores cujos postos diferem menos que a diferença
  # crítica (as barras do diagrama). Só os grupos maximais são mantidos.
  ordered = list(average_ranks.index)
  values = average_ranks.to_numpy()
  groups = []
  for start in range(k):
    end = start
    while end + 1 < k and values[end + 1] - values[start] <= critical:
      end += 1
    if end > start and not any(
      start >= g_start and end <= g_end for g_start, g_end in groups
    ):
      groups.append((start, end))

  return {
    "ranks": average_ranks,
    "friedman_chi2": statistic,
    "friedman_p": p_value,
    "degrees_of_freedom": k - 1,
    "critical_difference": critical,
    "blocks": blocks,
    "groups": [[ordered[i] for i in range(s, e + 1)] for s, e in groups],
  }


def _comma(value: float, decimals: int) -> str:
  return f"{value:.{decimals}f}".replace(".", ",")


def critical_difference_chart(result: dict):
  """Diagrama de diferença crítica: postos médios no eixo, melhores à direita."""
  ranks = result["ranks"]
  critical = result["critical_difference"]
  names = list(ranks.index)
  values = ranks.to_numpy()
  k = len(names)

  # Posição no eixo: o melhor posto (menor valor) fica à direita
  position = {name: (k + 1) - rank for name, rank in zip(names, values)}

  half = (k + 1) // 2
  best, worst = names[:half], names[half:]

  fig, ax = plt.subplots(figsize=(9, 3.6))
  ax.set_xlim(-0.6, k + 1.6)
  ax.set_ylim(-0.8 - 0.55 * max(len(best), len(worst)), 1.5)
  ax.axis("off")

  # Eixo principal com os postos de 1 (direita) a k (esquerda)
  ax.plot([1, k], [0, 0], color="black", linewidth=1.2)
  for tick in range(1, k + 1):
    ax.plot([tick, tick], [0, 0.08], color="black", linewidth=1.2)
    ax.text(tick, 0.16, str(k + 1 - tick), ha="center", va="bottom", fontsize=10)

  # Barra com o tamanho da diferença crítica
  cd_left = 1
  ax.plot([cd_left, cd_left + critical], [1.0, 1.0], color="black", linewidth=1.2)
  for edge in (cd_left, cd_left + critical):
    ax.plot([edge, edge], [0.94, 1.06], color="black", linewidth=1.2)
  ax.text(
    cd_left + critical / 2,
    1.12,
    f"Diferença crítica = {_comma(critical, 3)}",
    ha="center",
    va="bottom",
    fontsize=10,
  )

  # Rótulos: a metade de melhor posto à direita, a outra à esquerda.
  # O pior da metade esquerda e o melhor da metade direita ficam mais perto do eixo.
  label_gap = 0.55
  first_level = -0.75
  for index, name in enumerate(best):
    y = first_level - label_gap * index
    x = position[name]
    ax.plot([x, x, k + 0.35], [0, y, y], color="black", linewidth=0.9)
    ax.text(
      k + 0.45,
      y,
      f"{name} ({_comma(ranks[name], 2)})",
      ha="left",
      va="center",
      fontsize=10,
    )
  for index, name in enumerate(reversed(worst)):
    y = first_level - label_gap * index
    x = position[name]
    ax.plot([x, x, 0.65], [0, y, y], color="black", linewidth=0.9)
    ax.text(
      0.55,
      y,
      f"{name} ({_comma(ranks[name], 2)})",
      ha="right",
      va="center",
      fontsize=10,
    )

  # Barras horizontais: classificadores sem diferença estatística relevante
  for level, group in enumerate(result["groups"]):
    xs = [position[name] for name in group]
    y = -0.22 - 0.16 * level
    ax.plot(
      [min(xs) - 0.04, max(xs) + 0.04],
      [y, y],
      color="black",
      linewidth=3.2,
      solid_capstyle="round",
    )

  fig.tight_layout()
  fig.savefig("./reports/figures/critical_difference.png", dpi=150)
  plt.close(fig)


def print_critical_difference(result: dict):
  print("\nTeste de Friedman e diferença crítica (Nemenyi, 5%):")
  print(
    f"Friedman: chi2 = {result['friedman_chi2']:.2f}, "
    f"gl = {result['degrees_of_freedom']}, p = {result['friedman_p']:.4f}"
  )
  print(
    f"Diferença crítica: {result['critical_difference']:.3f} "
    f"({result['blocks']} blocos)"
  )
  print("Postos médios (1 = maior acurácia):")
  print(result["ranks"].round(2))
  print("Grupos sem diferença relevante:", result["groups"])