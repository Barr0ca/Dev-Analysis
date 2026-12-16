# Impacto das redes sociais na saúde mental de estudantes

Projeto da disciplina de Análise de Dados, desenvolvido em dupla por **Ian de Araújo** e **Jardson Alan**.

O estudo usa dados de 4.500 estudantes, do ensino médio à pós-graduação, para identificar perfis de uso de redes sociais (agrupamento) e comparar métodos de aprendizado de máquina na previsão do impacto geral (`Overall_Impact`, com as classes `Beneficial`, `Neutral` e `Negative`). O `Mental_Health_Index` e o `Student_ID` não entram nos modelos.

Os dados vêm do dataset [Impact of Social Media on Life](https://www.kaggle.com/datasets/harishyadav0506/impact-of-social-media-on-life), de Harish Yadav, sob licença CC0. No repositório, o arquivo está em `data/raw/dataset.csv`.

O registro passo a passo do que a equipe faz no repositório fica em [`docs/documentation.md`](docs/documentation.md).

## Métodos

Todos os métodos usam as mesmas sete medidas numéricas: `Age`, `Daily_Usage_Hours`, `Weekend_Extra_Hours`, `Sleep_Duration_Hours`, `Sleep_Quality_Score`, `Perceived_Stress_Score` e `Academic_Performance_GPA`.

- **Pré-processamento:** os vazios de estresse e de GPA recebem a média truncada de 10% entre os estudantes da mesma idade, e as colunas são padronizadas com `StandardScaler`.
- **Agrupamento:** `KMeans` (`k` de 2 a 6, escolhido pelo `Silhouette Score`) e agrupamento hierárquico com ligação de Ward, avaliados por métricas internas (`Silhouette`, `Calinski-Harabasz`, `Davies-Bouldin`) e externas (`Adjusted Rand Index` e `Normalized Mutual Information`, contra `Overall_Impact`).
- **Classificação de `Overall_Impact`:** Naive Bayes gaussiano, árvore de decisão, k-NN, MLP e SVM, com o mesmo recorte de teste (33%, `random_state=125`), hiperparâmetros escolhidos por `GridSearchCV` só no treino e validação cruzada de cinco partes.
- **Comparação estatística:** teste de Friedman e diagrama de diferença crítica (Nemenyi, nível de 5%).

## Principais resultados

| Etapa | Resultado |
| ----- | --------- |
| Agrupamento | `KMeans` com `k = 2`: silhueta 0,2993 e ARI 0,4106 com `Overall_Impact` (hierárquico: 0,2442 e 0,2505) |
| Classificação | Acurácia média na validação cruzada: SVM 0,9633, MLP 0,9596, árvore 0,9480, k-NN 0,9444 e Naive Bayes 0,9238 |
| Teste final | SVM 0,9596, árvore 0,9434, k-NN 0,9401, MLP 0,9401 e Naive Bayes 0,9178 |
| Comparação estatística | Friedman rejeita a igualdade (χ² = 19,19, p = 0,0007), mas só o Naive Bayes se separa do SVM e da MLP (diferença crítica de 2,728) |

## Estrutura de pastas

```text
.
├── data/
│   └── raw/
│       └── dataset.csv          # dados originais
├── docs/
│   ├── documentation.md         # registro do trabalho da equipe
│   └── article/                 # artigos de cada etapa (.tex e .pdf) e suas figuras
├── reports/
│   └── figures/                 # figuras geradas pelo main.py
├── src/
│   ├── calculations/            # estatísticas, como a média truncada
│   ├── classifiers/             # Naive Bayes, árvore de decisão, k-NN, MLP e SVM
│   ├── clustering/              # preparação das entradas, KMeans e agrupamento hierárquico
│   ├── data/                    # leitura do CSV
│   ├── preprocessing/           # limpeza e padronização
│   └── visualization/           # gráficos e diagrama de diferença crítica
├── main.py                      # executa o fluxo completo
├── requirements.txt
└── README.md
```

Cada pasta de `src/` tem um `readme.md` com a responsabilidade dos arquivos que ela contém.

## Como executar

É preciso ter Python 3 instalado.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

No Windows, ative o ambiente com `.venv\Scripts\activate`.

O script carrega o CSV, pré-processa os dados, executa o agrupamento e os cinco classificadores, calcula o teste de Friedman, grava as figuras em `reports/figures/` e imprime as métricas no terminal. A execução leva cerca de 1 minuto. A pasta `reports/figures/` precisa existir antes da execução.

As dependências são `matplotlib`, `numpy`, `pandas`, `scikit-learn` e `scipy`.

## Figuras geradas

| Arquivo | Conteúdo |
| ------- | -------- |
| `comparison.png` | Idade e índice de saúde mental antes e depois da padronização |
| `class_counts.png` | Distribuição das classes de `Overall_Impact` |
| `cross_validation.png` | Validação cruzada do Naive Bayes e da árvore de decisão |
| `confusion_matrices.png` | Matrizes de confusão do Naive Bayes e da árvore de decisão |
| `knn_k_selection.png` | Acurácia por valor de `k` no k-NN |
| `knn_cross_validation.png` | Validação cruzada de Naive Bayes, árvore e k-NN |
| `knn_confusion_matrix.png` | Matriz de confusão do k-NN |
| `mlp_training.png` | Perda e validação interna da MLP |
| `mlp_svm_confusion_matrices.png` | Matrizes de confusão da MLP e do SVM |
| `models_cross_validation.png` | Média e desvio-padrão dos cinco classificadores |
| `critical_difference.png` | Diagrama de diferença crítica dos cinco classificadores |