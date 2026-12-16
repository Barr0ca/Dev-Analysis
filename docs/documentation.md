# Impacto das redes sociais na saúde mental de estudantes

Projeto da disciplina de Análise de Dados, desenvolvido em dupla por **Ian de Araújo** e **Jardson Alan**.

## Objetivo

Este estudo analisa dados de 4.500 estudantes, do ensino médio à pós-graduação, para identificar perfis de uso de redes sociais e comparar métodos de aprendizado de máquina na previsão do impacto geral (`Overall_Impact`, com as classes `Beneficial`, `Neutral` e `Negative`).

Dois tipos de aprendizado de máquina são aplicados às mesmas sete medidas numéricas (`Age`, `Daily_Usage_Hours`, `Weekend_Extra_Hours`, `Sleep_Duration_Hours`, `Sleep_Quality_Score`, `Perceived_Stress_Score` e `Academic_Performance_GPA`): o agrupamento (`KMeans` e agrupamento hierárquico com ligação de Ward) e a classificação (Naive Bayes gaussiano, árvore de decisão, k-NN, MLP e SVM). Os classificadores são comparados por validação cruzada de cinco partes, e as diferenças entre eles são avaliadas pelo teste de Friedman e pelo diagrama de diferença crítica. `Mental_Health_Index` e `Student_ID` não entram nos modelos.

## Conjunto de dados

O arquivo `data/raw/dataset.csv` reúne respostas de **4.500 estudantes**, do ensino médio à pós-graduação, sobre tempo de tela, sono, estresse e desempenho acadêmico. São **16 atributos** demográficos, comportamentais e psicométricos. A fonte é o dataset [Impact of Social Media on Life](https://www.kaggle.com/datasets/harishyadav0506/impact-of-social-media-on-life), publicado por Harish Yadav no Kaggle sob licença CC0 (domínio público). No Kaggle o arquivo se chama `Social_media_impact_on_life.csv`.

No arquivo local não há valores ausentes em `Mental_Health_Index` nem em `Daily_Usage_Hours`. Há ausências em `Perceived_Stress_Score` (46 registros) e em `Academic_Performance_GPA` (85 registros).

### Atributos

| Atributo                      | Tipo       | Descrição                                                                                    |
| ----------------------------- | ---------- | -------------------------------------------------------------------------------------------- |
| `Student_ID`                  | Texto      | Identificador único do estudante                                                             |
| `Age`                         | Inteiro    | Idade em anos completos (15 a 26)                                                            |
| `Gender`                      | Categórico | Gênero informado: Female, Male, Non-Binary, Prefer not to say                                |
| `Academic_Level`              | Categórico | Nível acadêmico: High School, Undergraduate ou Postgraduate                                  |
| `Primary_Platform`            | Categórico | Plataforma mais usada: Instagram, TikTok, YouTube, Snapchat, X (Twitter), Reddit ou LinkedIn |
| `Daily_Usage_Hours`           | Numérico   | Tempo médio diário em redes sociais, em horas                                                |
| `Weekend_Extra_Hours`         | Numérico   | Horas extras de tela nos fins de semana, em relação aos dias de semana                       |
| `Device_Type`                 | Categórico | Dispositivo principal: Smartphone, Laptop/PC ou Tablet                                       |
| `Sleep_Duration_Hours`        | Numérico   | Duração média do sono por noite, em horas                                                    |
| `Sleep_Quality_Score`         | Inteiro    | Qualidade do sono autodeclarada, de 1 (muito ruim) a 5 (excelente)                           |
| `Late_Night_Usage`            | Booleano   | Uso frequente de tela depois da meia-noite                                                   |
| `Social_Comparison_Frequency` | Categórico | Frequência de comparação social: Never, Rarely, Sometimes, Frequently ou Always              |
| `Perceived_Stress_Score`      | Numérico   | Estresse percebido na escala PSS, de 0 a 40                                                  |
| `Mental_Health_Index`         | Inteiro    | Índice composto de bem-estar. No arquivo, de 32 a 98                                            |
| `Academic_Performance_GPA`    | Numérico   | GPA acumulado. No arquivo, de 1,9 a 4,0                                                      |
| `Overall_Impact`              | Categórico | Classificação do impacto geral: Beneficial, Neutral ou Negative                              |

## Pré-processamento

Registro de 23 de outubro de 2026. O fluxo desta etapa é o `main.py`, sobre `data/raw/dataset.csv`.

A leitura fica em `src/data/load_data.py` e devolve a tabela inteira. As 4.500 linhas permanecem, porque a ausência está em células de duas colunas: 46 registros em `Perceived_Stress_Score` e 85 em `Academic_Performance_GPA`. `Mental_Health_Index` e `Daily_Usage_Hours` seguem com os valores observados.

`src/preprocessing/clean_data.py` mantém as colunas numéricas: `Age`, `Daily_Usage_Hours`, `Weekend_Extra_Hours`, `Sleep_Duration_Hours`, `Sleep_Quality_Score`, `Perceived_Stress_Score`, `Mental_Health_Index` e `Academic_Performance_GPA`. `Student_ID` e os atributos categóricos ou booleanos ficam fora desta etapa. Média e padronização se aplicam às medidas numéricas. `Age` permanece na tabela e define o grupo do preenchimento.

Cada vazio de estresse e de GPA recebe a média truncada de 10% em cada extremidade, calculada em `src/calculations/descriptive_statistics.py` entre os estudantes da mesma idade. O preenchimento grava esse valor só na célula vazia.

As colunas numéricas estão em escalas diferentes: idade de 15 a 26 anos, horas de uso, de sono e de fim de semana, qualidade do sono de 1 a 5, estresse de 0 a 40, índice de saúde mental de 32 a 98 e GPA de 1,9 a 4,0. `src/preprocessing/standardize_data.py` aplica `StandardScaler`. Cada coluna numérica passa a ter média 0 e desvio-padrão 1.

`src/visualization/charts.py` grava `reports/figures/comparison.png`. A figura compara `Age` e `Mental_Health_Index` antes e depois da padronização: a nuvem de pontos conserva o desenho, e os eixos passam a estar em desvios-padrão.

## Agrupamento de dados

Registro de 1 de novembro de 2026. A etapa de agrupamento foi implementada em `src/clustering/grouping.py` e é chamada pelo `main.py` depois do pré-processamento inicial.

Para formar os grupos, são utilizadas as colunas numéricas `Age`, `Daily_Usage_Hours`, `Weekend_Extra_Hours`, `Sleep_Duration_Hours`, `Sleep_Quality_Score`, `Perceived_Stress_Score` e `Academic_Performance_GPA`. `Student_ID` não participa dos cálculos porque é apenas um identificador. `Mental_Health_Index` também não entra nas variáveis do agrupamento.

Os valores ausentes de estresse e GPA são preenchidos com a média truncada por idade. Em seguida, as variáveis são padronizadas com `StandardScaler`, evitando que uma coluna com escala maior domine o cálculo das distâncias.

São aplicados dois algoritmos de agrupamento:

1. `KMeans`, um algoritmo particional baseado em centroides;
2. `AgglomerativeClustering`, um algoritmo hierárquico.

O `KMeans` é testado com valores de `k` entre 2 e 6, com `init="k-means++"`, `n_init=20` e `random_state=42`. O valor escolhido é aquele que apresenta o maior `Silhouette Score` (`k = 2`, com 0,2993). O modelo final repete o `KMeans` com esse `k`, `n_init=50`, `max_iter=500` e a mesma semente. O número de grupos é o mesmo no agrupamento hierárquico, que usa `linkage="ward"` (distância euclidiana), para permitir a comparação entre os algoritmos.

A avaliação dos grupos utiliza as métricas internas `Silhouette Score`, `Calinski-Harabasz` e `Davies-Bouldin`. Também são calculadas as métricas externas `Adjusted Rand Index` e `Normalized Mutual Information`, comparando os agrupamentos com a rotulação existente na coluna `Overall_Impact`.

`Overall_Impact` não é utilizado como entrada dos algoritmos. Ele é reservado como rótulo externo e possui as classes `Beneficial`, `Neutral` e `Negative`. A comparação também é apresentada em duas tabelas cruzadas: uma entre `Overall_Impact` e os clusters do `KMeans`, e outra entre `Overall_Impact` e os clusters do algoritmo hierárquico.

Além das métricas, é calculado o perfil médio dos clusters do `KMeans` para as variáveis utilizadas no agrupamento. Esse perfil permite interpretar as características de cada grupo, como tempo de uso, duração do sono, estresse e desempenho acadêmico.

Resultados: o maior `Silhouette Score` foi 0,2993, em `k = 2`, que também teve o maior `Calinski-Harabasz` (2.307,90), o menor `Davies-Bouldin` (1,2769) e o maior `Adjusted Rand Index` (0,4106). A `Normalized Mutual Information` foi um pouco maior em `k = 3` (0,3859 contra 0,3778). Com `k = 2`, o hierárquico teve silhueta 0,2442, `Calinski-Harabasz` 1.829,67, `Davies-Bouldin` 1,4573, ARI 0,2505 e NMI 0,2421. No perfil médio do `KMeans`, o grupo 0 reúne maior uso diário (7,94 horas), menos sono (5,56 horas), pior qualidade do sono (1,48), mais estresse (20,02) e GPA mais baixo (3,08), e o grupo 1 inverte esse perfil (3,92 horas, 7,30 horas, 2,99, 10,12 e 3,61). Os 165 registros `Negative` ficam no grupo 0 nos dois algoritmos.

Ordem executada por `python main.py`, na raiz do projeto:

1. Carregar `data/raw/dataset.csv`
2. Selecionar as colunas numéricas
3. Preencher ausentes com a média truncada por idade
4. Padronizar com `StandardScaler`
5. Salvar a comparação de `Age` e `Mental_Health_Index`
6. Selecionar as variáveis utilizadas no agrupamento
7. Testar valores de `k` no `KMeans`
8. Executar o `KMeans` e o agrupamento hierárquico
9. Calcular as métricas e comparar os clusters com `Overall_Impact`
10. Executar o Naive Bayes, a árvore de decisão, o k-NN, a MLP e o SVM, cada um com validação cruzada, e gravar os gráficos da classificação
11. Calcular o teste de Friedman e gravar o diagrama de diferença crítica
12. Imprimir no terminal os resultados do agrupamento

## Classificação com Naive Bayes

Registro de 9 de novembro de 2026. A etapa foi implementada em `src/classifiers/naive_bayes.py` e é chamada pelo `main.py` depois do agrupamento.

O atributo previsto é `Overall_Impact`, com as classes `Beneficial` (3.681 registros), `Neutral` (654) e `Negative` (165). As entradas vêm de `prepare_data`, em `src/clustering/grouping.py`: as sete colunas numéricas do agrupamento, com os vazios de estresse e de GPA preenchidos pela média truncada por idade. É usada a primeira saída da função, na escala original, sem padronizar. `Student_ID` e `Mental_Health_Index` não entram, e a classe também não é usada como entrada.

Os registros são divididos em treino e teste, com 33% para teste e `random_state=125`. Essa mesma divisão é usada nos outros classificadores, o que permite compará-los.

O modelo é o `GaussianNB`, adequado a colunas numéricas. Não há busca de hiperparâmetros. O desempenho é medido por `cross_val_score`, com 5 partes e acurácia, sobre o conjunto inteiro. A média foi 0,9238 e o desvio-padrão 0,0090. No recorte de teste, a acurácia foi 0,9178. A classe `Negative` foi bem recuperada (49 de 52 acertos), e a maior troca ocorreu entre `Beneficial` e `Neutral` (84 registros `Beneficial` previstos como `Neutral`).

## Classificação com árvore de decisão

Registro de 9 de novembro de 2026. A etapa foi implementada em `src/classifiers/tree_decision.py` e é chamada pelo `main.py` depois do Naive Bayes. As entradas, a classe prevista e a divisão treino/teste são as mesmas do Naive Bayes.

O modelo é o `DecisionTreeClassifier`, com hiperparâmetros escolhidos por `GridSearchCV` só no recorte de treino, com 5 partes internas e acurácia como critério. A grade combina:

1. `criterion`: `gini` ou `entropy`;
2. `max_depth`: 3, 5, 7, 10 ou sem limite;
3. `min_samples_split`: 2, 5 ou 10;
4. `min_samples_leaf`: 1, 2 ou 4.

O conjunto escolhido foi `gini`, `max_depth=7`, `min_samples_split=10` e `min_samples_leaf=4`. Uma árvore nova, com esses hiperparâmetros, foi avaliada por `cross_val_score` (5 partes, acurácia) sobre o conjunto inteiro. A média foi 0,9480 e o desvio-padrão 0,0074. No recorte de teste, a acurácia foi 0,9434. A árvore acertou 1.186 dos 1.204 `Beneficial` e 44 dos 52 `Negative`. O `Neutral` foi a classe mais confundida: 51 desses registros foram previstos como `Beneficial`.

Os gráficos da classificação (contagem das classes, validação cruzada das cinco partes e matrizes de confusão) são gravados por `classification_charts`, em `src/visualization/charts.py`, em `reports/figures/`. O artigo da etapa está em `docs/article/classificacao/classificacao.tex`.

## Classificação com k-NN

Registro de 15 de novembro de 2026. A etapa foi implementada em `src/classifiers/knn.py` e é chamada pelo `main.py` depois do Naive Bayes e da árvore de decisão. Os gráficos ficam em `knn_charts`, em `src/visualization/charts.py`.

O atributo previsto é `Overall_Impact`. As entradas vêm de `prepare_data`, em `src/clustering/grouping.py`: as sete colunas numéricas do agrupamento, com média truncada por idade nos vazios. Como nos classificadores anteriores, é usada a primeira saída da função, na escala original, sem padronizar. Por isso a distância euclidiana do k-NN é calculada nessa escala. `Student_ID` e `Mental_Health_Index` não entram.

O recorte é o mesmo dos outros classificadores: 33% dos registros para teste e `random_state=125`.

O `GridSearchCV` escolhe o valor de `k` só no recorte de treino, com `KNeighborsClassifier`, `k` ímpar de 1 a 31 (para evitar empates na votação), 5 partes internas e acurácia como critério. O melhor valor foi `k = 3`.

O desempenho é medido por `cross_val_score`, com 5 partes e acurácia, usando um k-NN novo com o `k` escolhido sobre o conjunto inteiro. A média foi 0,9444 e o desvio-padrão 0,0065. No recorte de teste a acurácia foi 0,9401 e a ROC AUC (um contra os demais, média macro) foi 0,9422. Para comparação, o Naive Bayes teve média 0,9238 e a árvore de decisão 0,9480.

São gravados `reports/figures/knn_k_selection.png` (acurácia por `k`), `knn_cross_validation.png` (as cinco partes dos três classificadores) e `knn_confusion_matrix.png` (matriz do teste). O artigo da etapa está em `docs/article/knn/knn.tex`.

## Classificação com MLP e SVM

Registro de 22 de novembro de 2026. A etapa foi implementada em `src/classifiers/mlp.py` e `src/classifiers/svm.py`, e é chamada pelo `main.py` depois do k-NN. Os gráficos ficam em `rna_svm_charts`, em `src/visualization/charts.py`.

O atributo previsto é `Overall_Impact`. As entradas vêm de `prepare_data`, em `src/clustering/grouping.py`: as sete colunas numéricas do agrupamento, com média truncada por idade nos vazios. Como nos classificadores anteriores, é usada a primeira saída da função, na escala original. Aqui, porém, a padronização com `StandardScaler` fica dentro de um `Pipeline`, antes do modelo, porque MLP e SVM são sensíveis à escala. Assim, a padronização é aprendida só nos dados de treino de cada parte da busca e da validação cruzada, sem vazamento. `Student_ID` e `Mental_Health_Index` não entram. O recorte é o mesmo dos outros classificadores: 33% dos registros para teste e `random_state=125`.

A rede neural é o `MLPClassifier`, com `adam`, até 500 iterações e parada antecipada (20% do treino como validação interna e 20 iterações sem melhora). O `GridSearchCV` escolhe os hiperparâmetros só no recorte de treino, com 5 partes internas e acurácia como critério. A grade tem 48 combinações:

1. `hidden_layer_sizes`: `(32,)`, `(32, 16)`, `(64, 32)` ou `(64, 32, 16)`;
2. `activation`: `relu` ou `tanh`;
3. `alpha`: 0,0001, 0,001 ou 0,01;
4. `learning_rate_init`: 0,001 ou 0,01.

O conjunto escolhido foi `(64, 32)`, `relu`, `alpha=0.0001` e `learning_rate_init=0.01`, com 27 iterações. A taxa de aprendizado escolhida é o maior valor da grade.

O SVM é o `SVC`, também com `GridSearchCV` (5 partes, acurácia). A grade tem 40 combinações. O kernel `linear` é testado com `C` de 0,1, 1, 10 ou 100 e com `class_weight` `None` ou `balanced`. O kernel `rbf` é testado com os mesmos valores e com `gamma` `scale`, 0,01, 0,1 ou 1. O `gamma` só vale para o `rbf`, por isso o kernel linear tem uma grade própria. O conjunto escolhido foi kernel `linear`, `C=1` e `class_weight=None`.

O desempenho de cada modelo é medido por `cross_val_score`, com 5 partes e acurácia, usando um modelo novo com os hiperparâmetros escolhidos sobre o conjunto inteiro. A MLP teve média 0,9596 e desvio-padrão 0,0057, e o SVM, 0,9633 e 0,0017. No recorte de teste, a acurácia foi 0,9401 na MLP e 0,9596 no SVM, e a ROC AUC (um contra os demais, média macro) foi 0,9912 e 0,9896. No SVM, a AUC usa a distância à fronteira de decisão em vez de probabilidades. Para comparação, o Naive Bayes teve média 0,9238, a árvore de decisão 0,9480 e o k-NN 0,9444.

São gravados `reports/figures/models_cross_validation.png` (média e desvio dos cinco classificadores), `mlp_training.png` (perda e validação interna da MLP) e `mlp_svm_confusion_matrices.png` (matrizes do teste). O artigo da etapa está em `docs/article/rna_svm/rna_svm.tex`.

## Comparação estatística dos classificadores

Registro de 15 de dezembro de 2026. A etapa foi implementada em `src/visualization/critical_difference.py` e é chamada pelo `main.py` depois dos gráficos da MLP e do SVM, com as funções `critical_difference`, `critical_difference_chart` e `print_critical_difference`. Ela depende do `scipy`, listado em `requirements.txt`.

As acurácias das cinco partes da validação cruzada (`scores`) dos cinco classificadores formam cinco blocos. Em cada bloco, a maior acurácia recebe posto 1 e os empates dividem os postos (`scipy.stats.rankdata`). O teste de Friedman (`scipy.stats.friedmanchisquare`) verifica se os classificadores têm desempenho equivalente. A diferença crítica do teste de Nemenyi, no nível de 5%, é `CD = q × √(k(k + 1) / 6N)`, em que `k` é o número de classificadores, `N` é o número de blocos e `q` vem da tabela de Nemenyi (2,728 para `k = 5`). O script cobre de 2 a 10 classificadores. Com `k = 5` e `N = 5`, `CD = 2,728`.

O teste de Friedman rejeita a hipótese de desempenho igual (χ² = 19,19, 4 graus de liberdade, p = 0,0007). Os postos médios são 1,10 para o SVM, 1,90 para a MLP, 3,20 para a árvore de decisão, 3,80 para o k-NN e 5,00 para o Naive Bayes. As únicas separações acima da diferença crítica são as do Naive Bayes em relação ao SVM (3,90) e à MLP (3,10). SVM, MLP, árvore de decisão e k-NN não se separam entre si, e a árvore e o k-NN também não se separam do Naive Bayes. Como as cinco partes da validação cruzada compartilham dados de treino, o resultado é indicativo.

O diagrama é gravado em `reports/figures/critical_difference.png`, com os melhores postos à direita e barras horizontais ligando os classificadores que o teste não separa.

## Artigo científico

Registro de 15 de dezembro de 2026. O artigo final reúne Introdução, Metodologia, Resultados e discussão, Conclusão e Referências, em documento à parte (Google Docs). Ele usa as figuras de `reports/figures/`: `comparison.png` (pré-processamento), `models_cross_validation.png` (validação cruzada dos cinco classificadores) e `critical_difference.png` (diagrama de diferença crítica). Os artigos de cada etapa, em `docs/article/`, documentam o pré-processamento, o agrupamento, a classificação, o k-NN e a MLP com SVM.