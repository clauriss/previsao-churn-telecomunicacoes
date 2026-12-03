# Previsão de Churn em Telecomunicações

### Análise comparativa entre K-Nearest Neighbors (KNN) e Regressão Logística

## Sobre o projeto

Este projeto tem como objetivo desenvolver, avaliar e comparar modelos de Machine Learning para prever o cancelamento de clientes (*Customer Churn*) em uma empresa de telecomunicações.

Foram utilizados dois algoritmos de classificação: **K-Nearest Neighbors (KNN)** e **Regressão Logística**. O estudo investiga a contribuição de diferentes grupos de características, identifica variáveis relevantes e avalia estratégias para melhorar a identificação de clientes com maior probabilidade de cancelamento.

O projeto foi desenvolvido como parte de um estudo acadêmico na área de Ciência da Computação.

## Objetivos

- Preparar e realizar o pré-processamento dos dados.
- Desenvolver modelos de classificação utilizando KNN e Regressão Logística.
- Investigar a contribuição de diferentes grupos de características.
- Identificar as variáveis mais relevantes por meio de Importância por Permutação.
- Avaliar a seleção de características e o ajuste do limiar de decisão.
- Comparar o desempenho dos modelos em um conjunto de teste independente.

## Base de dados

Foi utilizado o conjunto de dados **IBM Telco Customer Churn**, que contém informações sobre clientes de uma empresa de telecomunicações.

| Característica | Quantidade |
|---|---:|
| Registros | 7.043 |
| Colunas | 20 |
| Variáveis preditoras | 19 |
| Variável-alvo | 1 |

A variável-alvo é `Churn`, que indica se o cliente cancelou ou não o serviço.

A distribuição da variável-alvo é:

- **No:** 5.174 clientes (73,46%).
- **Yes:** 1.869 clientes (26,54%).

A base apresenta, portanto, um desbalanceamento entre as classes, aspecto considerado durante a avaliação dos modelos.

## Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Google Colab
- Jupyter Notebook

## Metodologia

### 1. Preparação dos dados

Foram realizadas conversões de tipos, tratamento de valores ausentes e análise dos registros duplicados.

A variável `TotalCharges`, originalmente armazenada como texto, foi convertida para formato numérico. Os 11 valores ausentes identificados foram preenchidos com zero, pois estavam associados a clientes com tempo de permanência igual a zero.

### 2. Pré-processamento

As variáveis foram divididas em dois grupos:

- **Numéricas:** `tenure`, `MonthlyCharges` e `TotalCharges`.
- **Categóricas:** as outras 16 variáveis preditoras.

Foram utilizadas as seguintes transformações:

- `StandardScaler`: padronização das variáveis numéricas.
- `OneHotEncoder`: codificação das variáveis categóricas.

As transformações foram organizadas em um `Pipeline`, evitando vazamento de dados durante o treinamento e a validação cruzada.

### 3. Separação dos dados

A base foi dividida de forma estratificada:

| Conjunto | Proporção | Registros |
|---|---:|---:|
| Treinamento | 60% | 4.225 |
| Validação | 20% | 1.409 |
| Teste | 20% | 1.409 |

O conjunto de teste permaneceu reservado para a avaliação final.

### 4. Treinamento dos modelos

Foi utilizado `GridSearchCV` com validação cruzada estratificada em cinco partes para selecionar os hiperparâmetros dos algoritmos.

As configurações selecionadas foram:

- **KNN:** 21 vizinhos, com pesos uniformes (`uniform`).
- **Regressão Logística:** C = 10, penalidade L2 e otimizador `liblinear`.

O F1-score da classe positiva (`Churn = Yes`) foi utilizado como critério principal de seleção.

### 5. Experimentos realizados

Foram conduzidos cinco experimentos para cada algoritmo:

1. **Modelo completo:** utilização das 19 variáveis preditoras.
2. **Grupos isolados:** treinamento utilizando apenas um grupo de características por vez.
3. **Remoção de grupos:** retirada de um grupo por vez, mantendo os demais.
4. **Importância por Permutação:** identificação das variáveis com maior contribuição preditiva.
5. **Seleção de características:** treinamento com as 15 variáveis mais relevantes.

Também foram realizadas análises complementares de ajuste do limiar de decisão (*threshold*) e aplicação de `RandomOverSampler` no KNN.

## Métricas de avaliação

Foram utilizadas cinco métricas:

- **Acurácia:** proporção total de previsões corretas.
- **Precisão:** proporção de previsões positivas que realmente correspondem a cancelamentos.
- **Recall:** proporção dos cancelamentos reais identificados pelo modelo.
- **F1-score:** média harmônica entre Precisão e Recall.
- **ROC-AUC:** capacidade de discriminação entre as classes considerando diferentes limiares.

O F1-score da classe positiva foi adotado como principal critério, considerando o desbalanceamento da base e o objetivo de identificar clientes que cancelaram.

## Resultados finais

Após os experimentos, os modelos completos foram mantidos para a avaliação final, utilizando os limiares selecionados na validação:

- KNN: 0,4.
- Regressão Logística: 0,3.

Os resultados no conjunto de teste foram:

| Métrica | KNN | Regressão Logística |
|---|---:|---:|
| Acurácia | **76,58%** | 74,88% |
| Precisão | **54,66%** | 51,85% |
| Recall | 68,98% | **75,13%** |
| F1-score | 60,99% | **61,35%** |
| ROC-AUC | 82,72% | **84,13%** |

### Interpretação

A Regressão Logística apresentou os melhores resultados em Recall, F1-score e ROC-AUC, enquanto o KNN obteve maior Acurácia e Precisão.

A diferença entre os F1-scores foi pequena, de 0,36 ponto percentual. A Regressão Logística identificou 23 cancelamentos reais a mais, enquanto o KNN produziu 47 falsos positivos a menos.

Assim, a escolha do modelo depende também do objetivo da empresa: identificar o maior número possível de clientes em risco ou reduzir a quantidade de alertas incorretos.

## Estrutura do repositório

```text
previsao-churn-telecomunicacoes/
│
├── README.md
├── previsao_churn.ipynb
├── requirements.txt
│
└── resultados/
    ├── distribuicao_churn.png
    ├── matriz_confusao_knn.png
    └── matriz_confusao_regressao_logistica.png
```

## Como executar o projeto

O notebook pode ser aberto diretamente no Google Colab ou em um ambiente Jupyter.

1. Clone o repositório:

```bash
git clone https://github.com/SEU-USUARIO/previsao-churn-telecomunicacoes.git
```

2. Acesse a pasta:

```bash
cd previsao-churn-telecomunicacoes
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
```

4. Abra o notebook no Jupyter ou importe o arquivo `.ipynb` para o Google Colab.

**Observação:** a base de dados original não está incluída no repositório. É necessário disponibilizá-la no ambiente de execução e ajustar o caminho de leitura no notebook, se necessário.

## Conclusão

O estudo demonstrou que tanto KNN quanto Regressão Logística podem ser utilizados na previsão de cancelamento de clientes em telecomunicações.

A Regressão Logística apresentou uma pequena vantagem no F1-score e maior capacidade de identificar cancelamentos reais, enquanto o KNN demonstrou maior precisão nas classificações positivas.

Os experimentos também evidenciaram a relevância de características como tempo de permanência (`tenure`), tipo de contrato (`Contract`) e serviço de internet (`InternetService`) para as previsões.

---

**Desenvolvido por:**

Clara de Lima Adriano  
Antonia Tamires Costa Veras

Ciência da Computação — IFCE, Campus Iguatu

## Licença

Este projeto possui finalidade acadêmica e educacional.
