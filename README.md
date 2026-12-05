# Análise e Previsão de Aprovação de Crédito | Machine Learning

## 📌 Visão Geral do Projeto

Este projeto tem como objetivo realizar uma **análise de risco de crédito utilizando técnicas de Machine Learning**, buscando identificar clientes com maior probabilidade de serem classificados como inadimplentes.

A proposta consiste em desenvolver modelos de classificação capazes de analisar informações demográficas, financeiras e profissionais dos clientes, auxiliando no processo de avaliação de risco e tomada de decisões relacionadas à concessão de crédito.

O projeto contempla um fluxo de trabalho de Ciência de Dados, incluindo análise exploratória, tratamento de dados, engenharia de atributos, pré-processamento, treinamento de modelos, validação cruzada, otimização de hiperparâmetros e avaliação de desempenho.

## 🎯 Objetivos

- Analisar características financeiras e demográficas dos clientes.
- Identificar padrões associados ao risco de crédito.
- Realizar limpeza e engenharia de atributos.
- Desenvolver modelos de Machine Learning para previsão de risco de crédito.
- Comparar diferentes algoritmos de classificação.
- Avaliar o desempenho dos modelos utilizando métricas adequadas para conjuntos de dados desbalanceados.

## 📂 Base de Dados

O projeto utiliza duas bases de dados:

**1. application_record.csv**

Contém informações sobre os clientes, incluindo:

- Gênero;
- Renda anual;
- Nível de escolaridade;
- Estado civil;
- Tipo de moradia;
- Número de filhos;
- Informações profissionais;
- Tamanho da família;
- Informações de contato.

**2. credit_record.csv**

Contém o histórico de pagamentos dos clientes, incluindo:

- Identificador do cliente;
- Registros mensais de pagamento;
- Status dos pagamentos.

As duas bases são integradas por meio do identificador do cliente, permitindo a construção da base final utilizada na modelagem.

## ⚙️ Etapas do Projeto

### 1. Análise Exploratória de Dados (EDA)

- Análise da estrutura e das características estatísticas dos dados.
- Identificação de valores ausentes.
- Identificação de registros duplicados.
- Análise da distribuição das variáveis.
- Detecção de valores discrepantes (outliers).
- Análise de variáveis numéricas e categóricas.

### 2. Limpeza e Tratamento dos Dados

- Tratamento de valores ausentes na variável de ocupação.
- Identificação de clientes sem vínculo empregatício.
- Remoção de variáveis irrelevantes.
- Remoção de registros duplicados.

### 3. Engenharia de Atributos (Feature Engineering)

Criação de novas variáveis para melhorar a representação do perfil dos clientes:

- `AGE`: Idade do cliente.
- `MONTHS_EMPLOYED`: Tempo de emprego em meses.
- `Per_Capita_Income`: Renda por integrante da família.
- `INCOME_BY_AGE`: Relação entre renda e idade.
- `NO_EMPLOYED`: Indicador de clientes sem vínculo empregatício ativo.

### 4. Construção da Variável-Alvo

A variável-alvo `BAD` é construída a partir do histórico de pagamentos dos clientes.

O pior status de pagamento registrado é agregado individualmente para cada cliente.

- `BAD = 0`: Cliente sem registro de atraso conforme a classificação adotada.
- `BAD = 1`: Cliente com pelo menos um registro de pagamento classificado como inadimplente.

**Observação:** A definição segue a implementação do notebook, na qual os status de pagamento são convertidos em valores numéricos e registros com status máximo maior ou igual a 1 são classificados como `BAD`.

### 5. Pré-processamento dos Dados

Utilização do `ColumnTransformer` do Scikit-learn para processar diferentes tipos de variáveis:

- **StandardScaler:** Padronização das variáveis numéricas.
- **OneHotEncoder:** Codificação das variáveis categóricas.
- **Passthrough:** Preservação das variáveis binárias.

As transformações são integradas aos pipelines de Machine Learning, garantindo consistência durante o treinamento e a avaliação dos modelos.

### 6. Modelagem de Machine Learning

Inicialmente, foram avaliadas quatro abordagens:

| Modelo | Descrição |
|---|---|
| Dummy Classifier | Modelo de referência (baseline) |
| Regressão Logística | Modelo de classificação linear |
| XGBoost | Algoritmo baseado em Gradient Boosting |
| MLP | Rede neural Multilayer Perceptron |

Após a comparação inicial, a Regressão Logística e o XGBoost foram selecionados para avaliações adicionais.

O desbalanceamento das classes foi tratado utilizando:

- `class_weight='balanced'` na Regressão Logística.
- `scale_pos_weight` no XGBoost.

### 7. Validação dos Modelos

Foi utilizada a estratégia **StratifiedGroupKFold com 5 divisões (splits)** para avaliar o desempenho dos modelos, considerando a distribuição das classes e o agrupamento dos registros.

As seguintes métricas foram utilizadas:

- Accuracy (Acurácia);
- Precision (Precisão);
- Recall (Revocação);
- F1-Score;
- ROC-AUC;
- PR-AUC;
- Coeficiente de Gini;
- Estatística KS (Kolmogorov-Smirnov).

### 8. Otimização de Hiperparâmetros

Foi utilizado o GridSearchCV para investigar diferentes combinações de hiperparâmetros do XGBoost:

- `n_estimators`;
- `learning_rate`;
- `max_depth`.

A otimização utiliza a PR-AUC como métrica de avaliação, considerando o desbalanceamento da variável-alvo.

## 📊 Resultados

A avaliação final apresentou desempenho preditivo limitado.

| Métrica | Regressão Logística | XGBoost |
|---|---:|---:|
| ROC-AUC | ≈ 0,52 | ≈ 0,52 |
| Gini | ≈ 0,04 | ≈ 0,04 |
| KS | ≈ 0,06 | ≈ 0,06 |
| PR-AUC | ≈ 0,12–0,14 | ≈ 0,12–0,14 |

A PR-AUC do modelo de referência (baseline) foi de aproximadamente 0,118.

Os resultados indicam que ambos os modelos apresentam capacidade limitada de diferenciação entre clientes bons e clientes inadimplentes.

Embora os modelos tenham apresentado valores de PR-AUC ligeiramente superiores ao baseline, seu poder discriminatório ainda é insuficiente para aplicações práticas de concessão de crédito.

## 🔍 Principais Conclusões

- A variável-alvo apresenta desbalanceamento entre as classes.
- Os dois modelos apresentaram desempenho preditivo semelhante.
- O XGBoost não demonstrou melhoria significativa em relação à Regressão Logística.
- A inclusão de novos atributos relevantes pode contribuir para melhorar os resultados.
- A modelagem de risco de crédito exige uma avaliação que vá além da acurácia, especialmente em bases de dados desbalanceadas.

## 🛠️ Tecnologias e Bibliotecas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook

## 📁 Estrutura do Repositório

```text
Credit-Approval/
│
├── Credit_Approval.ipynb
├── application_record.csv
├── credit_record.csv
├── README.md
│
└── requirements.txt
```

## 🚀 Como Executar o Projeto

### 1. Clone o repositório

```bash
git clone https://github.com/USUARIO/Credit-Approval.git
```

### 2. Acesse o diretório do projeto

```bash
cd Credit-Approval
```

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

### 4. Execute o notebook

```bash
jupyter notebook Credit_Approval.ipynb
```

Certifique-se de que os dois arquivos CSV estejam disponíveis no diretório do projeto antes de executar o notebook.

## 📌 Melhorias Futuras

- Investigar novos atributos que representem melhor o comportamento financeiro dos clientes.
- Aprimorar a definição da variável-alvo.
- Avaliar algoritmos alternativos de classificação.
- Aplicar técnicas adicionais de seleção de atributos.
- Investigar a calibração das probabilidades.
- Realizar otimização do limiar de classificação considerando os riscos de crédito.
- Melhorar a interpretabilidade dos modelos utilizando SHAP.
- Avaliar a estabilidade e a capacidade de generalização dos modelos.

## 👨‍💻 Autor

**Kayky Miguel Vicente Dias**

Ciência da Computação | Ciência de Dados | Machine Learning

[GitHub](https://github.com/Kayky-Miguel)

---

*Este projeto foi desenvolvido com finalidade educacional e de construção de portfólio, explorando a aplicação de técnicas de Machine Learning na análise de risco de crédito.*