# Desafio Telecom_X_Pt_2

## Preparação dos Dados

A preparação dos dados envolveu várias etapas para garantir que os dados estivessem em um formato adequado para modelagem:

1.  **Remoção de Coluna Irrelevante:** A coluna `customerID` foi removida, pois é um identificador único de cliente e não contribui para a previsão de churn.
2.  **Classificação de Variáveis:** As colunas categóricas foram identificadas para tratamento.
3.  **Encoding de Variáveis Categóricas:** As variáveis categóricas foram convertidas em um formato numérico usando One-Hot Encoding (`pd.get_dummies`) para que pudessem ser utilizadas pelos modelos de machine learning. A opção `drop_first=True` foi usada para evitar a armadilha da multicolinearidade.
4.  **Tratamento de Desequilíbrio de Classes:** O conjunto de dados original apresentava um desequilíbrio significativo na classe alvo (`Churn`). Para abordar isso, a técnica de Oversampling Aleatório (`RandomOverSampler` do `imblearn`) foi aplicada. Isso resultou em um conjunto de dados reamostrado (`df_resampled`) onde as classes de churn (1) e não-churn (0) estão balanceadas, aumentando o número total de instâncias no conjunto de dados.
5.  **Divisão em Conjuntos de Treinamento e Teste:** O conjunto de dados reamostrado (`df_resampled`) foi dividido em conjuntos de treinamento (80%) e teste (20%) usando `train_test_split`. Uma estratégia estratificada (`stratify=y`) foi usada para garantir que a proporção da classe alvo (`Churn`) fosse preservada nos conjuntos de treinamento e teste, mesmo após a reamostragem.

## Escolha e Avaliação dos Modelos

Para prever o churn de clientes, foram selecionados e treinados vários modelos de classificação para comparar seu desempenho:

1.  **Regressão Logística:** Um modelo linear simples, frequentemente usado como baseline.
2.  **Árvore de Decisão:** Um modelo baseado em regras que é fácil de interpretar.
3.  **Random Forest:** Um método de ensemble que constrói múltiplas árvores de decisão para melhorar a robustez e a acurácia.
4.  **Gradient Boosting:** Outro método de ensemble que constrói árvores sequencialmente, corrigindo os erros das árvores anteriores.

A avaliação do desempenho desses modelos foi realizada utilizando um conjunto abrangente de métricas, crucial para entender o quão bem os modelos se comportam, especialmente em um conjunto de dados com desequilíbrio de classes (mesmo após o oversampling).

-   **Acurácia (Accuracy):** A proporção de previsões corretas (churn e não-churn) sobre o total de previsões. Embora útil, pode ser enganosa em dados desbalanceados.
-   **Precisão (Precision):** A proporção de clientes corretamente previstos como churn entre todos os clientes previstos como churn. Importante para minimizar falsos positivos (clientes não-churn erroneamente marcados como churn).
-   **Recall (Sensibilidade):** A proporção de clientes corretamente previstos como churn entre todos os clientes que realmente cancelaram. Importante para minimizar falsos negativos (clientes em churn erroneamente marcados como não-churn).
-   **F1-score:** A média harmônica da Precisão e do Recall, fornecendo um equilíbrio entre as duas métricas. Uma métrica útil para dados desbalanceados.
-   **Matriz de Confusão (Confusion Matrix):** Uma tabela que resume o desempenho do modelo em previsões de classificação, mostrando as contagens de verdadeiros positivos, verdadeiros negativos, falsos positivos e falsos negativos. Essencial para visualizar os erros do modelo.

O uso dessas métricas permite uma avaliação mais completa do desempenho de cada modelo, indo além da simples acurácia e fornecendo insights sobre a capacidade do modelo de identificar corretamente tanto os clientes que provavelmente cancelarão quanto aqueles que não cancelarão.

## Insights da Análise Exploratória de Dados (EDA)

A Análise Exploratória de Dados revelou várias percepções sobre os fatores que podem influenciar o churn de clientes:

-   **Matriz de Correlação:** A matriz de correlação (visualizada em um mapa de calor) mostrou as relações entre todas as variáveis. Observamos correlações notáveis, como a forte correlação negativa entre 'tenure' (tempo de contrato) e 'Churn', indicando que clientes com contratos mais longos tendem a ter menor probabilidade de cancelar. Outras correlações foram observadas com 'InternetService_Fiber optic' (positiva com Churn), 'Contract_Two year' (negativa com Churn), e 'PaymentMethod_Electronic check' (positiva com Churn).
-   **Boxplots de Variáveis Chave vs Churn:** Os boxplots gerados ilustram as diferenças nas distribuições de variáveis numéricas para clientes que cancelaram ('Churn' = 1) e que não cancelaram ('Churn' = 0):
    -   **Contratos (Meses) vs Evasão:** O boxplot de 'tenure' vs 'Churn' demonstrou claramente que clientes que cancelaram ('Sim') têm uma mediana de tempo de contrato significativamente menor do que clientes que não cancelaram ('Não'). Isso reforça a ideia de que clientes de longo prazo são mais leais.
    -   **Pagamento Total vs Evasão:** O boxplot de 'Charges.Total' vs 'Churn' indicou que, em geral, clientes que cancelaram tendem a ter um total de pagamentos acumulados mais baixo. Isso pode estar relacionado ao menor tempo de contrato, mas também sugere que clientes com gastos totais mais altos ao longo do tempo são menos propensos a cancelar.

Essas visualizações e a análise de correlação foram fundamentais para entender as relações entre os atributos dos clientes e o comportamento de churn, informando as etapas subsequentes de pré-processamento (como o encoding de variáveis categóricas) e a seleção de modelos.

## Instruções de Execução

Para executar o notebook `telecom_churn_prediction.ipynb` e reproduzir a análise e os modelos, siga os passos abaixo:

1.  **Ambiente:** Certifique-se de ter um ambiente Python com as bibliotecas necessárias instaladas. Você pode usar um ambiente virtual (como `venv` ou `conda`).
2.  **Instalar Dependências:** Instale as bibliotecas Python necessárias listadas no início do notebook, caso ainda não as tenha. As principais bibliotecas incluem `pandas`, `seaborn`, `matplotlib`, `scikit-learn` e `imblearn`. Você pode instalá-las usando pip:
    ```bash
    pip install pandas seaborn matplotlib scikit-learn imblearn
    ```
3.  **Carregar os Dados:** Faça o download do arquivo de dados `telecom_x_data.csv` e coloque-o no diretório especificado no código de carregamento de dados no notebook (`/content/telecom_x_data.csv`).
4.  **Executar o Notebook:** Abra o notebook `telecom_churn_prediction.ipynb` em um ambiente Jupyter (como Jupyter Notebook, JupyterLab ou Google Colab) e execute as células sequencialmente.
5.  **Revisar Saídas:** Analise as saídas de cada célula, incluindo as visualizações e as métricas de avaliação do modelo, para entender o fluxo da análise e os resultados.
