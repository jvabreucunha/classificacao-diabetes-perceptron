# Simulação de Redes Neurais para Análise de Dados de Diabetes

Este projeto apresenta uma **simulação didática de redes neurais artificiais**, implementada em **Python puro**, com o objetivo de analisar dados relacionados a diabetes utilizando um **Perceptron** simples.

O foco do projeto é **educacional**, visando o entendimento matemático e algorítmico por trás de redes neurais, sem o uso de bibliotecas de alto nível como TensorFlow ou PyTorch.

---

## 🎯 Objetivo do Projeto

- Implementar manualmente uma rede neural simples
- Aplicar o modelo a um conjunto de dados real sobre diabetes
- Compreender o funcionamento de:
  - Perceptron
  - Função de ativação
  - Função de custo
  - Atualização de pesos
  - Taxa de aprendizado
- Avaliar o desempenho da rede por meio da taxa de acerto

Este projeto **não possui finalidade clínica** e não deve ser utilizado para diagnóstico médico.

---

## 📊 Dataset de Diabetes

O conjunto de dados utilizado está armazenado no arquivo `diabetes.csv`.  
Cada linha representa um paciente e cada coluna representa um atributo numérico.

| Colunas                              |
|--------------------------------------|
| Pregnancies                          |
| Nível de glicose                     |
| Pressão arterial                     |
| Espessura da dobra cutânea           |
| Nível de insulina                    |
| Índice de Massa Corporal (IMC)       |
| Função hereditária de diabetes       |
| Idade                                |
| Resultado (0 = Não diabético, 1 = Diabético) |

---

## 📥 Carregamento dos Dados

Os dados são carregados a partir de um arquivo CSV e convertidos para uma estrutura numérica:

```python
import pandas as pd

data = pd.read_csv("diabetes.csv").values
```

---

## 🧠 Modelo Utilizado — Perceptron

O modelo implementado é um **Perceptron**, um classificador linear que realiza a soma ponderada das entradas, definida por:

$$
Z = w_0 + \sum_{j=1}^{n} w_j x_j
$$

Onde:

- $w_0$ é o **bias**
- $w_j$ são os **pesos**
- $x_j$ são os **atributos de entrada**

---

## ⚙️ Função de Ativação

Foi utilizada uma **função degrau**, responsável por transformar a saída linear em uma classe binária:

$$
\phi(z) = \begin{cases} 
1 & \text{se } z > 0 \\
0 & \text{caso contrário}
\end{cases}
$$

### Implementação

```python
def phi(z):
    return 1 if z > 0 else 0
```

---

## 📉 Função de Custo

A função de custo adotada é o **Erro Quadrático Médio (MSE):**

$$
J(w) = \frac{1}{2} \sum_{i=1}^{m} (y_i - \hat{y}_i)^2
$$

Onde:

- $y_i$ é o **valor real**
- $\hat{y}_i$ é o **valor previsto pelo modelo**

### Implementação

```python
def J():
    total_error = 0
    for i in range(len(data)):
        total_error += (data[i][-1] - phi(Z(i))) ** 2
    return total_error / 2
```

---

## 🔄 Treinamento da Rede

O treinamento ocorre por meio de múltiplas **épocas**.
Em cada época:

- O erro global é calculado

- Os pesos são atualizados

- A taxa de acerto é medida

```python
for epoch in range(1000):
    new_w = [w[j] + delta_j(j) for j in range(len(w))]
    w = new_w
```

Durante os testes, a rede atingiu uma taxa máxima de acerto em torno de **71%**.

## 📊 Matriz de Confusão

A matriz de confusão abaixo apresenta o desempenho do Perceptron na classificação dos dados de diabetes:

![Matriz de Confusão](matriz_confusao_diabetes.png)

A matriz de confusão foi gerada utilizando o conjunto de pesos que apresentou a maior taxa de acerto durante o treinamento, garantindo consistência entre as métricas avaliadas.