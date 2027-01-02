# Churn Prediction: quem contatar primeiro

[![CI](https://github.com/samuelmaia-analytics/churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/samuelmaia-analytics/churn-prediction/actions/workflows/ci.yml)

**Português** | [English](README.en.md)

Uma equipe de retenção não consegue ligar para todos os clientes. Este projeto calcula o risco de saída de cada um, monta uma lista de prioridades e mostra se o modelo acerta mais do que uma regra simples.

É um projeto pessoal, com a base pública [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7.043 clientes de uma empresa fictícia de telecomunicações.

![Painel que cruza o risco de saída com a mensalidade de cada cliente, por tipo de contrato](assets/painel-risco.png)

## O modelo vale a pena?

A regra usada como comparação foi escolhida antes da medição: primeiro os clientes com contrato mensal e, entre eles, os que têm menos tempo de casa.

| | AUC | Saíram de fato, entre os 20% de maior risco | Parte das saídas encontrada nesses 20% |
|---|---:|---:|---:|
| Regra simples | 0,780 | 55% | 42% |
| **Regressão logística** | **0,846** | **67%** | **51%** |
| XGBoost | 0,841 | 66% | 50% |
| Random Forest | 0,828 | 65% | 49% |

A cada 100 clientes contatados, o modelo encontra cerca de 12 a mais que realmente sairiam. AUC mede a capacidade de ordenar por risco: 0,5 equivale ao acaso e 1 é a ordenação perfeita.

Os números são médias de 15 rodadas, sempre em clientes que o modelo não viu no treino (validação cruzada em 5 partes, repetida 3 vezes). Para refazer: `python -m scripts.evaluate_models`.

**A escolha foi a regressão logística.** O XGBoost não trouxe ganho nesta base, e o modelo mais simples é mais fácil de explicar a quem vai usar a lista.

## Como funciona

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: light)" srcset="assets/diagrama-pt-claro-celular.svg">
  <source media="(max-width: 640px)" srcset="assets/diagrama-pt-celular.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/diagrama-pt-claro.svg">
  <img src="assets/diagrama-pt.svg" alt="Fluxo do projeto em três partes: preparar os dados, escolher o modelo só com dados de treino e priorizar os clientes." width="960">
</picture>

1. **Validação:** a execução para se faltar coluna, houver cliente repetido ou resposta inválida.
2. **Escolha do modelo:** três modelos são comparados só com os dados de treino. O teste fica reservado para a nota final.
3. **Risco por cliente:** cada cliente recebe a nota de um modelo que não o viu no treino.
4. **Prioridade:** a lista combina o risco com a mensalidade atual e sugere uma ação.
5. **Acompanhamento:** PSI e KS indicam quando os dados novos se afastam da referência.

Cada execução registra a origem dos dados, o código SHA-256 do arquivo de entrada e as métricas.

## Decisões do projeto

- **O custo do erro muda o corte.** Há três políticas de campanha. Se o contato é caro, o modelo só marca quem tem risco maior. Se é barato, marca mais gente.
- **O valor do cliente é a mensalidade atual.** Uma versão anterior usava uma "previsão de compra" treinada com uma fórmula do próprio código. Ela foi retirada porque não previa nada.
- **Identificação protegida.** Uma das saídas troca o código do cliente por outro. O modo `strict` também remove o código original dessa saída.

## Como executar

Requer Python 3.12. A base já está em `data/raw/`. No Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.cli.pipeline --data-dir data --decision-policy balanceada
.venv\Scripts\python.exe -m streamlit run app.py
```

Para iniciar a API: `.venv\Scripts\python.exe -m uvicorn api:app`. Para rodar os testes: `.venv\Scripts\python.exe -m pytest -q`.

## Limites

- Os resultados valem para esta base. Não houve campanha nem uso em uma empresa real.
- Risco alto não explica por que alguém sai nem garante que o contato evite a saída. Isso exigiria um teste com grupo de comparação.
- Os custos das políticas, os cortes por valor e o retorno por ação mostrado no painel são exemplos, não valores medidos.
- A API usa corte fixo de 0,5 e não segue a política de campanha.
- Sem as saídas prontas, o painel tenta rodar o pipeline. Se não conseguir, usa uma estimativa de demonstração e avisa na tela.
- O dbt é opcional e não faz parte dos testes automáticos.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/pipelines/` | entrada, validação, camadas, prioridades e monitoramento |
| `src/modeling/` | comparação, treino e previsão |
| `apps/` | painel e API |
| `analytics_dbt/` | modelos dbt opcionais |
| `tests/` | testes automatizados |

Mais detalhes: [arquitetura](docs/ARCHITECTURE.md), [painel](docs/DASHBOARD.md), [operação](docs/OPERATIONS.md) e [governança](docs/GOVERNANCE.md), em inglês.

## Licença

[CC BY-NC 4.0](LICENSE): uso não comercial, com crédito ao autor.
