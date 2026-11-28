# Previsão de casos de dengue no RS

Quantos casos de dengue um município terá nas próximas 4 semanas? Este projeto responde
isso para cinco municípios do Rio Grande do Sul (Porto Alegre, Caxias do Sul, Pelotas,
Santa Maria e Canoas), com um pipeline que roda sozinho toda semana e custo zero.

**App:** [previsao-dengue-rs.streamlit.app](https://previsao-dengue-rs.streamlit.app)

## Arquitetura

```mermaid
flowchart LR
    A[API InfoDengue] -->|pipeline/extract.py| B[(DuckDB<br/>bronze)]
    B -->|dbt| C[(prata<br/>stg_infodengue)]
    C -->|dbt| D[(ouro<br/>fct_features)]
    D -->|pipeline/train.py| E[(previsao<br/>backtest, métricas, previsões)]
    E -->|Parquet em data/app| F[App Streamlit]
    G[GitHub Actions<br/>toda quarta] -.-> A
```

| Etapa | Ferramenta | Onde |
|---|---|---|
| Extração | Python + API do InfoDengue | [pipeline/extract.py](pipeline/extract.py) |
| Armazenamento | DuckDB (bronze, prata, ouro) | `data/dengue.duckdb` (gerado, fora do git) |
| Transformação e testes | dbt Core | [dbt/](dbt/) |
| Modelagem | LightGBM, com Prophet como comparação | [pipeline/train.py](pipeline/train.py), [pipeline/prophet_modelo.py](pipeline/prophet_modelo.py) |
| Testes | dbt (dados) e pytest (código e vazamento) | [dbt/tests/](dbt/tests/), [tests/](tests/) |
| Agendamento | GitHub Actions | [.github/workflows/pipeline.yml](.github/workflows/pipeline.yml) |
| Visualização | Streamlit | [app/streamlit_app.py](app/streamlit_app.py) |

O banco DuckDB é recriado do zero a cada execução, porque o InfoDengue revisa as semanas
recentes. O workflow publica no repositório os arquivos Parquet que o app lê (`data/app/`)
e um snapshot de cada extração (`data/snapshots/`, cerca de 220 KB por semana).

A API do InfoDengue só devolve a versão mais recente de cada semana, sem histórico de
revisões. Por isso cada extração fica guardada: empilhadas na tabela
`bronze.infodengue_snapshots`, elas mostram o que se sabia em cada data. O arquivo começa
em 28/11/2026; versões anteriores não podem ser recuperadas.

> A versão atual do PySUS (2.x) não tem mais o módulo do InfoDengue, então a extração
> chama a API `alertcity` diretamente, que é o que o PySUS fazia.

## Como rodar

Requer Python 3.13 (o dbt ainda não suporta 3.14). O backtest do Prophet reajusta o
modelo 800 vezes e leva cerca de 4 minutos.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python -m pipeline.extract
.\.venv\Scripts\dbt build --project-dir dbt --profiles-dir dbt
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m pipeline.train
.\.venv\Scripts\streamlit run app/streamlit_app.py
```

## Modelo

Um modelo LightGBM **direto** por horizonte (1, 2, 3 e 4 semanas). Cada linha da tabela
ouro é uma semana de origem *t*, com features que usam só dados até *t*:

- **Casos:** níveis em *t*, *t-1*, *t-3* e *t-7*, médias móveis de 4 e 8 semanas
  e razões em log (tendência)
- **Clima defasado:** temperatura e umidade de 0 a 6 semanas antes de *t*, ou seja,
  de 1 a 10 semanas antes da semana prevista
- **Sazonalidade:** semana epidemiológica em seno e cosseno
- **Ano anterior:** média dos casos nas mesmas semanas um ano antes
- **Aceleração:** o crescimento desta semana contra o da anterior, o crescimento médio das
  últimas 4 semanas contra o das 4 anteriores, e quantas semanas seguidas a curva sobe
- **Indicadores do InfoDengue:** Rt (número de reprodução), sua média de 4 semanas, a
  probabilidade de Rt > 1, o nível de alerta e a incidência por 100 mil habitantes

**O alvo é o crescimento, não o número de casos.** O modelo prevê
`log(1 + casos em t+h) − log(1 + casos em t)`. Na primeira versão, com o número absoluto
como alvo, o LightGBM perdia para o baseline ingênuo: árvores não extrapolam, e as
epidemias de 2024 e 2025 foram maiores que tudo o que havia no treino. Prevendo o
crescimento relativo, o modelo só precisa aprender *quanto* a curva sobe ou desce.

**A previsão central é o quantil 0,6 do crescimento.** Voltar da escala log para casos
puxa a previsão para baixo, e o modelo subestimava os picos. Testei pesos maiores para
semanas com muitos casos, perda L2 com correção de retransformação e quantis de 0,5 a 0,7.
O quantil 0,6 foi escolhido olhando só o backtest de 2023 e 2024. Em 2025, que ficou de
fora da escolha, ele reduziu o erro em 3 dos 4 horizontes (no de 4 semanas, empatou).

**Intervalo de 80% com calibração conformal.** Dois modelos quantílicos (p10 e p90) dão o
intervalo bruto. Sem calibração, ele cobria só 62% a 74% dos casos reais, quase sempre
errando para cima. A calibração mede, nas últimas 104 semanas com o valor real já
conhecido, quanto cada limite precisa ser alargado para errar 10% de cada lado.

Com uma janela de 52 semanas, a cobertura caía para 75% a 77% em 2024, um ano muito
diferente do anterior. Testei janelas fixas de 2 e 3 anos e móveis de 26, 52 e 104 semanas,
além de ajustes separados para semanas de subida, escolhendo só pelo backtest de 2023 e
2024. As janelas de 2 anos, fixa ou móvel, e a de 3 anos ficaram próximas. Escolhi a móvel
de 104 semanas porque é o que acontece em produção: o modelo é retreinado toda semana e
calibrado nas semanas mais recentes. Por isso, o backtest também recalibra a cada semana
de origem, usando só os valores reais que já teriam chegado naquela semana (um teste
automático confere isso).

**Aceleração e Rt contra o atraso na subida.** A previsão chegava atrasada quando um surto
começava. As features de aceleração e os indicadores do InfoDengue foram escolhidos, entre
cinco combinações, só pelo backtest de 2023 e 2024. Em 2025, que ficou de fora da escolha,
o erro geral caiu nos 4 horizontes (com 3 semanas, de 101 para 90 casos). O atraso
diminuiu, mas não sumiu: nas semanas de subida, a previsão ainda fica abaixo do real.

**Peso maior para as semanas de subida.** A maioria das semanas do histórico é calma, e o
modelo aprendia sobretudo com elas. No treino do modelo central, as semanas em que os
casos sobem até o alvo passaram a pesar 3 vezes mais. Testei pesos de 2 a 5, pesos
proporcionais ao crescimento e ao nível de casos, e quantis centrais de 0,5 a 0,7. Escolhi
só pelo backtest de 2023 e 2024, e conferi com 5 sementes aleatórias, porque a variação
entre sementes era do mesmo tamanho de algumas diferenças. O intervalo continua treinado
sem peso. O preço é pequeno no erro geral (com 1 semana, de 37,6 para 39,0 casos) e o
ganho nos picos é grande (veja abaixo).

## Resultados

Backtest com janela expansível: para cada ano de teste (2023, 2024 e 2025), o modelo é
treinado só com semanas cujo alvo é anterior a esse ano. Nunca split aleatório.

Erro médio absoluto (casos por semana), média dos 5 municípios, execução de 28/11/2026:

| Horizonte | Ingênuo (repete a semana atual) | Média sazonal | Prophet | **LightGBM** |
|---|---|---|---|---|
| 1 semana | 45,7 | 174,0 | 94,7 | **39,0** |
| 2 semanas | 76,0 | 174,0 | 102,4 | **51,7** |
| 3 semanas | 105,9 | 174,0 | 108,5 | **65,0** |
| 4 semanas | 137,8 | 174,0 | 113,1 | **72,0** |

O ganho cresce com o horizonte: em 4 semanas, o erro é 48% menor que o do baseline ingênuo.

**O Prophet perde até para "repetir a semana atual"** de 1 a 3 semanas à frente, e erra
mais que o dobro do LightGBM com 1 semana. Ele modela tendência e sazonalidade suaves, mas
a dengue cresce e cai em surtos: o que mais importa para prever a próxima semana é o nível
e a velocidade da curva agora, que o LightGBM recebe como features. O Prophet foi
reajustado a cada semana, como o LightGBM, e com a tendência mais flexível que testei
(`changepoint_prior_scale=5`); com o valor padrão, ele errava de 30% a 45% mais.

A média esconde uma exceção: em Porto Alegre, a maior série, o Prophet errou menos que o
LightGBM com 4 semanas de antecedência em 2023 e 2025. Nos municípios menores e com 1 a 3
semanas à frente, ele fica bem atrás.

**Combinar os dois não compensou.** Testei médias ponderadas do LightGBM com o Prophet (na
versão do modelo anterior às features de aceleração), escolhendo o peso só pelo backtest de 2023 e 2024. Ali, o melhor peso do Prophet foi 0%
com 1 e 2 semanas de antecedência e 10% com 3 e 4 semanas, com ganho de cerca de 1 caso
por semana. Em 2025, um peso de 40% a 50% teria reduzido o erro com 4 semanas de 100 para
79 casos, mas esse peso só parece bom olhando a resposta: 2025 foi um ano em que o Prophet
acertou em Porto Alegre. Com a regra honesta, o ganho (cerca de 2% em 2023–2024 e 6% em
2025) não justificou colocar o Prophet na previsão semanal.

**Nos picos, o modelo ganha do ingênuo nos 4 horizontes.** Nas 10% semanas com mais casos
de cada município e ano, o erro do LightGBM é de 99, 140, 172 e 215 casos (1 a 4 semanas),
contra 112, 154, 211 e 294 do ingênuo. Antes do peso nas semanas de subida, ele perdia de 1
a 3 semanas à frente (por exemplo, 252 contra 211 com 3 semanas). Duas ressalvas: em 2023,
com 3 e 4 semanas, ele ainda perde para o ingênuo nos picos; e continua subestimando
(em média, 85 casos abaixo do real nos picos com 3 semanas). Para uma secretaria de saúde,
esse é o erro mais caro.

**Cobertura do intervalo de 80%:** 82% a 84% no total, conforme o horizonte, e de 79% a
87% em cada ano. Em 2024, o ano da epidemia mais fora do padrão até então, ficou entre 79%
e 81%. Em 2025, que não entrou na escolha da janela, ficou entre 82% e 86%. A janela de 52
semanas dava 75% a 77% em 2024.

As métricas atualizadas ficam no app e na tabela `previsao.metricas`.

### Previsões em tempo real

O backtest é recalculado a cada versão do modelo, então sempre pode, sem querer, refletir
ajustes feitos depois de ver o resultado. Por isso cada previsão semanal publicada também
fica registrada em `data/previsoes_historico/`, um arquivo por semana, com o commit do
código que a gerou. Um arquivo já registrado nunca é sobrescrito, mesmo que o modelo mude.
Quando a semana prevista chega, o app compara a previsão com os casos reais. O registro
começou na semana de 15/11/2026.

## Armadilhas tratadas

- **Atraso de notificação.** As semanas mais recentes chegam subnotificadas e são
  revisadas depois. As features usam `casos_est` (o nowcast do InfoDengue), e o alvo
  usa `casos` já revisado.
- **Vazamento de dados.** Nenhuma feature usa a semana prevista: tudo é calculado até a
  semana de origem, e os alvos vêm de `lead()` no dbt. Um teste do dbt garante que as
  semanas são contínuas, porque os lags dependem da posição das linhas. E um teste em
  [tests/test_vazamento.py](tests/test_vazamento.py) recalcula as features com os dados
  cortados em várias semanas e exige o mesmo resultado: se alguma feature olhasse para o
  futuro, o valor mudaria. Ele roda toda semana, antes do treino.
- **Anos atípicos.** 2024 e 2025 tiveram epidemias muito acima do histórico no RS
  (56 mil e 71 mil casos notificados nos 5 municípios, contra 22 mil em 2023).

## Limitações e próximos passos

- O treino usa o histórico já revisado; na previsão real, as features recentes vêm do
  nowcast. Os snapshots semanais (desde 28/11/2026) vão permitir avaliar o modelo com os
  dados como eles estavam disponíveis na época, depois de alguns meses acumulados.
- Ainda subestima os picos, embora agora erre menos que o baseline ingênuo neles.
  Próxima ideia: um modelo separado para a fase de subida.
- O intervalo erra um pouco para o lado largo (até 87% de cobertura em alguns anos e
  horizontes). Um ano ainda mais diferente dos dois anteriores pode voltar a ficar abaixo
  de 80%.
