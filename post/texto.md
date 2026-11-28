# Post no LinkedIn

Imagens: `previsto_vs_real.png` (principal) e `comparacao_modelos.png` (segunda imagem do carrossel).

---

Montei um sistema que prevê casos de dengue 4 semanas antes, rodando sozinho toda semana, com custo zero.

Em 2025, Porto Alegre teve 6.260 casos na semana do pico. Quatro semanas antes, o modelo previu 6.053.

Mas a lição mais útil veio de quando ele dava errado.

🔹 A primeira versão perdia para "repetir o número desta semana". O motivo: modelos de árvore, como o LightGBM, não extrapolam. As epidemias de 2024 e 2025 no RS foram maiores que tudo o que havia no histórico, então o modelo simplesmente não conseguia prever números tão altos.

🔹 A virada foi mudar a pergunta. Em vez de "quantos casos teremos?", o modelo passou a prever "quanto a curva vai crescer a partir de agora?". Com isso, o erro com 4 semanas de antecedência ficou 48% menor que o do palpite simples.

🔹 O Prophet, talvez o modelo de séries temporais mais conhecido, também perdeu para "repetir esta semana" nos horizontes de 1 a 3 semanas. Dengue cresce em surtos, e o que mais importa é a velocidade da curva agora.

🔹 Nos picos, o modelo perdia para "repetir esta semana": a maioria das semanas do histórico é calma, e ele aprendia sobretudo com elas. Dar peso 3 às semanas de subida no treino resolveu isso: com 3 semanas de antecedência, o erro nos picos caiu de 252 para 172 casos, contra 211 do palpite simples.

O que ainda não está bom: mesmo assim, a previsão fica abaixo do real nos picos. É o erro mais caro para quem precisa se preparar, e continua sendo o problema que mais quero resolver.

Por trás:
• Dados do InfoDengue, para 5 municípios do RS desde 2015
• DuckDB + dbt em camadas bronze, prata e ouro, com testes
• Backtest honesto: o modelo de cada ano só viu os anos anteriores
• GitHub Actions toda quarta, publicando num app Streamlit

App: https://previsao-dengue-rs.streamlit.app
Código: https://github.com/anxmarks/previsao-dengue

#DataScience #MachineLearning #Dengue #SaúdePública #Python
