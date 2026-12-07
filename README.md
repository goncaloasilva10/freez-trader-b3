# FREEZ TRADER B3 — V1.0

Aplicação web de simulação de estratégia Swing Trade em ações da B3.

## Requisitos
- Python 3.10+
- Ligação à internet para descarregar dados via Yahoo Finance, ou CSV próprio.

## Instalação
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

O navegador abrirá a aplicação localmente.

## Dados
Por padrão, a aplicação consulta dados diários ajustados via `yfinance` para uma lista inicial de ações brasileiras.
A fonte pode ter atrasos, falhas, limitações e não é um feed oficial da B3.
Também é possível carregar um CSV com as colunas:
`date,ticker,open,high,low,close,volume`

Use datas no formato reconhecido pelo pandas e tickers como `PETR4.SA`.

## Estratégia V1.0
- Tendência: EMA20 > EMA50 e preço acima da EMA50.
- RSI 14 entre 50 e 70.
- Volume acima da média de 20 sessões.
- Stop inicial: 2 × ATR14.
- Saída adicional: sinal de fechamento abaixo da EMA20.
- Entrada no próximo preço de abertura após sinal confirmado no fecho anterior.
- Risco por operação configurável; limite de exposição e posições simultâneas.

## Limitações importantes
- A seleção dos 15 ativos é feita entre os tickers candidatos inseridos, pelo valor médio negociado estimado nos últimos 60 pregões; não varre automaticamente toda a B3.
- Os custos e o slippage são aproximações configuráveis.
- O simulador é uma primeira versão para validação, não uma plataforma de execução nem recomendação de investimento.
- Antes de interpretar resultados, verificar qualidade dos dados, survivorship bias, corporate actions, liquidez, custos, gaps e robustez fora da amostra.
- Não há integração com corretora nem envio de ordens reais.
