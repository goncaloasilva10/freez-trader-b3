
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
from datetime import date

st.set_page_config(page_title="FREEZ TRADER B3", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1450px;}
[data-testid="stMetric"] {background: #101e24; border: 1px solid #263a42; padding: 14px; border-radius: 12px;}
.small-muted {color: #91a4ad; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

st.title("FREEZ TRADER")
st.caption("B3 · PAPER TRADING · V1.0 — sinais diários, sem envio de ordens reais")

DEFAULT_TICKERS = [
    "PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "BBAS3.SA",
    "B3SA3.SA", "ABEV3.SA", "WEGE3.SA", "RENT3.SA", "SUZB3.SA",
    "PRIO3.SA", "ELET3.SA", "EQTL3.SA", "LREN3.SA", "JBSS3.SA"
]

@st.cache_data(ttl=3600, show_spinner=False)
def download_market_data(tickers, period):
    raw = yf.download(
        tickers=tickers, period=period, interval="1d",
        auto_adjust=True, group_by="ticker", progress=False,
        threads=True
    )
    result = {}
    if raw is None or raw.empty:
        return result
    for ticker in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if ticker not in raw.columns.get_level_values(0):
                    continue
                df = raw[ticker].copy()
            else:
                df = raw.copy()
            df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
            needed = {"open", "high", "low", "close", "volume"}
            if needed.issubset(df.columns):
                df = df[list(needed)].dropna()
                df = df[~df.index.duplicated(keep="last")].sort_index()
                if len(df) >= 80:
                    result[ticker] = df
        except Exception:
            continue
    return result

def indicators(df):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - (100 / (1 + rs))
    prev_close = d["close"].shift(1)
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - prev_close).abs(),
        (d["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["vol_avg20"] = d["volume"].rolling(20).mean()
    d["buy_signal"] = (
        (d["ema20"] > d["ema50"]) &
        (d["close"] > d["ema50"]) &
        d["rsi"].between(50, 70) &
        (d["volume"] > d["vol_avg20"])
    )
    d["exit_signal"] = d["close"] < d["ema20"]
    return d.dropna()

def run_backtest(data, initial_cash, risk_pct, max_alloc_pct, max_positions,
                 fee_pct, slippage_pct):
    dates = sorted(set().union(*[set(df.index) for df in data.values()]))
    cash = float(initial_cash)
    positions = {}
    trades = []
    equity_rows = []
    daily_signals = []

    for i, day in enumerate(dates):
        # Mark to market using today's close; execute prior-close signals at today's open.
        todays = {}
        for ticker, df in data.items():
            if day in df.index:
                todays[ticker] = df.loc[day]

        # Exits first: stop can trigger intraday; strategy exit uses previous session signal.
        for ticker in list(positions.keys()):
            pos = positions[ticker]
            row = todays.get(ticker)
            df = data[ticker]
            loc = df.index.get_loc(day) if day in df.index else None
            if row is None or loc is None or loc == 0:
                continue
            prev = df.iloc[loc - 1]
            exit_price = None
            reason = None
            if row["open"] <= pos["stop"]:
                exit_price, reason = float(row["open"]), "Gap abaixo do stop"
            elif row["low"] <= pos["stop"]:
                exit_price, reason = float(pos["stop"]), "Stop ATR"
            elif bool(prev["exit_signal"]):
                exit_price, reason = float(row["open"]), "Fechamento abaixo da EMA20"
            if exit_price is not None:
                sell_price = exit_price * (1 - slippage_pct)
                proceeds = pos["qty"] * sell_price
                fee = proceeds * fee_pct
                cash += proceeds - fee
                pnl = (sell_price - pos["entry_price"]) * pos["qty"] - pos["entry_fee"] - fee
                trades.append({
                    "Ativo": ticker, "Entrada": pos["entry_date"], "Saída": day,
                    "Quantidade": pos["qty"], "Preço entrada": pos["entry_price"],
                    "Preço saída": sell_price, "P&L líquido": pnl, "Motivo": reason
                })
                del positions[ticker]

        # Entries: previous day's completed signal, executed at today's open.
        if i > 0:
            candidates = []
            for ticker, df in data.items():
                if ticker in positions or day not in df.index:
                    continue
                loc = df.index.get_loc(day)
                if loc == 0:
                    continue
                prev = df.iloc[loc - 1]
                if bool(prev["buy_signal"]) and pd.notna(prev["atr"]) and prev["atr"] > 0:
                    candidates.append((ticker, prev, todays[ticker]))
            candidates.sort(key=lambda x: x[0])
            for ticker, prev, row in candidates:
                if len(positions) >= max_positions:
                    break
                buy_price = float(row["open"]) * (1 + slippage_pct)
                stop = buy_price - 2 * float(prev["atr"])
                risk_per_share = buy_price - stop
                if risk_per_share <= 0:
                    continue
                equity_now = cash + sum(
                    p["qty"] * float(todays.get(t, {"close": p["entry_price"]})["close"])
                    for t, p in positions.items()
                )
                risk_budget = equity_now * risk_pct
                qty_by_risk = int(risk_budget / risk_per_share)
                allocation_cap = equity_now * max_alloc_pct
                qty_by_cash = int(min(cash, allocation_cap) / (buy_price * (1 + fee_pct)))
                qty = min(qty_by_risk, qty_by_cash)
                if qty < 1:
                    continue
                cost = qty * buy_price
                fee = cost * fee_pct
                if cost + fee > cash:
                    continue
                cash -= cost + fee
                positions[ticker] = {
                    "qty": qty, "entry_price": buy_price, "entry_fee": fee,
                    "entry_date": day, "stop": stop
                }

        market_value = 0.0
        for ticker, pos in positions.items():
            row = todays.get(ticker)
            price = float(row["close"]) if row is not None else pos["entry_price"]
            market_value += pos["qty"] * price
        equity_rows.append({"Data": day, "Património": cash + market_value, "Caixa": cash,
                            "Posições": len(positions)})
        for ticker, row in todays.items():
            daily_signals.append({"Data": day, "Ativo": ticker,
                                  "Sinal": "COMPRA" if bool(row["buy_signal"]) else
                                  ("SAÍDA" if bool(row["exit_signal"]) else "AGUARDAR"),
                                  "Fechamento": row["close"], "RSI": row["rsi"]})

    equity = pd.DataFrame(equity_rows).set_index("Data")
    trades_df = pd.DataFrame(trades)
    open_df = pd.DataFrame([
        {"Ativo": t, "Quantidade": p["qty"], "Entrada": p["entry_date"],
         "Preço entrada": p["entry_price"], "Stop": p["stop"]}
        for t, p in positions.items()
    ])
    return equity, trades_df, open_df, pd.DataFrame(daily_signals), cash, positions

with st.sidebar:
    st.header("Configuração")
    capital = st.number_input("Capital virtual (R$)", min_value=100.0, value=1000.0, step=100.0)
    period_label = st.selectbox("Histórico para análise", ["5 anos", "3 anos", "2 anos"], index=0)
    period = {"5 anos": "5y", "3 anos": "3y", "2 anos": "2y"}[period_label]
    risk_pct = st.slider("Risco por operação", 0.1, 1.0, 0.5, 0.1) / 100
    max_alloc_pct = st.slider("Exposição máxima por ativo", 10, 50, 35, 5) / 100
    max_positions = st.slider("Máximo de posições simultâneas", 1, 5, 2)
    fee_pct = st.number_input("Custo estimado por lado (%)", 0.0, 1.0, 0.03, 0.01) / 100
    slippage_pct = st.number_input("Slippage estimado por lado (%)", 0.0, 1.0, 0.05, 0.01) / 100
    tickers_text = st.text_area("Universo inicial (tickers separados por vírgula)",
                               ", ".join(DEFAULT_TICKERS), height=150)
    uploaded = st.file_uploader("Ou carregar CSV de preços", type=["csv"])
    run_button = st.button("Atualizar dados e executar", type="primary", use_container_width=True)
    st.caption("Dados via Yahoo Finance/yfinance podem ter atrasos, falhas ou ajustes. Não são feed oficial da B3.")

tickers = list(dict.fromkeys([x.strip().upper() for x in tickers_text.split(",") if x.strip()]))
tickers = [t if t.endswith(".SA") else t + ".SA" for t in tickers]

if "data_cache" not in st.session_state:
    st.session_state.data_cache = {}
if "last_run" not in st.session_state:
    st.session_state.last_run = None

if run_button or uploaded is not None:
    with st.spinner("A obter e preparar dados históricos..."):
        if uploaded is not None:
            csv = pd.read_csv(uploaded)
            required = {"date", "ticker", "open", "high", "low", "close", "volume"}
            csv.columns = [c.lower().strip() for c in csv.columns]
            if not required.issubset(csv.columns):
                st.error("CSV deve conter: date, ticker, open, high, low, close, volume.")
                st.stop()
            csv["date"] = pd.to_datetime(csv["date"])
            raw_data = {}
            for ticker, part in csv.groupby("ticker"):
                part = part.set_index("date")[["open", "high", "low", "close", "volume"]].sort_index()
                raw_data[str(ticker).upper()] = part.astype(float)
        else:
            raw_data = download_market_data(tickers, period)
        enriched = {t: indicators(df) for t, df in raw_data.items() if len(df) >= 80}
        enriched = {t: d for t, d in enriched.items() if len(d) >= 60}
        if enriched:
            # Liquidity rank by average traded value over the latest 60 sessions.
            liquidity = {
                t: float((d["close"] * d["volume"]).tail(60).mean())
                for t, d in enriched.items()
            }
            selected = sorted(liquidity, key=liquidity.get, reverse=True)[:15]
            selected_data = {t: enriched[t] for t in selected}
            result = run_backtest(selected_data, capital, risk_pct, max_alloc_pct,
                                  max_positions, fee_pct, slippage_pct)
            st.session_state.data_cache = selected_data
            st.session_state.last_run = (result, liquidity, selected)
        else:
            st.error("Não foi possível obter dados suficientes. Tente novamente ou carregue um CSV válido.")

if st.session_state.last_run is None:
    st.info("Configure os parâmetros na barra lateral e clique em **Atualizar dados e executar**.")
    st.subheader("Universo inicial sugerido")
    st.write(", ".join(t.replace(".SA", "") for t in tickers))
    st.warning("A lista acima é apenas uma lista inicial de candidatos. A seleção final dos 15 ativos depende da liquidez calculada nos dados carregados.")
    st.stop()

(result, liquidity, selected) = st.session_state.last_run
equity, trades, open_positions, signals, cash, positions = result
last_equity = float(equity["Património"].iloc[-1])
pnl_total = last_equity - capital
return_pct = pnl_total / capital * 100
peak = equity["Património"].cummax()
drawdown = (equity["Património"] / peak - 1) * 100
max_dd = float(drawdown.min())
closed = len(trades)
wins = int((trades["P&L líquido"] > 0).sum()) if closed else 0
win_rate = wins / closed * 100 if closed else 0
gross_profit = trades.loc[trades["P&L líquido"] > 0, "P&L líquido"].sum() if closed else 0
gross_loss = abs(trades.loc[trades["P&L líquido"] < 0, "P&L líquido"].sum()) if closed else 0
profit_factor = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Património virtual", f"R$ {last_equity:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
m2.metric("Resultado líquido", f"R$ {pnl_total:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."), f"{return_pct:.2f}%")
m3.metric("Drawdown máximo", f"{max_dd:.2f}%")
m4.metric("Operações fechadas", str(closed))
m5.metric("Taxa de acerto", f"{win_rate:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Operações", "Sinais", "Universo"])
with tab1:
    st.subheader("Evolução do património")
    fig = px.line(equity.reset_index(), x="Data", y="Património", title="Carteira simulada")
    fig.add_hline(y=capital, line_dash="dash", annotation_text="Capital inicial")
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Drawdown")
        dd_df = pd.DataFrame({"Data": drawdown.index, "Drawdown (%)": drawdown.values})
        st.plotly_chart(px.area(dd_df, x="Data", y="Drawdown (%)"), use_container_width=True)
    with c2:
        st.subheader("Resumo estatístico")
        stats = pd.DataFrame({
            "Métrica": ["Fator de lucro", "Melhor operação", "Pior operação", "Caixa final", "Posições abertas"],
            "Valor": [
                f"{profit_factor:.2f}" if np.isfinite(profit_factor) else "∞",
                f"R$ {trades['P&L líquido'].max():.2f}" if closed else "—",
                f"R$ {trades['P&L líquido'].min():.2f}" if closed else "—",
                f"R$ {cash:.2f}",
                str(len(open_positions))
            ]
        })
        st.dataframe(stats, hide_index=True, use_container_width=True)
    st.caption("Resultados históricos simulados não representam previsão de rentabilidade. Custos são estimativas configuráveis.")

with tab2:
    st.subheader("Operações fechadas")
    if trades.empty:
        st.info("Ainda não houve operações fechadas no período.")
    else:
        st.dataframe(trades.sort_values("Saída", ascending=False), use_container_width=True, hide_index=True)
    st.subheader("Posições virtuais abertas")
    st.dataframe(open_positions, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Último sinal por ativo")
    latest = signals.sort_values("Data").groupby("Ativo").tail(1).sort_values("Sinal")
    st.dataframe(latest[["Data", "Ativo", "Sinal", "Fechamento", "RSI"]], use_container_width=True, hide_index=True)

with tab4:
    st.subheader("15 ativos selecionados por valor médio negociado")
    universe = pd.DataFrame([
        {"Ativo": t.replace(".SA", ""), "Valor médio negociado (R$/dia)": liquidity[t]}
        for t in selected
    ]).sort_values("Valor médio negociado (R$/dia)", ascending=False)
    st.dataframe(universe, use_container_width=True, hide_index=True)
    st.caption("A seleção depende dos tickers candidatos informados e dos dados disponíveis. Não garante que sejam os 15 mais líquidos de toda a B3.")

st.divider()
st.caption("FREEZ TRADER B3 V1.0 · Simulação apenas · Nenhuma ordem é enviada a corretoras.")
