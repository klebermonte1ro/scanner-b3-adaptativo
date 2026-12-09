import math
import os
from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TZ_B3 = ZoneInfo("America/Sao_Paulo")
HORA_INICIO_PREGAO = time(10, 0)
HORA_FIM_PREGAO = time(17, 5)

TICKERS = ["PETR4.SA", "VALE3.SA", "ITUB4.SA"]
INTERVAL = "5m"
PERIOD = "5d"

CAPITAL_FICTICIO = 1000.0
RISCO_POR_TRADE = 5.0
LIMITE_PERDA_DIARIA = 15.0
MULTIPLICADOR_ATR = 1.5
RELACAO_RISCO_RETORNO = 2.0

ARQUIVO_DIARIO = "diario_operacoes_b3.csv"
ARQUIVO_ENVIADOS = "sinais_alertados_telegram.csv"
ARQUIVO_PAINEL = "painel_scanner_b3.html"

TOKEN_BOT = os.environ.get("TOKEN_BOT", "").strip()
CHAT_ID = os.environ.get("CHAT_ID", "").strip()
FORCAR_EXECUCAO = os.environ.get("FORCAR_EXECUCAO", "0").strip() == "1"

from datetime import datetime
from zoneinfo import ZoneInfo

try:
    import pandas_market_calendars as mcal
except ImportError:
    mcal = None

# Dias sem sessão de negociação na B3 em 2026 (feriados nacionais e vésperas sem pregão)
FERIADOS_B3_2026 = {
    "2026-01-01",  # Confraternização Universal
    "2026-02-16",  # Carnaval
    "2026-02-17",  # Carnaval
    "2026-04-03",  # Sexta-feira Santa
    "2026-04-21",  # Tiradentes
    "2026-05-01",  # Dia do Trabalho
    "2026-06-04",  # Corpus Christi
    "2026-09-07",  # Independência do Brasil
    "2026-10-12",  # Nossa Senhora de Aparecida
    "2026-11-02",  # Finados
    "2026-11-20",  # Dia Nacional de Zumbi e Consciência Negra
    "2026-12-24",  # Véspera de Natal (sem sessão de negociação na B3)
    "2026-12-25",  # Natal
    "2026-12-31",  # Véspera de Ano Novo (sem sessão de negociação na B3)
}


def dia_tem_pregao_b3(data_ref=None):
    tz_br = ZoneInfo("America/Sao_Paulo")
    data_str = (
        datetime.now(tz_br).strftime("%Y-%m-%d")
        if data_ref is None
        else data_ref.strftime("%Y-%m-%d")
    )

    # Fins de semana nunca têm pregão
    dt_obj = datetime.strptime(data_str, "%Y-%m-%d")
    if dt_obj.weekday() >= 5:
        return False

    if mcal is not None:
        for nome_cal in ("B3", "BMF"):
            try:
                cal = mcal.get_calendar(nome_cal)
                dias_uteis = cal.valid_days(start_date=data_str, end_date=data_str)
                return len(dias_uteis) > 0
            except Exception:
                continue

    return data_str not in FERIADOS_B3_2026


def deve_executar_scanner(forcar_execucao=0):
    if int(forcar_execucao) == 1:
        return True
    return dia_tem_pregao_b3()

def dentro_janela_pregao(agora_brt: datetime) -> bool:
    if FORCAR_EXECUCAO:
        return True
    if agora_brt.weekday() > 4:
        return False
    hora_atual = agora_brt.time()
    return HORA_INICIO_PREGAO <= hora_atual <= HORA_FIM_PREGAO


def coletar_candles_5m(tickers: list[str], period: str = "5d", interval: str = "5m") -> dict[str, pd.DataFrame]:
    resultados: dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        try:
            df = yf.download(
                tickers=ticker,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=False,
            )
            if df is None or df.empty:
                print(f"[AVISO] Sem dados para {ticker}.")
                continue

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            if df.index.tzinfo is None:
                df.index = df.index.tz_localize("UTC")
            df.index = df.index.tz_convert(TZ_B3)

            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
            if not df.empty:
                resultados[ticker] = df
                ult = df.index[-1]
                idade = (datetime.now(TZ_B3) - ult).total_seconds() / 60.0
                print(f"{ticker}: {len(df)} candles | Último: {ult.strftime('%d/%m %H:%M')} (atraso ~{idade:.1f} min)")
        except Exception as erro:
            print(f"[ERRO] {ticker}: {erro}")

    return resultados


def processar_indicadores_e_sinais(dados_por_ativo: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    saida: dict[str, pd.DataFrame] = {}

    for ticker, df in dados_por_ativo.items():
        out = df.copy()
        out["EMA_9"] = out["Close"].ewm(span=9, adjust=False).mean()
        out["EMA_21"] = out["Close"].ewm(span=21, adjust=False).mean()

        delta = out["Close"].diff()
        ganho = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
        perda = (-delta).clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
        rs = ganho / perda.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi = np.where((perda == 0) & (ganho > 0), 100.0, rsi)
        rsi = np.where((perda == 0) & (ganho == 0), 50.0, rsi)
        out["RSI_14"] = pd.Series(rsi, index=out.index)

        prev_close = out["Close"].shift(1)
        tr = pd.concat(
            [
                out["High"] - out["Low"],
                (out["High"] - prev_close).abs(),
                (out["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        out["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
        out["Vol_Media20"] = out["Volume"].rolling(window=20).mean()

        corpo = (out["Close"] - out["Open"]).abs()
        corpo_min = np.minimum(out["Open"], out["Close"])
        corpo_max = np.maximum(out["Open"], out["Close"])
        sombra_sup = out["High"] - corpo_max
        sombra_inf = corpo_min - out["Low"]

        prev_open = out["Open"].shift(1)
        prev_c_min = np.minimum(prev_open, prev_close)
        prev_c_max = np.maximum(prev_open, prev_close)

        corpo_seg = corpo.replace(0, np.nan)
        engolfo_alta = (
            (prev_close < prev_open)
            & (out["Close"] > out["Open"])
            & (corpo > 0)
            & (corpo_min <= prev_c_min)
            & (corpo_max >= prev_c_max)
        ).fillna(False)
        engolfo_baixa = (
            (prev_close > prev_open)
            & (out["Close"] < out["Open"])
            & (corpo > 0)
            & (corpo_min <= prev_c_min)
            & (corpo_max >= prev_c_max)
        ).fillna(False)
        martelo = (
            (corpo > 0)
            & (sombra_inf >= 2.0 * corpo_seg)
            & (sombra_sup < corpo_seg)
            & (out["Close"].shift(1) < out["Close"].shift(3))
        ).fillna(False)
        estrela_cadente = (
            (corpo > 0)
            & (sombra_sup >= 2.0 * corpo_seg)
            & (sombra_inf < corpo_seg)
            & (out["Close"].shift(1) > out["Close"].shift(3))
        ).fillna(False)

        def _padrao(r):
            if r["engolfo_alta"]:
                return "Engolfo de alta"
            if r["martelo"]:
                return "Martelo"
            if r["engolfo_baixa"]:
                return "Engolfo de baixa"
            if r["estrela_cadente"]:
                return "Estrela cadente"
            return ""

        temp_df = pd.DataFrame(
            {
                "engolfo_alta": engolfo_alta,
                "engolfo_baixa": engolfo_baixa,
                "martelo": martelo,
                "estrela_cadente": estrela_cadente,
            },
            index=out.index,
        )
        out["padrao_vela"] = temp_df.apply(_padrao, axis=1)

        filtro_compra = (
            (out["EMA_9"] > out["EMA_21"])
            & (out["Volume"] > out["Vol_Media20"])
            & (out["RSI_14"] > 50.0)
            & (out["RSI_14"] < 70.0)
            & (engolfo_alta | martelo)
        ).fillna(False)

        filtro_venda = (
            (out["EMA_9"] < out["EMA_21"])
            & (out["Volume"] > out["Vol_Media20"])
            & (out["RSI_14"] < 50.0)
            & (out["RSI_14"] > 30.0)
            & (engolfo_baixa | estrela_cadente)
        ).fillna(False)

        out["sinal_v1"] = np.where(
            filtro_compra,
            "SINAL COMPRADOR B3",
            np.where(filtro_venda, "SINAL VENDEDOR B3", "SEM SINAL"),
        )
        saida[ticker] = out

    return saida


def simular_e_salvar_diario(sinais_por_ativo: dict[str, pd.DataFrame]) -> pd.DataFrame:
    eventos = []

    for ticker, df in sinais_por_ativo.items():
        if df is None or df.empty:
            continue
        sinais = df[df["sinal_v1"] != "SEM SINAL"]

        for dt in sinais.index:
            row = df.loc[dt]
            sinal = row["sinal_v1"]
            entrada = float(row["Close"])
            atr = float(row["ATR_14"]) if pd.notna(row["ATR_14"]) else 0.0
            dist_stop = atr * MULTIPLICADOR_ATR

            if dist_stop <= 0 or entrada <= 0:
                continue

            qtd = min(math.floor(RISCO_POR_TRADE / dist_stop), math.floor(CAPITAL_FICTICIO / entrada))
            if qtd <= 0:
                continue

            risco_rs = round(dist_stop * qtd, 2)
            alvo_rs = round((dist_stop * RELACAO_RISCO_RETORNO) * qtd, 2)

            if sinal == "SINAL COMPRADOR B3":
                stop = entrada - dist_stop
                alvo = entrada + (dist_stop * RELACAO_RISCO_RETORNO)
            else:
                stop = entrada + dist_stop
                alvo = entrada - (dist_stop * RELACAO_RISCO_RETORNO)

            resultado = "EM_ABERTO"
            pnl_sim = 0.0
            pos_atual = df.index.get_loc(dt)

            for i in range(pos_atual + 1, len(df)):
                if df.index[i].date() != dt.date():
                    break
                h = float(df.iloc[i]["High"])
                l = float(df.iloc[i]["Low"])
                if sinal == "SINAL COMPRADOR B3":
                    if l <= stop:
                        resultado, pnl_sim = "LOSS", -risco_rs
                        break
                    if h >= alvo:
                        resultado, pnl_sim = "GAIN", alvo_rs
                        break
                else:
                    if h >= stop:
                        resultado, pnl_sim = "LOSS", -risco_rs
                        break
                    if l <= alvo:
                        resultado, pnl_sim = "GAIN", alvo_rs
                        break

            eventos.append(
                {
                    "datetime": str(dt),
                    "data": dt.strftime("%Y-%m-%d"),
                    "ativo": ticker,
                    "sinal": sinal,
                    "padrao": row.get("padrao_vela", ""),
                    "entrada": round(entrada, 2),
                    "stop": round(stop, 2),
                    "alvo": round(alvo, 2),
                    "atr_14": round(atr, 4),
                    "qtd": int(qtd),
                    "risco_rs": risco_rs,
                    "alvo_rs": alvo_rs,
                    "resultado_sim": resultado,
                    "pnl_sim_rs": round(pnl_sim, 2),
                }
            )

    df_ev = pd.DataFrame(eventos)
    if not df_ev.empty:
        df_ev = df_ev.sort_values("datetime").reset_index(drop=True)
        perda_dia: dict[str, float] = {}
        status_list, pnl_efetivo_list = [], []

        for _, ev in df_ev.iterrows():
            dia = ev["data"]
            perda_atual = perda_dia.get(dia, 0.0)
            if perda_atual >= LIMITE_PERDA_DIARIA:
                status_list.append("BLOQUEADO_LIMITE_DIARIO")
                pnl_efetivo_list.append(0.0)
            else:
                status_list.append("SIMULADA")
                pnl = float(ev["pnl_sim_rs"])
                pnl_efetivo_list.append(pnl)
                if pnl < 0:
                    perda_dia[dia] = round(perda_atual + abs(pnl), 2)

        df_ev["status"] = status_list
        df_ev["pnl_efetivo_rs"] = pnl_efetivo_list

    base_df = pd.read_csv(ARQUIVO_DIARIO) if os.path.exists(ARQUIVO_DIARIO) else pd.DataFrame()
    combinado = pd.concat([base_df, df_ev], ignore_index=True) if not df_ev.empty else base_df
    if not combinado.empty:
        combinado = (
            combinado.drop_duplicates(subset=["datetime", "ativo"], keep="last")
            .sort_values("datetime")
            .reset_index(drop=True)
        )
        combinado.to_csv(ARQUIVO_DIARIO, index=False, encoding="utf-8-sig")
    return combinado


def resumir_e_sugerir(df_diario: pd.DataFrame) -> None:
    if df_diario is None or df_diario.empty:
        print("Diário vazio.")
        return

    sim = df_diario[df_diario["status"] == "SIMULADA"].copy()
    enc = sim[sim["resultado_sim"].isin(["GAIN", "LOSS"])].copy()
    pnl_total = float(sim["pnl_efetivo_rs"].sum()) if not sim.empty else 0.0
    print(f"Simuladas: {len(sim)} | Encerradas: {len(enc)} | PnL líquido: R$ {pnl_total:.2f} | Saldo: R$ {CAPITAL_FICTICIO + pnl_total:.2f}")

    if enc.empty:
        return

    curva = CAPITAL_FICTICIO + sim["pnl_efetivo_rs"].cumsum()
    max_dd = float((curva - curva.cummax()).min())
    print(f"Max Drawdown simulado: R$ {max_dd:.2f}")

    for ativo, grp in enc.groupby("ativo"):
        wins = int((grp["resultado_sim"] == "GAIN").sum())
        pnl_a = float(grp["pnl_efetivo_rs"].sum())
        print(f"  - {ativo}: {len(grp)} trades | {wins} gains | PnL R$ {pnl_a:.2f}")
        if len(grp) >= 3 and pnl_a < -10.0:
            print(f"    -> Sugestão (aprovação manual): revisar ou pausar {ativo} em simulação.")


def enviar_alertas_novos_telegram(df_diario: pd.DataFrame) -> None:
    if df_diario is None or df_diario.empty:
        return

    if not TOKEN_BOT or not CHAT_ID:
        print("[AVISO] TOKEN_BOT ou CHAT_ID não configurados nas variáveis de ambiente.")
        return

    if os.path.exists(ARQUIVO_ENVIADOS):
        enviados_df = pd.read_csv(ARQUIVO_ENVIADOS)
        chaves = set(enviados_df["chave"].astype(str))
    else:
        enviados_df = pd.DataFrame(columns=["chave", "enviado_em"])
        chaves = set()

    novos = []
    for _, r in df_diario.iterrows():
        chave = f"{r['datetime']}|{r['ativo']}|{r['sinal']}"
        if chave in chaves:
            continue

        msg = (
            f"{r['sinal']}\n"
            f"Ativo: {r['ativo']} | Padrão: {r['padrao']}\n"
            f"Entrada: R$ {float(r['entrada']):.2f} | Stop: R$ {float(r['stop']):.2f} | Alvo: R$ {float(r['alvo']):.2f}\n"
            f"Qtd: {int(r['qtd'])} | Risco: R$ {float(r['risco_rs']):.2f} | Status: {r['status']}"
        )
        url = f"https://api.telegram.org/bot{TOKEN_BOT}/sendMessage"
        resp = requests.post(url, json={"chat_id": CHAT_ID, "text": msg}, timeout=10)
        if resp.status_code == 200 and resp.json().get("ok"):
            novos.append({"chave": chave, "enviado_em": datetime.now(TZ_B3).isoformat()})
            chaves.add(chave)
            print(f"Alerta enviado: {chave}")
        else:
            print(f"[ERRO TELEGRAM] {chave}: {resp.text}")

    if novos:
        atualizado = pd.concat([enviados_df, pd.DataFrame(novos)], ignore_index=True)
        atualizado.to_csv(ARQUIVO_ENVIADOS, index=False, encoding="utf-8-sig")


def gerar_painel_html(sinais_por_ativo: dict[str, pd.DataFrame], df_diario: pd.DataFrame) -> None:
    cards = []
    agora = datetime.now(TZ_B3)

    for ticker, df in sinais_por_ativo.items():
        if df is None or df.empty:
            continue
        ult = df.iloc[-1]
        dt_ult = df.index[-1]
        idade = (agora - dt_ult).total_seconds() / 60.0
        tend = "ALTA" if ult["EMA_9"] > ult["EMA_21"] else ("BAIXA" if ult["EMA_9"] < ult["EMA_21"] else "NEUTRA")
        cards.append(
            f"<div style='border:1px solid #444;border-radius:8px;padding:12px;margin-bottom:10px;'>"
            f"<b>{ticker}</b> — {ult['sinal_v1']} ({ult['padrao_vela'] or '-'})<br>"
            f"Último candle: {dt_ult.strftime('%d/%m %H:%M')} (atraso ~{idade:.0f} min) | Fechamento: R$ {ult['Close']:.2f}<br>"
            f"Tendência: {tend} | RSI 14: {ult['RSI_14']:.1f} | ATR 14: {ult['ATR_14']:.2f} | Vol: {ult['Volume']:.0f} vs Méd20: {ult['Vol_Media20']:.0f}"
            f"</div>"
        )

    pnl = (
        float(df_diario[df_diario["status"] == "SIMULADA"]["pnl_efetivo_rs"].sum())
        if (df_diario is not None and not df_diario.empty)
        else 0.0
    )
    html = (
        f"<!DOCTYPE html><html lang='pt-BR'><head><meta charset='UTF-8'><title>Scanner B3 v2.0</title></head>"
        f"<body style='font-family:Arial,sans-serif;background:#111;color:#eee;padding:16px;'>"
        f"<h2>SCANNER B3 ADAPTATIVO v2.0 — PAINEL (5 MIN)</h2>"
        f"<p>Atualizado em: {agora.strftime('%d/%m/%Y %H:%M:%S')} | Simulação (R$ 0 real) | "
        f"Capital: R$ {CAPITAL_FICTICIO + pnl:.2f} | PnL Sim.: R$ {pnl:.2f} | Risco máx/trade: R$ {RISCO_POR_TRADE:.2f} | Trava dia: R$ {LIMITE_PERDA_DIARIA:.2f}</p>"
        f"{''.join(cards)}"
        f"</body></html>"
    )

    with open(ARQUIVO_PAINEL, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Painel salvo em '{ARQUIVO_PAINEL}'.")


def main() -> None:
    agora_brt = datetime.now(TZ_B3)
    print(f"Execução iniciada em {agora_brt.strftime('%d/%m/%Y %H:%M:%S %Z')}")

    if not dentro_janela_pregao(agora_brt):
        print("Fora da janela do pregão (seg-sex, 10:00-17:05 BRT). Use FORCAR_EXECUCAO=1 para rodar fora do horário.")
        return

    dados = coletar_candles_5m(TICKERS, period=PERIOD, interval=INTERVAL)
    if not dados:
        print("Nenhum dado coletado.")
        return

    sinais = processar_indicadores_e_sinais(dados)
    diario = simular_e_salvar_diario(sinais)
    resumir_e_sugerir(diario)
    enviar_alertas_novos_telegram(diario)
    gerar_painel_html(sinais, diario)


if __name__ == "__main__":
    main()
