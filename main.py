import io
import zipfile
import sqlite3
import requests
import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# --- 1. CONFIGURAÇÃO DE AMBIENTE (Cloud Ready) ---
app = FastAPI(title="SaaS RPPS - Inteligência Financeira Cloud")

# Link do banco de dados (Render usa DATABASE_URL, local usa o arquivo .db)
DATABASE_URL = os.environ.get("DATABASE_URL", "fundos_cvm.db")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. MODELOS DE DADOS ---
class SerieTemporal(BaseModel):
    data: str
    valor: float
    cdi: float
    ibov: float
    sp500: float
    meta_atuarial: float

class FundoResponse(BaseModel):
    cnpj: str
    patrimonio_liquido: float
    indicadores_risco: dict
    janelas_performance: dict
    historico: List[SerieTemporal]

# --- 3. CONEXÃO INTELIGENTE COM O BANCO ---
def get_db_connection():
    # Se for PostgreSQL (Render)
    if DATABASE_URL.startswith("postgresql"):
        import psycopg2
        return psycopg2.connect(DATABASE_URL)
    # Se for SQLite (Local)
    return sqlite3.connect(DATABASE_URL)

# --- 4. FUNÇÕES DE APOIO (Benchmarks e Risco) ---
def buscar_benchmarks(data_inicio: str, data_fim: str, spread_meta: float):
    d_ini_dt = datetime.strptime(data_inicio, '%Y-%m-%d')
    d_fim_dt = datetime.strptime(data_fim, '%Y-%m-%d')
    
    # CDI do Banco Central
    url_cdi = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados?formato=json&dataInicial={d_ini_dt.strftime('%d/%m/%Y')}&dataFinal={d_fim_dt.strftime('%d/%m/%Y')}"
    df_cdi = pd.DataFrame(requests.get(url_cdi).json())
    df_cdi['data'] = pd.to_datetime(df_cdi['data'], dayfirst=True)
    df_cdi['cdi_diario'] = df_cdi['valor'].astype(float) / 100
    
    # IBOV e S&P500 do Yahoo Finance
    tickers = yf.download(["^BVSP", "^GSPC"], start=data_inicio, end=data_fim, progress=False)['Close']
    tickers = tickers.ffill().reset_index()
    tickers.columns = ['data', 'ibov_fechamento', 'sp500_fechamento']
    
    taxa_meta_diaria = (1 + spread_meta)**(1/252) - 1
    return df_cdi, tickers, taxa_meta_diaria

def calcular_max_drawdown(serie_cotas):
    picos = serie_cotas.cummax()
    drawdowns = (serie_cotas - picos) / picos
    return round(drawdowns.min() * 100, 2)

# --- 5. ENDPOINTS ---

@app.get("/api/fundos/{cnpj}", response_model=FundoResponse)
def get_fundo(cnpj: str, data_inicio: str, data_fim: str, meta_spread: float = 0.06):
    cnpj_limpo = ''.join(filter(str.isdigit, cnpj))
    
    conn = get_db_connection()
    try:
        query = f"SELECT DT_COMPTC, VL_QUOTA, VL_PATRIM_LIQ FROM informe_diario WHERE CNPJ_FUNDO = '{cnpj_limpo}' AND DT_COMPTC >= '{data_inicio}' AND DT_COMPTC <= '{data_fim}' ORDER BY DT_COMPTC ASC"
        df_fundo = pd.read_sql(query, conn)
    finally:
        conn.close()
    
    if df_fundo.empty: 
        raise HTTPException(status_code=404, detail="Fundo não localizado para este período.")
    
    df_fundo['DT_COMPTC'] = pd.to_datetime(df_fundo['DT_COMPTC'])
    df_cdi, tickers, taxa_meta = buscar_benchmarks(data_inicio, data_fim, meta_spread)
    
    df = pd.merge(df_fundo, df_cdi[['data', 'cdi_diario']], left_on='DT_COMPTC', right_on='data', how='inner')
    df = pd.merge(df, tickers, on='data', how='left').ffill()

    # Cálculos Acumulados
    df['rent_fundo'] = ((df['VL_QUOTA'] / df['VL_QUOTA'].iloc[0]) - 1) * 100
    df['rent_cdi'] = ((1 + df['cdi_diario']).cumprod() - 1) * 100
    df['rent_ibov'] = ((df['ibov_fechamento'] / df['ibov_fechamento'].iloc[0]) - 1) * 100
    df['rent_sp500'] = ((df['sp500_fechamento'] / df['sp500_fechamento'].iloc[0]) - 1) * 100
    df['rent_meta'] = ((1 + df['cdi_diario'] + taxa_meta).cumprod() - 1) * 100

    historico = [{
        "data": r['DT_COMPTC'].strftime('%Y-%m-%d'),
        "valor": round(r['rent_fundo'], 4),
        "cdi": round(r['rent_cdi'], 4),
        "ibov": round(r['rent_ibov'], 4),
        "sp500": round(r['rent_sp500'], 4),
        "meta_atuarial": round(r['rent_meta'], 4)
    } for _, r in df.iterrows()]

    return {
        "cnpj": cnpj_limpo,
        "patrimonio_liquido": float(df['VL_PATRIM_LIQ'].iloc[-1]),
        "indicadores_risco": {
            "volatilidade": round(df['VL_QUOTA'].pct_change().std() * np.sqrt(252) * 100, 2),
            "max_drawdown": calcular_max_drawdown(df['VL_QUOTA'])
        },
        "janelas_performance": {"retorno_total": round(df['rent_fundo'].iloc[-1], 2)},
        "historico": historico
    }

@app.get("/api/admin/listar-fundos-disponiveis")
def listar_fundos():
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT CNPJ_FUNDO, COUNT(*) FROM informe_diario GROUP BY CNPJ_FUNDO LIMIT 50")
        fundos = cursor.fetchall()
        return [{"cnpj": f[0], "registros": f[1]} for f in fundos]
    finally:
        conn.close()

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)