import argparse
import sys
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from typing import Dict

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def configurar_semente_aleatoria(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    import os
    os.environ['PYTHONHASHSEED'] = str(seed)

def carregar_dataset(caminho_arquivo: str) -> pd.DataFrame:
    p = Path(caminho_arquivo)
    if not p.exists():
        raise FileNotFoundError(f"CRÍTICO: O arquivo '{caminho_arquivo}' não foi encontrado.")
    return pd.read_csv(p)

def exportar_json(dados: Dict, pasta_destino: Path, nome_arquivo: str):
    caminho_completo = pasta_destino / nome_arquivo
    with open(caminho_completo, 'w', encoding='utf-8') as f:
        json.dump(dados, f, indent=4, ensure_ascii=False)

def gerar_analise_exploratoria(df: pd.DataFrame, pastas: Dict[str, Path], fase: str):
    
    stats = df.describe(include='all').to_dict()
    exportar_json(stats, pastas['metricas'], f"estatisticas_{fase}.json")

    colunas_numericas = df.select_dtypes(include=[np.number]).columns
    for col in colunas_numericas:
        plt.figure(figsize=(7, 5))
        df[col].hist(bins=25, color='#2a9d8f', edgecolor='white', grid=False)
        plt.axvline(df[col].mean(), color='red', linestyle='dashed', linewidth=1, label='Média')
        plt.title(f"Distribuição: {col} ({fase})")
        plt.legend()
        plt.grid(axis='y', alpha=0.5)
        plt.tight_layout()
        
        plt.savefig(pastas['graficos'] / f"hist_{fase}_{col}.png", dpi=100)
        plt.close()

def plotar_curva_aprendizado(historico, pasta_destino: Path):
    plt.figure(figsize=(10, 6))
    plt.plot(historico.history['loss'], label='Erro Treino', linewidth=2, color='blue')
    
    if 'val_loss' in historico.history:
        plt.plot(historico.history['val_loss'], label='Erro Validação', linewidth=2, color='orange', linestyle='--')
    
    plt.title('Curva de Aprendizado (MSE)')
    plt.xlabel('Épocas')
    plt.ylabel('Mean Squared Error')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(pasta_destino / 'curva_perda_treinamento.png', dpi=120)
    plt.close()

def plotar_resultados_finais(y_real, y_previsto, pasta_destino: Path):
    
    plt.figure(figsize=(7, 7))
    plt.scatter(y_real, y_previsto, alpha=0.6, color='#e76f51', edgecolors='k', s=30)
    
    lim_min = min(y_real.min(), y_previsto.min())
    lim_max = max(y_real.max(), y_previsto.max())
    plt.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', lw=2, label='Previsão Perfeita')
    
    plt.title('Consumo Real vs. Previsto pela IA')
    plt.xlabel('Valor Real (y)')
    plt.ylabel('Valor Previsto (y_pred)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(pasta_destino / 'dispersao_real_vs_previsto.png', dpi=120)
    plt.close()

    residuos = y_previsto.flatten() - y_real.flatten()
    plt.figure(figsize=(8, 5))
    plt.hist(residuos, bins=30, color='#264653', edgecolor='white')
    plt.axvline(0, color='#e9c46a', linewidth=2, linestyle='--')
    plt.title('Distribuição dos Erros (Resíduos)')
    plt.xlabel('Erro (kWh)')
    plt.ylabel('Frequência')
    plt.tight_layout()
    plt.savefig(pasta_destino / 'histograma_residuos.png', dpi=120)
    plt.close()

def construir_rede_neural(n_entradas: int, learning_rate: float, n_ocultos: int):
    model = Sequential([
        Dense(n_ocultos, activation='relu', input_shape=(n_entradas,)),
        Dense(1, activation='linear')
    ])
    
    otimizador = Adam(learning_rate=learning_rate)
    model.compile(optimizer=otimizador, loss='mse', metrics=['mae'])
    return model

def iniciar_processo(args):
    configurar_semente_aleatoria(42)
    
    today = datetime.now().date().isoformat()
    pasta_raiz = Path(args.out) / f"Experimento_{today}"
    
    dirs = {
        'root': pasta_raiz,
        'graficos': pasta_raiz / 'Graficos',
        'metricas': pasta_raiz / 'Relatorios_Metricas',
        'modelos':  pasta_raiz / 'Checkpoints_Modelo',
        'dados':    pasta_raiz / 'Dados_Saida'
    }
    
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    
    df_treino = carregar_dataset(args.train)
    df_teste = carregar_dataset(args.test)
    
    colunas_x = args.xcols.split(',') if args.xcols else ['x1', 'x2', 'x3']
    coluna_y = args.ycol if args.ycol else 'y'

    gerar_analise_exploratoria(df_treino, dirs, "treino")
    
    X_treino_bruto = df_treino[colunas_x].values.astype(float)
    y_treino_bruto = df_treino[coluna_y].values.astype(float).reshape(-1, 1)
    
    X_teste_bruto = df_teste[colunas_x].values.astype(float)
    y_teste_bruto = df_teste[coluna_y].values.astype(float).reshape(-1, 1)

    scaler_x = StandardScaler()
    X_treino = scaler_x.fit_transform(X_treino_bruto)
    X_teste = scaler_x.transform(X_teste_bruto)

    X_t, X_val, y_t, y_val = train_test_split(X_treino, y_treino_bruto, test_size=0.10, random_state=42)

    modelo = construir_rede_neural(X_t.shape[1], args.lr, args.hidden)
    
    caminho_modelo = dirs['modelos'] / 'melhor_modelo.h5'
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=args.patience, restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(caminho_modelo), monitor='val_loss', save_best_only=True, verbose=0)
    ]

    historico = modelo.fit(
        X_t, y_t,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )

    plotar_curva_aprendizado(historico, dirs['graficos'])

    previsoes = modelo.predict(X_teste)
    
    mse = mean_squared_error(y_teste_bruto, previsoes)
    mae = mean_absolute_error(y_teste_bruto, previsoes)
    r2 = r2_score(y_teste_bruto, previsoes)
    
    metricas_finais = {'MSE': float(mse), 'MAE': float(mae), 'R2': float(r2)}
    
    exportar_json(metricas_finais, dirs['metricas'], 'metricas_teste.json')
    plotar_resultados_finais(y_teste_bruto, previsoes, dirs['graficos'])

    df_resultado = df_teste.copy()
    df_resultado['y_predito'] = previsoes.flatten()
    df_resultado['erro'] = df_resultado['y_predito'] - df_resultado[coluna_y]
    df_resultado.to_csv(dirs['dados'] / 'resultado_final.csv', index=False)

    with open(dirs['root'] / 'RESUMO_EXECUCAO.txt', 'w', encoding='utf-8') as f:
        f.write(f"DATA: {today}\n")
        f.write("-" * 30 + "\n")
        f.write(f"Arquitetura: MLP ({len(colunas_x)}-{args.hidden}-1)\n")
        f.write(f"Epocas Max: {args.epochs} | Patience: {args.patience}\n")
        f.write("-" * 30 + "\n")
        f.write(f"MSE Final: {mse:.4f}\n")
        f.write(f"R2 Final:  {r2:.4f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treinamento de Rede Neural para Consumo Energético")
    
    parser.add_argument("--train", required=True, help="Arquivo CSV de Treino")
    parser.add_argument("--test", required=True, help="Arquivo CSV de Teste")
    parser.add_argument("--out", default="Resultados_Projeto", help="Pasta base para salvar")
    
    parser.add_argument("--xcols", default="x1,x2,x3", help="Nomes das colunas de entrada")
    parser.add_argument("--ycol", default="y", help="Nome da coluna alvo")
    
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden", type=int, default=10)
    parser.add_argument("--patience", type=int, default=20)
    
    args = parser.parse_args()
    iniciar_processo(args)