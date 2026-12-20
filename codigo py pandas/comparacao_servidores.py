"""Descrição complementar da Parte 2, sem testes adicionais."""
from pathlib import Path
import argparse
import pandas as pd
from etapa5_lrt import carregar

def comparar(arquivo, saida):
    grupos = carregar(arquivo)
    valores = []
    for grupo in grupos:
        resumo = grupo.groupby("server").agg(n=("client","size"),
                download=("download_throughput_bps","mean"), rtt=("rtt_download_sec","mean"))
        resumo["download"] /= 1e6
        resumo["rtt"] *= 1000
        valores.append(resumo)
    pares = valores[0].join(valores[1], how="inner", lsuffix="_A", rsuffix="_B")
    for medida in ["download", "rtt"]:
        pares[medida+"_A_menos_B"] = pares[medida+"_A"] - pares[medida+"_B"]
    pares.to_csv(saida)
    print(pares.round(3).to_string())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arquivo", type=Path)
    p.add_argument("--saida", type=Path, default=Path("comparacao_servidores.csv"))
    args = p.parse_args()
    comparar(args.arquivo, args.saida)
