"""COE241 — Etapa 1: análise exploratória dos testes M-Lab NDT."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

COLUNAS = {
    "download_throughput_bps": ("download_mbps", 1e-6, "Throughput download (Mbit/s)"),
    "upload_throughput_bps": ("upload_mbps", 1e-6, "Throughput upload (Mbit/s)"),
    "rtt_download_sec": ("rtt_download_ms", 1e3, "RTT download (ms)"),
    "rtt_upload_sec": ("rtt_upload_ms", 1e3, "RTT upload (ms)"),
    "packet_loss_percent": ("perda_pct", 1.0, "Perda de pacotes (%)"),
}
QUANTIS = [.05, .25, .5, .75, .9, .95, .99]
CLIENTES = ["client01", "client10"]
CORES = ["#176B87", "#D97732"]


def resumo(dados):
    """Uma linha por variável; variância e DP amostrais (ddof=1)."""
    linhas = []
    for _, (col, _, _) in COLUNAS.items():
        x = dados[col].dropna()
        q = x.quantile(QUANTIS)
        linhas.append({
            "variavel": col, "n": x.size, "media": x.mean(),
            "mediana": x.median(), "variancia": x.var(ddof=1),
            "desvio_padrao": x.std(ddof=1), "min": x.min(), "max": x.max(),
            **{f"q{int(p*100):02d}": q[p] for p in QUANTIS},
            "assimetria": x.skew(),
            "zeros": x.eq(0).sum(),
            "fora_cercas_IQR": ((x < q[.25]-1.5*(q[.75]-q[.25])) |
                                (x > q[.75]+1.5*(q[.75]-q[.25]))).sum()
        })
    return pd.DataFrame(linhas)


def executar(arquivo, saida):
    saida.mkdir(parents=True, exist_ok=True)
    bruto = pd.read_csv(arquivo)
    esperadas = {"timestamp", "client", "server", *COLUNAS}
    if not esperadas.issubset(bruto.columns):
        raise ValueError(f"Colunas ausentes: {esperadas - set(bruto.columns)}")

    print("Dimensões originais:", bruto.shape)
    print("Tipos:\n", bruto.dtypes)
    print("Nulos originais:\n", bruto.isna().sum())
    print("Duplicatas integrais:", bruto.duplicated().sum())

    d = bruto.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True, errors="coerce")
    print("Intervalo (UTC):", d.timestamp.min(), "a", d.timestamp.max())
    print("Ordem temporal original:", d.timestamp.is_monotonic_increasing)
    print("Timestamps repetidos (além da primeira ocorrência):",
          d.timestamp.duplicated().sum())

    # Restrições de suporte; perda zero é válida.
    invalidas = pd.DataFrame(index=d.index)
    for col in COLUNAS:
        d[col] = pd.to_numeric(d[col], errors="coerce")
        x = d[col]
        invalidas[col] = ~np.isfinite(x)
        if col == "packet_loss_percent":
            invalidas[col] |= ~x.between(0, 100)
        else:
            invalidas[col] |= x.le(0)
    invalidas["timestamp"] = d.timestamp.isna()
    invalidas["client"] = d.client.isna()
    invalidas["server"] = d.server.isna()
    excluir = invalidas.any(axis=1)
    auditoria = pd.DataFrame({
        "tipo_original": bruto.dtypes.astype(str),
        "nulos_originais": bruto.isna().sum(),
        "invalidos": invalidas.sum(),
        "zeros_originais": bruto[list(COLUNAS)].eq(0).sum()
    })
    auditoria.to_csv(saida / "auditoria_colunas.csv")
    d.loc[excluir].to_csv(saida / "registros_invalidos.csv", index=False)
    print("Inválidos por coluna:\n", invalidas.sum())
    print("Registros excluídos:", excluir.sum())

    # Exclusão por linha para manter as cinco medições pareadas.
    d = d.loc[~excluir].drop_duplicates().sort_values("timestamp", kind="stable").reset_index(drop=True)
    print("Dimensões finais:", d.shape)
    print("Clientes/servidores:", d.client.nunique(), d.server.nunique())
    d.to_csv(saida / "dados_validos.csv", index=False)
    for original, (nova, fator, _) in COLUNAS.items():
        d[nova] = d[original] * fator

    global_ = resumo(d)
    global_.to_csv(saida / "resumo_global.csv", index=False)
    print("\nResumo global:\n", global_.round(4).to_string(index=False))
    for grupo in ["client", "server"]:
        tabelas = pd.concat([resumo(sub).assign(**{grupo: nome})
                             for nome, sub in d.groupby(grupo, sort=True)], ignore_index=True)
        tabelas = tabelas[[grupo] + [c for c in tabelas if c != grupo]]
        tabelas.to_csv(saida / f"resumo_por_{grupo}.csv", index=False)
        print(f"\nMédias por {grupo}:\n", tabelas.pivot(index=grupo, columns="variavel", values="media").round(3))
    pd.crosstab(d.client, d.server).to_csv(saida / "frequencias_cliente_servidor.csv")
    escolhidos = d[d.client.isin(CLIENTES)]
    sns.set_theme(style="whitegrid", context="notebook")
    paleta = dict(zip(CLIENTES, CORES))
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), layout="constrained")
    for ax, (_, (col, _, rotulo)) in zip(axes.flat, COLUNAS.items()):
        # Limites e classes idênticos entre clientes; normalização por grupo.
        bins = np.histogram_bin_edges(escolhidos[col], bins=35)
        sns.histplot(data=escolhidos, x=col, hue="client", hue_order=CLIENTES,
                     bins=bins, stat="probability", common_norm=False,
                     element="step", fill=False, palette=paleta, ax=ax)
        ax.set(xlabel=rotulo, ylabel="Frequência relativa")
    axes.flat[-1].set_visible(False)
    fig.suptitle("Histogramas — client01 e client10", fontsize=17)
    fig.savefig(saida / "histogramas.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), layout="constrained")
    for ax, (_, (col, _, rotulo)) in zip(axes.flat, COLUNAS.items()):
        sns.boxplot(data=escolhidos, x="client", y=col, hue="client", order=CLIENTES,
                    palette=paleta, legend=False, ax=ax, showfliers=True)
        ax.set(xlabel="", ylabel=rotulo)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Boxplots — client01 e client10", fontsize=17)
    fig.savefig(saida / "boxplots.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    sns.scatterplot(data=escolhidos, x="rtt_download_ms", y="download_mbps", hue="client",
                    hue_order=CLIENTES, palette=paleta, alpha=.48, s=24, ax=ax)
    ax.set(xlabel="RTT download (ms)", ylabel="Throughput download (Mbit/s)",
           title="Relação entre RTT e throughput de download")
    fig.savefig(saida / "dispersao.png", dpi=180)
    plt.close(fig)
    correlacoes = []
    for nome, sub in [("todos", d), ("selecionados", escolhidos), *escolhidos.groupby("client")]:
        rho, _ = spearmanr(sub.rtt_download_ms, sub.download_mbps)
        correlacoes.append({"grupo": nome, "n": len(sub), "rho_spearman": rho})
    pd.DataFrame(correlacoes).to_csv(saida / "correlacao_spearman.csv", index=False)
    print("\nCorrelação de Spearman:\n", pd.DataFrame(correlacoes).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, help="Caminho do CSV original")
    parser.add_argument("--saida", type=Path, default=Path("etapa1"))
    args = parser.parse_args()
    executar(args.csv, args.saida)
