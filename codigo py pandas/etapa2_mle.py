"""COE241, seção 3.2. Uso: python etapa2_mle.py ndt_tests_corrigido.csv"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, special, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = 1000
CLIENTES = ["client01", "client10"]
# Nome de saída, coluna, fator de conversão, título, unidade, família.
CAMPOS = [
    ("down", "download_throughput_bps", 1e-6, "Download", "Mbit/s", "Gamma"),
    ("up", "upload_throughput_bps", 1e-6, "Upload", "Mbit/s", "Gamma"),
    ("rtt_down", "rtt_download_sec", 1e3, "RTT de download", "ms", "Normal"),
    ("rtt_up", "rtt_upload_sec", 1e3, "RTT de upload", "ms", "Normal"),
    ("perda", "packet_loss_percent", 1, "Perda", "pacotes por teste", "Binomial"),
]


def carregar(arquivo):
    """Repete a limpeza da Etapa 1. Também aceita o CSV já validado."""
    d = pd.read_csv(arquivo)
    d["timestamp"] = pd.to_datetime(d.timestamp, utc=True, errors="coerce")
    ok = d[["timestamp", "client", "server"]].notna().all(axis=1)
    for nome, col, *_ in CAMPOS:
        x = pd.to_numeric(d[col], errors="coerce")
        d[col] = x
        ok &= np.isfinite(x) & (x.between(0, 100) if nome == "perda" else x.gt(0))
    base = d[ok].drop_duplicates().sort_values("timestamp", kind="stable")
    print(f"Linhas lidas: {len(d)} | Válidas: {len(base)}")
    if not set(CLIENTES).issubset(set(base.client)):
        raise ValueError("Cliente selecionado ausente.")
    return base


def ajustar(x, familia):
    """Devolve dados na escala ajustada, distribuição congelada e estimativas."""
    if familia == "Gamma":
        delta = np.log(x.mean()) - np.log(x).mean()
        if delta <= 0:
            raise ValueError("A Gamma requer uma amostra positiva não constante.")
        def escore(k):
            return np.log(k) - special.digamma(k) - delta
        k = optimize.brentq(escore, 1e-9, 1e9)
        beta = k / x.mean()
        # SciPy usa escala = 1/taxa. Conferência com implementação independente.
        forma, _, escala = stats.gamma.fit(x, floc=0)
        np.testing.assert_allclose([k, beta], [forma, 1/escala], rtol=1e-7)
        return x, stats.gamma(k, scale=1/beta), dict(k=k, beta=beta)
    if familia == "Normal":
        mu, var = x.mean(), x.var(ddof=0)
        f = stats.norm(mu, np.sqrt(var))
        return x, f, dict(mu=mu, sigma2=var, sigma=np.sqrt(var), prob_negativa=f.cdf(0))
    # x está em %, logo 0,1% corresponde a 1 pacote em 1000.
    cont = np.rint(x * (M/100)).astype(int)
    p = cont.sum() / (len(x)*M)
    f = stats.binom(M, p)
    return cont, f, dict(nt=M, p=p, total_perdas=cont.sum(), media_pct_original=x.mean(),
                         zeros_originais=(x == 0).sum(), zeros_apos=(cont == 0).sum(),
                         novos_zeros=((x > 0) & (cont == 0)).sum(),
                         freq_zero=(cont == 0).mean(), prob_zero=f.pmf(0))


def painel(ax, qq, x, f, familia, titulo, unidade):
    azul, laranja = "#146787", "#be4916"
    n = len(x)
    if familia == "Binomial":
        j = np.arange(x.max()+1)
        freq = np.bincount(x)/n
        ax.bar(j, freq, color=azul, width=.97, label="Frequência relativa")
        ax.plot(j, f.pmf(j), ".-", ms=4, color=laranja, label="PMF ajustada")
        ax.set_ylabel("Probabilidade")
        ax.set_xlim(-2, j[-1]+2)
        ax.text(.97, .63, f"Zero observado: {freq[0]:.1%}\nP(X = 0): {f.pmf(0):.3g}",
                transform=ax.transAxes, ha="right", fontsize=9)
    else:
        ax.hist(x, bins=32, density=True, color=azul, alpha=.78, label="Amostra")
        t = np.linspace(min(x.min(), f.ppf(.005)), max(x.max(), f.ppf(.975)), 1200)
        ax.plot(t, f.pdf(t), lw=2.2, color=laranja, label="PDF ajustada")
        ax.set_ylabel("Densidade")
    ax.set(title=titulo, xlabel=unidade)
    ax.legend(frameon=False, fontsize=9, loc="upper right", facecolor="white",
              bbox_to_anchor=(1, 1.01) if familia == "Binomial" else (1, 1.0))
    teor = f.ppf((np.arange(n)+.5)/n)
    obs = np.sort(x)
    # A reta y=x serve de referência, sem regressão dos quantis.
    qq.scatter(teor, obs, s=12, alpha=.65, color=azul, linewidths=0)
    qq.plot(teor, teor, ls="--", lw=1.6, color=laranja, label="y = x")
    qq.set(title="QQ-plot", xlabel=f"Quantil teórico ({unidade})",
           ylabel=f"Quantil observado ({unidade})")
    for a in (ax, qq):
        a.grid(axis="y", alpha=.2)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)


def executar(arquivo, saida):
    d = carregar(arquivo)
    saida.mkdir(parents=True, exist_ok=True)
    resultados = []
    for familia in ("Gamma", "Normal", "Binomial"):
        campos = [c for c in CAMPOS if c[-1] == familia]
        linhas = len(CLIENTES) * len(campos)
        fig, eixos = plt.subplots(linhas, 2, figsize=(12, 3.55*linhas), layout="constrained")
        fig.suptitle(f"{familia}  |  Ajuste por máxima verossimilhança", fontsize=16)
        i = 0
        for cliente in CLIENTES:
            g = d[d.client == cliente]
            for nome, col, fator, rotulo, un, _ in campos:
                x, f, par = ajustar(g[col].to_numpy()*fator, familia)
                registro = dict(cliente=cliente, variavel=nome, modelo=familia, n=len(x),
                                unidade=un, **par, media=x.mean(), var_empirica=x.var(),
                                var_modelo=f.var())
                for q in (50, 95, 99):
                    registro[f"q{q}_obs"] = np.quantile(x, q/100)
                    registro[f"q{q}_modelo"] = f.ppf(q/100)
                np.testing.assert_allclose(x.mean(), f.mean(), rtol=1e-9)
                resultados.append(registro)
                painel(*eixos[i], x, f, familia, f"{cliente}  •  {rotulo}  (n = {len(x)})", un)
                i += 1
        fig.savefig(saida/f"{familia.lower()}_mle.png", dpi=180)
        plt.close(fig)
    tabela = pd.DataFrame(resultados)
    tabela.to_csv(saida/"estimativas_mle.csv", index=False)
    for _, grupo in tabela.groupby("modelo", sort=False):
        print(grupo.dropna(axis=1, how="all").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arquivo", type=Path)
    parser.add_argument("--saida", type=Path, default=Path("etapa2"))
    args = parser.parse_args()
    executar(args.arquivo, args.saida)
