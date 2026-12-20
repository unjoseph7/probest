"""COE241, seções 3.3 e 4. Execute com o CSV original ou o validado na Etapa 1."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = 1000
CLIENTES = ["client01", "client10"]
CAMPOS = {
    "down": ("download_throughput_bps", 1e-6, "Download", "Mbit/s"),
    "up": ("upload_throughput_bps", 1e-6, "Upload", "Mbit/s"),
    "rtt_down": ("rtt_download_sec", 1000, "RTT de download", "ms"),
    "rtt_up": ("rtt_upload_sec", 1000, "RTT de upload", "ms"),
    "perda": ("packet_loss_percent", 1, "Perda", "%"),
}


def carregar(arquivo):
    d = pd.read_csv(arquivo)
    d["timestamp"] = pd.to_datetime(d.timestamp, utc=True, errors="coerce")
    ok = d[["timestamp", "client", "server"]].notna().all(axis=1)
    for nome, (col, *_) in CAMPOS.items():
        x = pd.to_numeric(d[col], errors="coerce")
        d[col] = x
        ok &= np.isfinite(x) & (x.between(0, 100) if nome == "perda" else x.gt(0))
    base = d[ok].drop_duplicates().sort_values("timestamp", kind="stable")
    print("Linhas lidas e válidas:", len(d), len(base))
    return base


def ajustar(nome, x):
    """Recebe apenas o treino. Escala converte a preditiva à unidade de exibição."""
    n = len(x)
    escala = 1.
    if nome in ("down", "up"):
        k, _, s = stats.gamma.fit(x, floc=0)
        a0, b0 = 1., 10.  # forma e taxa
        a, b = a0 + n*k, b0 + x.sum()
        post = stats.gamma(a, scale=1/b)
        pred = stats.betaprime(k, a, scale=b)
        media = k*b/(a-1)
        var = k*(k+a-1)*b**2/((a-1)**2*(a-2))
        par = dict(parametro="beta", mle=1/s, bayes=a/b, k=k, a0=a0, b0=b0,
                   an=a, bn=b, soma=x.sum(), preditiva="Beta-prime escalada")
    elif nome.startswith("rtt"):
        mu0, tau02 = 0., 1000.**2
        v = x.var(ddof=0)
        tau2 = 1/(1/tau02+n/v)
        mu = tau2*(mu0/tau02+x.sum()/v)
        post = stats.norm(mu, np.sqrt(tau2))
        pred = stats.norm(mu, np.sqrt(v+tau2))
        media, var = mu, v+tau2
        par = dict(parametro="mu", mle=x.mean(), bayes=mu, sigma2=v, mu0=mu0,
                   tau02=tau02, mu_n=mu, tau_n2=tau2, preditiva="Normal")
    else:
        a0, b0 = 1., 1.
        perdas = np.rint(x*(M/100)).astype(int)
        S = int(perdas.sum())
        a, b = a0+S, b0+n*M-S
        post = stats.beta(a,b)
        pred = stats.betabinom(M,a,b)
        escala = 100/M  # contagem -> percentual
        media = M*a/(a+b)
        var = M*a*b*(a+b+M)/((a+b)**2*(a+b+1))
        par = dict(parametro="p", mle=S/(n*M), bayes=a/(a+b), a0=a0, b0=b0,
                   an=a, bn=b, nt=M, n_total=n*M, perdas=S, preditiva="Beta-Binomial",
                   media_contagem=media, var_contagem=var, media_fracao=media/M,
                   var_fracao=var/M**2, zeros_treino=(perdas==0).sum())
    np.testing.assert_allclose([post.mean(), pred.mean(), pred.var()],
                               [par["bayes"], media, var], rtol=1e-8)
    inferior, superior = pred.ppf([.025,.975])*escala
    par.update(diferenca=par["bayes"]-par["mle"], var_posterior=post.var(),
               media_pred=media*escala, var_pred=var*escala**2,
               li95=inferior, ls95=superior)
    return par


def executar(arquivo, saida):
    saida.mkdir(exist_ok=True, parents=True)
    d = carregar(arquivo)
    resultados, cortes, previsoes = [], [], []
    fig, axes = plt.subplots(5, 2, figsize=(13, 14), layout="constrained")
    for j, cliente in enumerate(CLIENTES):
        g = d[d.client == cliente]
        n = 7*len(g)//10
        treino, teste = g.iloc[:n], g.iloc[n:]
        if min(len(treino),len(teste)) < 2 or treino.timestamp.max() >= teste.timestamp.min():
            raise ValueError("Verifique o tamanho da série e os empates no corte.")
        cortes.append(dict(cliente=cliente, n_treino=n, n_teste=len(teste),
                           inicio_treino=treino.timestamp.min(), fim_treino=treino.timestamp.max(),
                           inicio_teste=teste.timestamp.min(), fim_teste=teste.timestamp.max()))
        for i, (nome, (col, fator, titulo, un)) in enumerate(CAMPOS.items()):
            par = ajustar(nome, treino[col].to_numpy()*fator)
            y = teste[col].to_numpy()*fator
            # Perda original para avaliação principal e versão arredondada para comparação.
            comp = np.rint(y*(M/100))*(100/M) if nome == "perda" else y
            lo, hi = par["li95"], par["ls95"]
            cobertura = ((comp>=lo) & (comp<=hi)).mean()
            resultados.append(dict(cliente=cliente, variavel=nome, unidade=un, n_treino=n,
                                   n_teste=len(y), **par, media_teste=y.mean(),
                                   var_teste=y.var(ddof=1), erro_media=par["media_pred"]-y.mean(),
                                   media_teste_escala_modelo=comp.mean(),
                                   var_teste_escala_modelo=comp.var(ddof=1),
                                   cobertura95_escala_modelo=cobertura))
            previsoes.append(pd.DataFrame(dict(cliente=cliente, variavel=nome,
                timestamp=teste.timestamp, servidor=teste.server, unidade=un,
                observado=y, observado_escala_modelo=comp, previsto=par["media_pred"],
                li95=lo, ls95=hi)))
            ax = axes[i,j]
            t = np.arange(1,len(y)+1)
            ax.axhspan(lo, hi, color="#d9eaf3", label="Intervalo preditivo de 95%")
            ax.scatter(t, y, color="#1c5068", s=11, alpha=.72, label="Teste original")
            ax.axhline(par["media_pred"], color="#bb4510", lw=2, label="Média preditiva")
            ax.axhline(y.mean(), color="#161e24", ls="--", lw=1.5, label="Média do teste")
            ax.set(title=f"{cliente}  |  {titulo} ({un})", xlim=(0,len(y)+1))
            ax.spines[["top","right"]].set_visible(False)
            if i==4:
                ax.set_xlabel("Medição em ordem temporal no teste")
    fig.suptitle("Previsão fixa para o período de teste", fontsize=17)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(saida/"previsoes_bayes.png", dpi=160)
    plt.close(fig)
    for nome, dados in [("cortes",cortes), ("resultados_bayes",resultados),
                        ("previsoes_teste",pd.concat(previsoes,ignore_index=True))]:
        tabela = pd.DataFrame(dados)
        tabela.to_csv(saida/f"{nome}.csv", index=False)
        if nome != "previsoes_teste":
            print(tabela.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--saida", type=Path, default=Path("etapa3"))
    args = parser.parse_args()
    executar(args.csv, args.saida)
