"""COE241, itens 6.1 e 6.2. Uso: python etapa5_lrt.py ndt_tests_corrigido.csv"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import stats, special, optimize

ALFA = 0.05
CLIENTES = ["client01", "client10"]


def carregar(arquivo):
    """Reproduz a exclusão por linha da Etapa 1 e aceita também dados_validos.csv."""
    df = pd.read_csv(arquivo)
    df["timestamp"] = pd.to_datetime(df.timestamp, utc=True, errors="coerce")
    ok = df[["timestamp", "client", "server"]].notna().all(axis=1)
    for col in ["download_throughput_bps", "upload_throughput_bps",
                "rtt_download_sec", "rtt_upload_sec", "packet_loss_percent"]:
        x = pd.to_numeric(df[col], errors="coerce")
        df[col] = x
        ok &= np.isfinite(x) & (x.between(0, 100) if col == "packet_loss_percent" else x.gt(0))
    base = df[ok].drop_duplicates().sort_values("timestamp", kind="stable")
    grupos = [base[base.client == cliente] for cliente in CLIENTES]
    if any(len(g) < 2 for g in grupos):
        raise ValueError("Amostras insuficientes para os clientes selecionados.")
    print(f"Registros lidos: {len(df)} | Válidos: {len(base)}")
    return grupos


def lrt(a, b, modelo, ajuste="H0"):
    """Estima o parâmetro comum uma vez e mantém o mesmo valor nas duas hipóteses."""
    na, nb = len(a), len(b)
    y = np.concatenate([a, b])
    n = len(y)
    ma, mb, m = a.mean(), b.mean(), y.mean()
    if modelo == "Gamma":
        # Sob H0 a origem é zero e ambos os grupos compartilham a taxa.
        if ajuste == "H0":
            k, _, escala = stats.gamma.fit(y, floc=0)
            np.testing.assert_allclose(k/m, 1/escala)
        else:
            # Sensibilidade: forma compartilhada e taxas diferentes (perfil sob H1).
            delta = (na*np.log(ma) + nb*np.log(mb))/n - np.log(y).mean()
            k = optimize.brentq(lambda z: np.log(z)-special.digamma(z)-delta, 1e-8, 1e7)
        fixo, valor = "k", k
        t0, ta, tb = k/m, k/ma, k/mb
        def loglik(x, taxa):
            return stats.gamma.logpdf(x, a=k, scale=1/taxa).sum()
        w = 2*k*(na*np.log(m/ma) + nb*np.log(m/mb))
    elif modelo == "Normal":
        # Sob H1 o estimador comum utiliza os resíduos dentro dos grupos, divisor n.
        v = y.var(ddof=0) if ajuste == "H0" else (na*a.var()+nb*b.var())/n
        fixo, valor = "sigma2", v
        t0, ta, tb = m, ma, mb
        def loglik(x, mu):
            return stats.norm.logpdf(x, loc=mu, scale=np.sqrt(v)).sum()
        w = na*nb*(ma-mb)**2/(n*v)
    else:
        raise ValueError(modelo)
    l0 = loglik(y, t0)
    l1 = loglik(a, ta) + loglik(b, tb)
    np.testing.assert_allclose(w, 2*(l1-l0), rtol=1e-10, atol=1e-9)
    crit = stats.chi2.ppf(1-ALFA, df=1)
    return dict(modelo=modelo, ajuste_previo=ajuste, nA=na, nB=nb, n=n,
                media_A=ma, media_B=mb, media_conjunta=m, diferenca_A_B=ma-mb,
                parametro_fixo=fixo, valor_fixo=valor, theta0=t0, thetaA=ta, thetaB=tb,
                logL0=l0, logL1=l1, Lambda=np.exp(l0-l1), W=w, W_log=2*(l1-l0),
                alfa=ALFA, critico=crit, p_valor=stats.chi2.sf(w, df=1), rejeita_H0=w>crit)


def executar(arquivo, saida):
    grupos = carregar(arquivo)
    linhas = []
    for modelo, col, fator in [("Gamma", "download_throughput_bps", 1e-6),
                               ("Normal", "rtt_download_sec", 1000.)]:
        a, b = [g[col].to_numpy()*fator for g in grupos]
        for ajuste in ["H0", "H1"]:
            linhas.append(lrt(a, b, modelo, ajuste))
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(saida, index=False)
    print(tabela.T.to_string(float_format=lambda x: f"{x:.12g}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arquivo", type=Path)
    parser.add_argument("--saida", type=Path, default=Path("resultados_lrt.csv"))
    args = parser.parse_args()
    executar(args.arquivo, args.saida)
