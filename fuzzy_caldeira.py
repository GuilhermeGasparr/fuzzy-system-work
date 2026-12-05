#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Avaliação Sistemas Fuzzy - Controle de vazão de uma caldeira
============================================================

Entradas : Temperatura T in [800, 1200] ºC  (Baixa/Média/Alta: trapezoidal, triangular, trapezoidal)
           Pressão     P in [4, 12] atm     (Baixa/Média/Alta: gaussianas)
Saída    : Vazão       V in [0, 3] m3/s     (5 termos: trapezoidal/triangulares)
Regras   : 9 regras (matriz 3x3 do enunciado)

Dois sistemas são implementados (mesma base de conhecimento, mesmas funções de pertinência;
muda a "máquina de inferência"):

  Sistema A - Mamdani clássico
      fuzzificação singleton | E = mínimo | implicação = mínimo | agregação = máximo
      defuzzificação = centro de gravidade (centróide)

  Sistema B - Larsen / FLS de Mendel (1995), eq. (48)
      fuzzificação singleton | E = produto | implicação = produto
      defuzzificação = "height" (média ponderada dos centróides dos consequentes)

Todos os experimentos do enunciado (itens a-j) são executados por main().
Uso:  python fuzzy_caldeira.py            (gera a pasta ./resultados)
"""
import json
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.environ.get("OUT_DIR", "resultados")
FIG = os.path.join(OUT, "figuras")
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Funções de pertinência
# ---------------------------------------------------------------------------
T_LIM, P_LIM, V_LIM = (800.0, 1200.0), (4.0, 12.0), (0.0, 3.0)
NY = 1201
Y = np.linspace(*V_LIM, NY)          # universo de discurso discretizado da saída


def trapmf(x, a, b, c, d):
    """Trapezoidal (a,b,c,d). Aceita ombros (a==b ou c==d). Vale 0 fora do suporte [a,d]."""
    x = np.asarray(x, float)
    y = np.zeros_like(x)
    if b > a:
        m = (x > a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        m = (x > c) & (x < d)
        y[m] = (d - x[m]) / (d - c)
    return y


def trimf(x, a, b, c):
    """Triangular (a,b,c) = trapezoidal com platô de largura zero."""
    return trapmf(x, a, b, b, c)


def gaussmf(x, c, s):
    """Gaussiana: mu(x) = exp(-(x-c)^2 / (2 s^2))."""
    x = np.asarray(x, float)
    return np.exp(-((x - c) ** 2) / (2.0 * s ** 2))


def mu_temperatura(T):
    return np.stack([trapmf(T, 800, 800, 850, 900),
                     trimf(T, 850, 950, 1050),
                     trapmf(T, 1000, 1050, 1200, 1200)], axis=-1)


def mu_pressao(P):
    return np.stack([gaussmf(P, 4, 1.0), gaussmf(P, 8, 1.5), gaussmf(P, 12, 1.0)], axis=-1)


# Termos de saída: Baixa, Média-Baixa, Média, Média-Alta, Alta
MU_V = np.stack([trapmf(Y, 0.0, 0.0, 0.5, 0.8),
                 trimf(Y, 0.5, 0.9, 1.3),
                 trimf(Y, 1.0, 1.5, 2.0),
                 trimf(Y, 1.7, 2.2, 2.6),
                 trapmf(Y, 2.3, 2.6, 3.0, 3.0)])
CENT = (MU_V * Y).sum(1) / MU_V.sum(1)          # centro de gravidade de cada consequente
NOMES_V = ["Baixa", "Média-Baixa", "Média", "Média-Alta", "Alta"]

# Base de regras: (termo de T, termo de P) -> termo de saída (índices 0..4)
#               P=Baixa  P=Média  P=Alta
REGRAS = np.array([[0, 1, 2],      # T Baixa
                   [1, 2, 3],      # T Média
                   [2, 3, 4]])     # T Alta
CONS = [int(REGRAS[i, j]) for i in range(3) for j in range(3)]   # ordem: R1..R9

# ---------------------------------------------------------------------------
# 2. Operadores
# ---------------------------------------------------------------------------
TNORMAS = {
    "min": np.minimum,
    "produto": np.multiply,
    "hamacher": lambda a, b: np.where(a + b - a * b > 0, a * b / np.maximum(a + b - a * b, 1e-300), 0.0),
    "lukasiewicz": lambda a, b: np.maximum(0.0, a + b - 1.0),
}
IMPL = {"min": np.minimum, "produto": np.multiply}


def defuzz_conjunto(mu, metodo):
    """Defuzzifica um conjunto fuzzy discretizado (n, NY). Devolve NaN se o conjunto é vazio."""
    mx = mu.max(1)
    ok = mx > 1e-12
    if metodo == "centroide":
        r = (mu * Y).sum(1) / np.where(ok, mu.sum(1), 1.0)
    elif metodo == "bissetriz":
        cs = np.cumsum(mu, axis=1)
        r = Y[(cs >= 0.5 * cs[:, -1:]).argmax(1)]
    else:
        mask = mu >= (mx[:, None] - 1e-9)
        som = Y[mask.argmax(1)]
        lom = Y[NY - 1 - mask[:, ::-1].argmax(1)]
        if metodo == "mom":      # média dos máximos
            r = (mask * Y).sum(1) / mask.sum(1)
        elif metodo == "com":    # centro dos máximos = (menor máx + maior máx)/2
            r = 0.5 * (som + lom)
        elif metodo == "som":
            r = som
        elif metodo == "lom":
            r = lom
        else:
            raise ValueError(metodo)
    return np.where(ok, r, np.nan)


class SistemaFuzzy:
    """Sistema fuzzy Mamdani/Larsen de duas entradas e uma saída."""

    def __init__(self, nome, e="min", impl="min", agg="max", defuzz="centroide"):
        self.nome, self.e, self.impl, self.agg, self.defuzz = nome, e, impl, agg, defuzz

    def ativacoes(self, T, P):
        mT, mP = mu_temperatura(T), mu_pressao(P)
        tn = TNORMAS[self.e]
        return np.stack([tn(mT[:, i], mP[:, j]) for i in range(3) for j in range(3)], axis=1)

    def _chunk(self, T, P):
        w = self.ativacoes(T, P)                                   # (n, 9)
        if self.defuzz == "height":                                # eq. (46)/(48) de Mendel
            den = w.sum(1)
            return np.where(den > 0, (w * CENT[CONS]).sum(1) / np.where(den > 0, den, 1), np.nan)
        agg = np.zeros((len(T), NY))
        f = IMPL[self.impl]
        for r in range(9):
            c = f(w[:, r:r + 1], MU_V[CONS[r]][None, :])
            agg = np.maximum(agg, c) if self.agg == "max" else np.minimum(1.0, agg + c)
        return defuzz_conjunto(agg, self.defuzz)

    def prever(self, T, P, clip=False):
        """V = f(T,P). clip=True limita as entradas ao universo de discurso (saturação)."""
        T, P = np.broadcast_arrays(np.asarray(T, float), np.asarray(P, float))
        shp = T.shape
        T, P = T.ravel().copy(), P.ravel().copy()
        if clip:
            T, P = np.clip(T, *T_LIM), np.clip(P, *P_LIM)
        out = np.empty(T.size)
        for s in range(0, T.size, 1500):
            out[s:s + 1500] = self._chunk(T[s:s + 1500], P[s:s + 1500])
        return out.reshape(shp)


# Sistemas escolhidos
def sistema_A(**kw):
    return SistemaFuzzy("A (Mamdani)", **{**dict(e="min", impl="min", agg="max", defuzz="centroide"), **kw})


def sistema_B(**kw):
    return SistemaFuzzy("B (Larsen/Mendel)", **{**dict(e="produto", impl="produto", agg="max", defuzz="height"), **kw})


# ---------------------------------------------------------------------------
# 3. Dados do enunciado e utilitários
# ---------------------------------------------------------------------------
TESTES = [(850, 8, 1.01), (900, 4.5, 0.42), (1000, 9, 1.63), (1100, 6, 1.70), (1150, 10, 2.43),
          (880, 11, 1.47), (950, 7, 1.01), (1049, 5, 1.26), (1089, 7, 1.74), (1170, 9, 2.15)]
GT = np.linspace(*T_LIM, 101)       # grade fina (superfície, monotonicidade, comparações)
GP = np.linspace(*P_LIM, 101)


def superficie(sis, gt=GT, gp=GP, clip=False):
    TT, PP = np.meshgrid(gt, gp, indexing="ij")
    return sis.prever(TT, PP, clip=clip)


def avaliar_testes(sis):
    t = np.array([x[0] for x in TESTES], float)
    p = np.array([x[1] for x in TESTES], float)
    d = np.array([x[2] for x in TESTES], float)
    v = sis.prever(t, p)
    er = np.abs(v - d) / d * 100.0
    return dict(v=v, erro_rel=er, erro_medio=float(np.nanmean(er)), erro_mediano=float(np.nanmedian(er)), mae=float(np.nanmean(np.abs(v - d))),
                rmse=float(np.sqrt(np.nanmean((v - d) ** 2))), erro_max=float(np.nanmax(er)))


def interp_bilinear(M, gt, gp, t, p):
    """Interpolação linear (bilinear) sobre a matriz M (linhas = T, colunas = P)."""
    i = np.clip(np.searchsorted(gt, t) - 1, 0, len(gt) - 2)
    j = np.clip(np.searchsorted(gp, p) - 1, 0, len(gp) - 2)
    u = (t - gt[i]) / (gt[i + 1] - gt[i])
    v = (p - gp[j]) / (gp[j + 1] - gp[j])
    return ((1 - u) * (1 - v) * M[i, j] + u * (1 - v) * M[i + 1, j]
            + (1 - u) * v * M[i, j + 1] + u * v * M[i + 1, j + 1])


def monotonicidade(Z, gt=GT, gp=GP, tol=1e-6):
    """Detecta quedas de V quando T aumenta (P fixa) ou P aumenta (T fixa)."""
    dT, dP = np.diff(Z, axis=0), np.diff(Z, axis=1)
    vT, vP = dT < -tol, dP < -tol
    def faixa(v, eixo):
        """Faixa (T,P) das violações; a diferença ao longo de 'eixo' cobre dois pontos da grade."""
        if not v.any():
            return None
        ii, jj = np.where(v)
        ti, tj = (1, 0) if eixo == 0 else (0, 1)
        return dict(T=[float(gt[ii.min()]), float(gt[ii.max() + ti])], P=[float(gp[jj.min()]), float(gp[jj.max() + tj])])
    return dict(n_T=int(vT.sum()), n_P=int(vP.sum()),
                frac=float((vT.sum() + vP.sum()) / (vT.size + vP.size)),
                queda_max_T=float(-np.nanmin(dT)) if vT.any() else 0.0,
                queda_max_P=float(-np.nanmin(dP)) if vP.any() else 0.0,
                regiao_T=faixa(vT, 0), regiao_P=faixa(vP, 1), vT=vT, vP=vP)


def estabilidade(sis, frac=0.01):
    """Perturbações de ±1% (em T, em P e em ambos) numa grade interior do universo."""
    gt, gp = np.linspace(812, 1188, 61), np.linspace(4.1, 11.85, 61)
    TT, PP = np.meshgrid(gt, gp, indexing="ij")
    V0 = sis.prever(TT, PP)
    dif = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if a == 0 and b == 0:
                continue
            dif.append(np.abs(sis.prever(TT * (1 + a * frac), PP * (1 + b * frac)) - V0))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dif = np.nanmax(np.stack(dif), axis=0)
    return dict(max=float(np.nanmax(dif)), medio=float(np.nanmean(dif)), p99=float(np.nanpercentile(dif, 99)),
                mapa=dif, gt=gt, gp=gp)


def metricas(sis, Zbase=None):
    Z = superficie(sis)
    te = avaliar_testes(sis)
    mo = monotonicidade(Z)
    est = estabilidade(sis)
    d = dict(erro_medio=te["erro_medio"], cobertura=float(np.mean(~np.isnan(Z))),
             salto_max=float(np.nanmax([np.nanmax(np.abs(np.diff(Z, axis=0))), np.nanmax(np.abs(np.diff(Z, axis=1)))])),
             viol_mono=mo["frac"] * 100, queda_mono=max(mo["queda_max_T"], mo["queda_max_P"]), estab_max=est["max"], estab_medio=est["medio"])
    if Zbase is not None:
        df = np.abs(Z - Zbase)
        d["dif_media"], d["dif_max"] = float(np.nanmean(df)), float(np.nanmax(df))
    return d


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items() if k not in ("vT", "vP", "mapa", "gt", "gp")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [None if (isinstance(x, float) and np.isnan(x)) else x for x in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ---------------------------------------------------------------------------
# 4. Gráficos
# ---------------------------------------------------------------------------
def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, nome), dpi=140)
    plt.close(fig)


def fig_funcoes_pertinencia():
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    xt = np.linspace(800, 1200, 801)
    for k, n in enumerate(["Baixa", "Média", "Alta"]):
        ax[0].plot(xt, mu_temperatura(xt)[:, k], label=n)
    xp = np.linspace(4, 12, 801)
    for k, n in enumerate(["Baixa", "Média", "Alta"]):
        ax[1].plot(xp, mu_pressao(xp)[:, k], label=n)
    for k, n in enumerate(NOMES_V):
        ax[2].plot(Y, MU_V[k], label=f"{n} (c={CENT[k]:.2f})")
    for a, t, x in zip(ax, ["Temperatura", "Pressão", "Vazão"], ["T (ºC)", "P (atm)", "V (m³/s)"]):
        a.set_title(t); a.set_xlabel(x); a.set_ylabel("Grau de pertinência"); a.grid(alpha=.3); a.legend(fontsize=8)
    salvar(fig, "fig01_funcoes_pertinencia.png")


def fig_testes(A, B, tA, tB):
    x = np.arange(1, 11)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    w = 0.27
    ax[0].bar(x - w, [t[2] for t in TESTES], w, label="Desejada", color="gray")
    ax[0].bar(x, tA["v"], w, label="Sistema A"); ax[0].bar(x + w, tB["v"], w, label="Sistema B")
    ax[0].set_xlabel("Teste"); ax[0].set_ylabel("Vazão (m³/s)"); ax[0].set_xticks(x); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[0].set_title("Vazão desejada × fuzzy")
    ax[1].bar(x - w / 2, tA["erro_rel"], w, label=f"A (média {tA['erro_medio']:.1f}%)")
    ax[1].bar(x + w / 2, tB["erro_rel"], w, label=f"B (média {tB['erro_medio']:.1f}%)")
    ax[1].set_xlabel("Teste"); ax[1].set_ylabel("Erro relativo (%)"); ax[1].set_xticks(x); ax[1].legend(); ax[1].grid(alpha=.3)
    ax[1].set_title("Erro relativo por teste")
    salvar(fig, "fig02_testes_erro.png")


def fig_superficies(ZA, ZB):
    TT, PP = np.meshgrid(GT, GP, indexing="ij")
    fig = plt.figure(figsize=(13, 10))
    for r, (Z, nm) in enumerate([(ZA, "Sistema A (Mamdani)"), (ZB, "Sistema B (Larsen/Mendel)")]):
        ax = fig.add_subplot(2, 2, 2 * r + 1, projection="3d")
        ax.plot_surface(TT, PP, Z, cmap="viridis", linewidth=0, antialiased=True)
        ax.set_xlabel("T (ºC)"); ax.set_ylabel("P (atm)"); ax.set_zlabel("V (m³/s)"); ax.set_title(nm)
        ax.view_init(elev=26, azim=-125)
        ax = fig.add_subplot(2, 2, 2 * r + 2)
        cs = ax.contourf(TT, PP, Z, levels=15, cmap="viridis")
        ax.contour(TT, PP, Z, levels=15, colors="k", linewidths=.3)
        fig.colorbar(cs, ax=ax, label="V (m³/s)")
        ax.set_xlabel("T (ºC)"); ax.set_ylabel("P (atm)"); ax.set_title(f"Curvas de nível - {nm}")
    salvar(fig, "fig03_superficies.png")
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    cs = ax.contourf(TT, PP, ZB - ZA, levels=15, cmap="coolwarm", norm=matplotlib.colors.TwoSlopeNorm(0))
    fig.colorbar(cs, label="V_B − V_A (m³/s)"); ax.set_xlabel("T (ºC)"); ax.set_ylabel("P (atm)")
    ax.set_title("Diferença entre os sistemas (B − A)")
    salvar(fig, "fig04_diferenca_B_menos_A.png")


def fig_matrizes(MA, MB, gt, gp):
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
    for a, M, nm in zip(ax, [MA, MB], ["Sistema A", "Sistema B"]):
        im = a.imshow(M, cmap="viridis", origin="upper", aspect="auto")
        for i in range(10):
            for j in range(10):
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                       color="white" if M[i, j] < 1.6 else "black")
        a.set_xticks(range(10)); a.set_xticklabels([f"{p:.1f}" for p in gp], fontsize=8)
        a.set_yticks(range(10)); a.set_yticklabels([f"{t:.0f}" for t in gt], fontsize=8)
        a.set_xlabel("Pressão (atm)"); a.set_ylabel("Temperatura (ºC)"); a.set_title(f"Matriz 10×10 - {nm}")
        fig.colorbar(im, ax=a, label="V (m³/s)")
    salvar(fig, "fig05_matrizes_10x10.png")


def fig_slices(variantes, nome, titulo):
    """variantes: {sistema: {rótulo: SistemaFuzzy}}. Cortes em T (P fixa) e em P (T fixa)."""
    xt, xp = np.linspace(800, 1200, 401), np.linspace(4, 12, 401)
    fig, ax = plt.subplots(len(variantes), 2, figsize=(13, 4.2 * len(variantes)), squeeze=False)
    for r, (sn, vs) in enumerate(variantes.items()):
        for lab, s in vs.items():
            ax[r, 0].plot(xt, s.prever(xt, np.full_like(xt, 6.5)), label=lab)
            ax[r, 1].plot(xp, s.prever(np.full_like(xp, 875.0), xp), label=lab)
        ax[r, 0].set_title(f"{sn}: corte P = 6,5 atm"); ax[r, 0].set_xlabel("T (ºC)")
        ax[r, 1].set_title(f"{sn}: corte T = 875 ºC"); ax[r, 1].set_xlabel("P (atm)")
        for a in ax[r]:
            a.set_ylabel("V (m³/s)"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle(titulo)
    salvar(fig, nome)


def fig_monotonicidade(res):
    fig, ax = plt.subplots(1, len(res), figsize=(6.2 * len(res), 5), squeeze=False)
    for a, (nm, mo) in zip(ax[0], res.items()):
        vT, vP = mo["vT"], mo["vP"]
        img = np.zeros((len(GT) - 1, len(GP) - 1))
        img[:, :] = 0
        img[:vT.shape[0], :vT.shape[1]] += vT[:, :len(GP) - 1] * 1.0
        img[:vP.shape[0], :vP.shape[1]] += vP[:len(GT) - 1, :] * 2.0
        cm = matplotlib.colors.ListedColormap(["#e8f0e8", "#d62728", "#1f77b4", "#7b2d8e"])
        a.imshow(img.T, origin="lower", cmap=cm, vmin=0, vmax=3, aspect="auto",
                 extent=[GT[0], GT[-1], GP[0], GP[-1]])
        a.set_xlabel("T (ºC)"); a.set_ylabel("P (atm)")
        a.set_title(f"{nm}\nvermelho: ∂V/∂T<0 | azul: ∂V/∂P<0 | verde-claro: monotônico")
    salvar(fig, "fig08_monotonicidade.png")


def fig_estabilidade(res):
    fig, ax = plt.subplots(1, len(res), figsize=(6.4 * len(res), 4.8), squeeze=False)
    for a, (nm, e) in zip(ax[0], res.items()):
        cs = a.contourf(e["gt"], e["gp"], e["mapa"].T, levels=15, cmap="magma_r")
        fig.colorbar(cs, ax=a, label="máx |ΔV| (m³/s)")
        a.set_xlabel("T (ºC)"); a.set_ylabel("P (atm)"); a.set_title(f"{nm}: variação de V para ±1% em T e P")
    salvar(fig, "fig09_estabilidade.png")


def fig_robustez(A, B):
    xt, xp = np.linspace(700, 1300, 601), np.linspace(2, 14, 601)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for r, s in enumerate([A, B]):
        for c, (x, f, tt, lim) in enumerate([(xt, lambda v: (v, np.full_like(v, 8.0)), "T varia, P = 8 atm", T_LIM),
                                              (xp, lambda v: (np.full_like(v, 950.0), v), "P varia, T = 950 ºC", P_LIM)]):
            t, p = f(x)
            ax[r, c].plot(x, s.prever(t, p), "o", ms=2, label="sem tratamento (NaN = nenhuma regra ativa)")
            ax[r, c].plot(x, s.prever(t, p, clip=True), "-", lw=1.5, label="com clipping")
            ax[r, c].axvspan(*lim, color="green", alpha=.07)
            ax[r, c].set_title(f"{s.nome}: {tt}"); ax[r, c].set_ylabel("V (m³/s)"); ax[r, c].grid(alpha=.3)
            ax[r, c].legend(fontsize=8)
    ax[1, 0].set_xlabel("T (ºC)"); ax[1, 1].set_xlabel("P (atm)")
    salvar(fig, "fig10_robustez.png")


# ---------------------------------------------------------------------------
# 5. Experimentos
# ---------------------------------------------------------------------------
def main():
    R = {}
    A, B = sistema_A(), sistema_B()
    R["centros_consequentes"] = dict(zip(NOMES_V, CENT.tolist()))
    fig_funcoes_pertinencia()

    # ---- (a) e (b): saídas e erro relativo -------------------------------
    tA, tB = avaliar_testes(A), avaliar_testes(B)
    R["a_b"] = dict(
        tabela=[dict(teste=i + 1, T=t[0], P=t[1], desejada=t[2], A=float(tA["v"][i]), erro_A=float(tA["erro_rel"][i]),
                     B=float(tB["v"][i]), erro_B=float(tB["erro_rel"][i])) for i, t in enumerate(TESTES)],
        A={k: v for k, v in tA.items() if k not in ("v", "erro_rel")},
        B={k: v for k, v in tB.items() if k not in ("v", "erro_rel")})
    fig_testes(A, B, tA, tB)

    # ---- (c) superfícies ---------------------------------------------------
    ZA, ZB = superficie(A), superficie(B)
    fig_superficies(ZA, ZB)
    R["c"] = dict(A=dict(min=float(ZA.min()), max=float(ZA.max())), B=dict(min=float(ZB.min()), max=float(ZB.max())),
                  dif_B_A_media=float(np.mean(np.abs(ZB - ZA))), dif_B_A_max=float(np.max(np.abs(ZB - ZA))))

    # ---- (d) matriz 10x10 --------------------------------------------------
    gt, gp = np.linspace(*T_LIM, 10), np.linspace(*P_LIM, 10)
    MA, MB = superficie(A, gt, gp), superficie(B, gt, gp)
    fig_matrizes(MA, MB, gt, gp)
    np.savetxt(os.path.join(OUT, "matriz_A_10x10.csv"), MA, delimiter=";", fmt="%.4f")
    np.savetxt(os.path.join(OUT, "matriz_B_10x10.csv"), MB, delimiter=";", fmt="%.4f")
    R["d"] = dict(T=gt.tolist(), P=gp.tolist(), A=MA.tolist(), B=MB.tolist())

    # ---- (e) estimativa por interpolação ----------------------------------
    novos = [(1, 860, 8.3), (2, 910, 4.8), (3, 1010, 8.7), (4, 1090, 6.4), (5, 1140, 9.7)]
    e = []
    for ref, t, p in novos:
        orig = TESTES[ref - 1]
        linha = dict(ref=ref, T=t, P=p, T0=orig[0], P0=orig[1])
        for s, M, k in [(A, MA, "A"), (B, MB, "B")]:
            linha[k] = dict(interp=float(interp_bilinear(M, gt, gp, t, p)), direto=float(s.prever(t, p)),
                            item_a=float(s.prever(orig[0], orig[1])))
        e.append(linha)
    R["e"] = e

    # ---- (f) operador "E" alternativo ----------------------------------
    var_f = {"A": {"min (base)": A, "produto": sistema_A(e="produto"), "Hamacher": sistema_A(e="hamacher"),
                   "Łukasiewicz": sistema_A(e="lukasiewicz")},
             "B": {"produto (base)": B, "min": sistema_B(e="min"), "Hamacher": sistema_B(e="hamacher"),
                   "Łukasiewicz": sistema_B(e="lukasiewicz")}}
    R["f"] = {sn: {lab: metricas(s, ZA if sn == "A" else ZB) for lab, s in vs.items()} for sn, vs in var_f.items()}
    fig_slices({"Sistema A": var_f["A"], "Sistema B": var_f["B"]}, "fig06_operadores_E.png",
               "Sensibilidade ao operador do conectivo E (t-norma)")

    # ---- (g) defuzzificação alternativa --------------------------------
    var_g = {"A": {"centróide (base)": A, "bissetriz": sistema_A(defuzz="bissetriz"), "média dos máx. (MoM)": sistema_A(defuzz="mom"),
                   "centro dos máx. (CoM)": sistema_A(defuzz="com"), "menor dos máx. (SoM)": sistema_A(defuzz="som"),
                   "maior dos máx. (LoM)": sistema_A(defuzz="lom")},
             "B": {"height (base)": B, "centróide": sistema_B(defuzz="centroide"), "bissetriz": sistema_B(defuzz="bissetriz"),
                   "média dos máx. (MoM)": sistema_B(defuzz="mom")}}
    R["g"] = {sn: {lab: metricas(s, ZA if sn == "A" else ZB) for lab, s in vs.items()} for sn, vs in var_g.items()}
    fig_slices({"Sistema A": {k: v for k, v in var_g["A"].items() if "SoM" not in k and "LoM" not in k}, "Sistema B": var_g["B"]},
               "fig07_defuzzificacao.png", "Sensibilidade ao método de defuzzificação")

    # ---- (h) monotonicidade --------------------------------------------
    moA, moB = monotonicidade(ZA), monotonicidade(ZB)
    R["h"] = dict(A=moA, B=moB)
    fig_monotonicidade({"Sistema A": moA, "Sistema B": moB})

    # ---- (i) estabilidade -----------------------------------------------
    esA, esB = estabilidade(A), estabilidade(B)
    R["i"] = dict(A=esA, B=esB,
                  salto_matriz=dict(A=float(max(np.abs(np.diff(MA, axis=0)).max(), np.abs(np.diff(MA, axis=1)).max())),
                                    B=float(max(np.abs(np.diff(MB, axis=0)).max(), np.abs(np.diff(MB, axis=1)).max()))),
                  queda_matriz=dict(A=float(max(-np.diff(MA, axis=0).min(), -np.diff(MA, axis=1).min(), 0)),
                                    B=float(max(-np.diff(MB, axis=0).min(), -np.diff(MB, axis=1).min(), 0))),
                  mono_matriz=dict(A=int((np.diff(MA, axis=0) < -1e-6).sum() + (np.diff(MA, axis=1) < -1e-6).sum()),
                                   B=int((np.diff(MB, axis=0) < -1e-6).sum() + (np.diff(MB, axis=1) < -1e-6).sum())))
    fig_estabilidade({"Sistema A": esA, "Sistema B": esB})

    # ---- (j) robustez fora do universo ---------------------------------
    casos = [(780, 8), (1220, 8), (950, 3), (950, 13), (780, 3), (1220, 13), (780, 13), (1220, 3),
             (800, 8), (1200, 8), (950, 4), (950, 12)]
    rob = []
    for t, p in casos:
        linha = dict(T=t, P=p)
        for s, k in [(A, "A"), (B, "B")]:
            linha[k] = dict(sem=float(s.prever(t, p)), clip=float(s.prever(t, p, clip=True)),
                            ativacao=float(s.ativacoes(np.array([t], float), np.array([p], float)).sum()))
        rob.append(linha)
    R["j"] = rob
    fig_robustez(A, B)

    with open(os.path.join(OUT, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(jsonable(R), f, ensure_ascii=False, indent=1)
    return R


if __name__ == "__main__":
    main()
    print("Concluído. Resultados em:", OUT)
