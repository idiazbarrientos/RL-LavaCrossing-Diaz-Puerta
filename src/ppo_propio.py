import os
import time

import numpy as np
import torch
from torch import nn

from comun_propio import RedActorCritico, Registro, aTensor, finalizarCorrida, prepararCorrida
from entornos import crearVecEntorno

HIPERPARAMETROS = dict(
    lr=3e-4,
    nPasos=512,
    epocas=4,
    tamLote=128,
    lambdaGae=0.95,
    clip=0.2,
    coefEntropia=0.01,
    coefValor=0.5,
    maxGrad=0.5,
)


def calcularGae(recompensas, valores, terminados, ultimoValor, gamma, lambdaGae):
    n = len(recompensas)
    ventajas = np.zeros(n, dtype=np.float32)
    acumulado = 0.0
    for t in reversed(range(n)):
        sigValor = ultimoValor if t == n - 1 else valores[t + 1]
        continua = 1.0 - terminados[t]
        delta = recompensas[t] + gamma * sigValor * continua - valores[t]
        acumulado = delta + gamma * lambdaGae * continua * acumulado
        ventajas[t] = acumulado
    return ventajas


def entrenarPpo(cfg):
    hp = {**HIPERPARAMETROS, **cfg.hiperparametros}
    carpeta = prepararCorrida(cfg)
    torch.manual_seed(cfg.semilla)
    rng = np.random.default_rng(cfg.semilla)

    vec = crearVecEntorno(cfg, shaping=True, rutaMonitor=os.path.join(carpeta, "entrenamiento"))
    vec.seed(cfg.semilla)
    obs = vec.reset()

    red = RedActorCritico(vec.observation_space, vec.action_space.n, cfg.featuresDim)
    optimizador = torch.optim.Adam(red.parameters(), lr=hp["lr"], eps=1e-5)
    registro = Registro(cfg, carpeta)

    n = hp["nPasos"]
    bufObs = np.zeros((n,) + vec.observation_space.shape, dtype=vec.observation_space.dtype)
    bufAcciones = np.zeros(n, dtype=np.int64)
    bufLogp = np.zeros(n, dtype=np.float32)
    bufValores = np.zeros(n, dtype=np.float32)
    bufRecompensas = np.zeros(n, dtype=np.float32)
    bufTerminados = np.zeros(n, dtype=np.float32)

    paso = 0
    inicio = time.time()
    while paso < cfg.pasosTotales:
        for t in range(n):
            accion, logp, valor = red.actuar(obs)
            sig, recompensa, hecho, infos = vec.step(accion)
            info = infos[0]
            r = float(recompensa[0])
            if hecho[0]:
                registro.episodio(info["episode"]["r"])
                if info.get("TimeLimit.truncated", False):
                    r += cfg.gamma * float(red.valorDe(info["terminal_observation"][None])[0])
            bufObs[t], bufAcciones[t], bufLogp[t], bufValores[t] = obs[0], accion[0], logp[0], valor[0]
            bufRecompensas[t], bufTerminados[t] = r, float(hecho[0])
            obs = sig
            paso += 1
            registro.paso(red, paso)

        ultimoValor = float(red.valorDe(obs)[0])
        ventajas = calcularGae(bufRecompensas, bufValores, bufTerminados, ultimoValor, cfg.gamma, hp["lambdaGae"])
        retornos = ventajas + bufValores

        tObs = aTensor(bufObs)
        tAcc = torch.as_tensor(bufAcciones)
        tLogp = torch.as_tensor(bufLogp)
        tVent = torch.as_tensor(ventajas)
        tRet = torch.as_tensor(retornos)

        for _ in range(hp["epocas"]):
            orden = rng.permutation(n)
            for i in range(0, n, hp["tamLote"]):
                idx = torch.as_tensor(orden[i:i + hp["tamLote"]])
                logits, valores = red(tObs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                razon = torch.exp(dist.log_prob(tAcc[idx]) - tLogp[idx])
                v = tVent[idx]
                v = (v - v.mean()) / (v.std() + 1e-8)
                perdidaPolitica = -torch.min(razon * v, torch.clamp(razon, 1 - hp["clip"], 1 + hp["clip"]) * v).mean()
                perdidaValor = nn.functional.mse_loss(valores, tRet[idx])
                perdida = perdidaPolitica + hp["coefValor"] * perdidaValor - hp["coefEntropia"] * dist.entropy().mean()
                optimizador.zero_grad()
                perdida.backward()
                nn.utils.clip_grad_norm_(red.parameters(), hp["maxGrad"])
                optimizador.step()

    segundos = time.time() - inicio
    vec.close()
    return finalizarCorrida(cfg, carpeta, red, registro, segundos, pasosReales=paso)
