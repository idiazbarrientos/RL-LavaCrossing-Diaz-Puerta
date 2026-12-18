import os
import queue
import time

import numpy as np
import torch
import torch.multiprocessing as mp
from torch import nn

from comun_propio import RedActorCritico, Registro, aTensor, finalizarCorrida, prepararCorrida
from entornos import crearVecEntorno

HIPERPARAMETROS = dict(
    lr=3e-4,
    nActores=2,
    largoTrayectoria=64,
    trayectoriasPorLote=4,
    clip=0.2,
    rhoBarra=1.0,
    cBarra=1.0,
    coefEntropia=0.01,
    coefValor=0.5,
    maxGrad=0.5,
)


def procesoActor(idActor, cfg, carpeta, red, cola, parar, largo):
    torch.set_num_threads(1)
    torch.manual_seed(cfg.semilla + 1000 * (idActor + 1))
    vec = crearVecEntorno(cfg, shaping=True, rutaMonitor=os.path.join(carpeta, f"entrenamiento_actor{idActor}"))
    vec.seed(cfg.semilla + 1000 * (idActor + 1))
    obs = vec.reset()
    while not parar.is_set():
        bufObs, bufAcc, bufLogp, bufRec, bufHecho = [], [], [], [], []
        retornos = []
        for _ in range(largo):
            accion, logp, _ = red.actuar(obs)
            sig, recompensa, hecho, infos = vec.step(accion)
            bufObs.append(obs[0])
            bufAcc.append(accion[0])
            bufLogp.append(logp[0])
            r = float(recompensa[0])
            if hecho[0]:
                retornos.append(float(infos[0]["episode"]["r"]))
                if infos[0].get("TimeLimit.truncated", False):
                    r += cfg.gamma * float(red.valorDe(infos[0]["terminal_observation"][None])[0])
            bufRec.append(r)
            bufHecho.append(float(hecho[0]))
            obs = sig
        mensaje = dict(
            obs=np.stack(bufObs),
            acciones=np.array(bufAcc, dtype=np.int64),
            logp=np.array(bufLogp, dtype=np.float32),
            recompensas=np.array(bufRec, dtype=np.float32),
            terminados=np.array(bufHecho, dtype=np.float32),
            obsFinal=obs[0],
            retornos=retornos,
        )
        while not parar.is_set():
            try:
                cola.put(mensaje, timeout=0.5)
                break
            except queue.Full:
                pass
    vec.close()


def vtrace(razon, valores, valorFinal, recompensas, terminados, gamma, rhoBarra, cBarra):
    rho = torch.clamp(razon, max=rhoBarra)
    c = torch.clamp(razon, max=cBarra)
    continua = 1.0 - terminados
    valoresSig = torch.cat([valores[:, 1:], valorFinal.unsqueeze(1)], dim=1)
    deltas = rho * (recompensas + gamma * continua * valoresSig - valores)
    acumulado = torch.zeros_like(valorFinal)
    diferencias = torch.zeros_like(valores)
    for t in reversed(range(valores.shape[1])):
        acumulado = deltas[:, t] + gamma * continua[:, t] * c[:, t] * acumulado
        diferencias[:, t] = acumulado
    vs = valores + diferencias
    vsSig = torch.cat([vs[:, 1:], valorFinal.unsqueeze(1)], dim=1)
    ventajas = rho * (recompensas + gamma * continua * vsSig - valores)
    return vs, ventajas


def entrenarAppo(cfg):
    hp = {**HIPERPARAMETROS, **cfg.hiperparametros}
    carpeta = prepararCorrida(cfg)
    torch.manual_seed(cfg.semilla)

    vecRef = crearVecEntorno(cfg, shaping=True)
    red = RedActorCritico(vecRef.observation_space, vecRef.action_space.n, cfg.featuresDim)
    vecRef.close()
    red.share_memory()
    optimizador = torch.optim.Adam(red.parameters(), lr=hp["lr"], eps=1e-5)
    registro = Registro(cfg, carpeta)

    ctx = mp.get_context("spawn")
    cola = ctx.Queue(maxsize=2 * hp["nActores"])
    parar = ctx.Event()
    actores = [
        ctx.Process(target=procesoActor, args=(i, cfg, carpeta, red, cola, parar, hp["largoTrayectoria"]), daemon=True)
        for i in range(hp["nActores"])
    ]
    for a in actores:
        a.start()

    paso = 0
    inicio = time.time()
    try:
        while paso < cfg.pasosTotales:
            lote = [cola.get() for _ in range(hp["trayectoriasPorLote"])]
            B, T = len(lote), hp["largoTrayectoria"]
            for m in lote:
                for r in m["retornos"]:
                    registro.episodio(r)

            obs = aTensor(np.concatenate([m["obs"] for m in lote]))
            obsFinal = aTensor(np.stack([m["obsFinal"] for m in lote]))
            acciones = torch.as_tensor(np.stack([m["acciones"] for m in lote]))
            logpMu = torch.as_tensor(np.stack([m["logp"] for m in lote]))
            recompensas = torch.as_tensor(np.stack([m["recompensas"] for m in lote]))
            terminados = torch.as_tensor(np.stack([m["terminados"] for m in lote]))

            logits, valores = red(obs)
            logits = logits.view(B, T, -1)
            valores = valores.view(B, T)
            with torch.no_grad():
                valorFinal = red(obsFinal)[1]
            dist = torch.distributions.Categorical(logits=logits)
            razon = torch.exp(dist.log_prob(acciones) - logpMu)

            with torch.no_grad():
                vs, _ = vtrace(razon, valores, valorFinal, recompensas, terminados, cfg.gamma, hp["rhoBarra"], hp["cBarra"])
                vsSiguiente = torch.cat([vs[:, 1:], valorFinal.unsqueeze(1)], dim=1)
                ventajas = recompensas + cfg.gamma * (1.0 - terminados) * vsSiguiente - valores
            perdidaPolitica = -torch.min(razon * ventajas, torch.clamp(razon, 1 - hp["clip"], 1 + hp["clip"]) * ventajas).mean()
            perdidaValor = nn.functional.mse_loss(valores, vs)
            perdida = perdidaPolitica + hp["coefValor"] * perdidaValor - hp["coefEntropia"] * dist.entropy().mean()
            optimizador.zero_grad()
            perdida.backward()
            nn.utils.clip_grad_norm_(red.parameters(), hp["maxGrad"])
            optimizador.step()

            paso += B * T
            registro.paso(red, paso)
    finally:
        parar.set()
        for a in actores:
            a.join(timeout=5)
            if a.is_alive():
                a.terminate()

    segundos = time.time() - inicio
    return finalizarCorrida(cfg, carpeta, red, registro, segundos, pasosReales=paso)
