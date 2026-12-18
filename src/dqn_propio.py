import copy
import os
import time

import numpy as np
import torch
from torch import nn

from comun_propio import RedQ, Registro, aTensor, finalizarCorrida, prepararCorrida
from entornos import crearVecEntorno

HIPERPARAMETROS = dict(
    lr=5e-4,
    tamBuffer=50_000,
    tamLote=64,
    inicioAprendizaje=1_000,
    frecuenciaEntrenamiento=4,
    frecuenciaObjetivo=1_000,
    epsInicial=1.0,
    epsFinal=0.05,
    epsFraccion=0.3,
    doble=False,
    maxGrad=10.0,
)


class BufferReplay:
    def __init__(self, capacidad, espacioObs):
        self.capacidad = capacidad
        self.obs = np.zeros((capacidad,) + espacioObs.shape, dtype=espacioObs.dtype)
        self.sig = np.zeros_like(self.obs)
        self.acciones = np.zeros(capacidad, dtype=np.int64)
        self.recompensas = np.zeros(capacidad, dtype=np.float32)
        self.terminados = np.zeros(capacidad, dtype=np.float32)
        self.posicion = 0
        self.tamano = 0

    def agregar(self, obs, accion, recompensa, sig, terminado):
        i = self.posicion
        self.obs[i], self.sig[i] = obs, sig
        self.acciones[i], self.recompensas[i], self.terminados[i] = accion, recompensa, terminado
        self.posicion = (i + 1) % self.capacidad
        self.tamano = min(self.tamano + 1, self.capacidad)

    def muestrear(self, n, rng):
        idx = rng.integers(0, self.tamano, size=n)
        return (
            aTensor(self.obs[idx]),
            torch.as_tensor(self.acciones[idx]),
            torch.as_tensor(self.recompensas[idx]),
            aTensor(self.sig[idx]),
            torch.as_tensor(self.terminados[idx]),
        )


def entrenarDqn(cfg):
    hp = {**HIPERPARAMETROS, **cfg.hiperparametros}
    carpeta = prepararCorrida(cfg)
    torch.manual_seed(cfg.semilla)
    rng = np.random.default_rng(cfg.semilla)

    vec = crearVecEntorno(cfg, shaping=True, rutaMonitor=os.path.join(carpeta, "entrenamiento"))
    vec.seed(cfg.semilla)
    obs = vec.reset()
    nAcciones = vec.action_space.n

    red = RedQ(vec.observation_space, nAcciones, cfg.featuresDim, cfg.epsEval)
    objetivo = copy.deepcopy(red)
    optimizador = torch.optim.Adam(red.parameters(), lr=hp["lr"])
    buffer = BufferReplay(hp["tamBuffer"], vec.observation_space)
    registro = Registro(cfg, carpeta)

    inicio = time.time()
    for paso in range(1, cfg.pasosTotales + 1):
        fraccion = min(1.0, paso / (hp["epsFraccion"] * cfg.pasosTotales))
        epsilon = hp["epsInicial"] + fraccion * (hp["epsFinal"] - hp["epsInicial"])
        if rng.random() < epsilon:
            accion = np.array([rng.integers(nAcciones)])
        else:
            accion, _ = red.predict(obs)

        sig, recompensa, hecho, infos = vec.step(accion)
        info = infos[0]
        siguienteReal = sig[0]
        terminado = False
        if hecho[0]:
            siguienteReal = info["terminal_observation"]
            terminado = not info.get("TimeLimit.truncated", False)
            registro.episodio(info["episode"]["r"])
        buffer.agregar(obs[0], accion[0], recompensa[0], siguienteReal, terminado)
        obs = sig

        if paso >= hp["inicioAprendizaje"] and paso % hp["frecuenciaEntrenamiento"] == 0:
            o, a, r, s, t = buffer.muestrear(hp["tamLote"], rng)
            with torch.no_grad():
                qSig = objetivo(s)
                if hp["doble"]:
                    mejor = red(s).argmax(dim=1, keepdim=True)
                    maxQ = qSig.gather(1, mejor).squeeze(1)
                else:
                    maxQ = qSig.max(dim=1).values
                meta = r + cfg.gamma * (1.0 - t) * maxQ
            q = red(o).gather(1, a.unsqueeze(1)).squeeze(1)
            perdida = nn.functional.smooth_l1_loss(q, meta)
            optimizador.zero_grad()
            perdida.backward()
            nn.utils.clip_grad_norm_(red.parameters(), hp["maxGrad"])
            optimizador.step()

        if paso % hp["frecuenciaObjetivo"] == 0:
            objetivo.load_state_dict(red.state_dict())

        registro.paso(red, paso)

    segundos = time.time() - inicio
    vec.close()
    return finalizarCorrida(cfg, carpeta, red, registro, segundos)
