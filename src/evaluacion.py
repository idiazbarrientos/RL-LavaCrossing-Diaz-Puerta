import csv
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from entornos import crearVecEntorno
from evaluacion_base import combinarFinal
from azar_evaluacion import azarEvaluacion


@azarEvaluacion
def evaluar(modelo, vec, episodios, semillaBase, determinista=False):
    exitos = []
    pasosExito = []
    recompensas = []
    for i in range(episodios):
        vec.seed(semillaBase + i)
        obs = vec.reset()
        pasos = 0
        hecho = False
        while not hecho:
            accion, _ = modelo.predict(obs, deterministic=determinista)
            obs, r, d, _ = vec.step(accion)
            pasos += 1
            hecho = bool(d[0])
        exito = bool(r[0] > 0)
        exitos.append(exito)
        recompensas.append(float(r[0]))
        if exito:
            pasosExito.append(pasos)
    return {
        "tasaExito": float(np.mean(exitos)),
        "pasosExitoMedio": float(np.mean(pasosExito)) if pasosExito else float("nan"),
        "recompensaMedia": float(np.mean(recompensas)),
    }


def evaluacionFinal(modelo, cfg):
    vec = crearVecEntorno(cfg, shaping=False)
    estocastica = evaluar(modelo, vec, cfg.episodiosFinal, cfg.semillaEval, determinista=False)
    determinista = evaluar(modelo, vec, cfg.episodiosFinal, cfg.semillaEval, determinista=True)
    vec.close()
    return combinarFinal(estocastica, determinista)


class CallbackEvaluacion(BaseCallback):
    CAMPOS = ["pasos", "episodios", "episodiosExito", "segundos", "tasaExito", "pasosExitoMedio", "recompensaMedia"]

    def __init__(self, cfg, rutaCsv):
        super().__init__()
        self.cfg = cfg
        self.rutaCsv = rutaCsv
        self.vecEval = crearVecEntorno(cfg, shaping=False)
        self.proximo = cfg.intervaloEval
        self.inicio = None
        self.episodios = 0
        self.episodiosExito = 0
        with open(rutaCsv, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, self.CAMPOS).writeheader()

    def _on_training_start(self):
        self.inicio = time.time()

    def _registrar(self):
        r = evaluar(self.model, self.vecEval, self.cfg.episodiosEval, self.cfg.semillaEval)
        fila = {"pasos": self.num_timesteps, "episodios": self.episodios, "episodiosExito": self.episodiosExito, "segundos": round(time.time() - self.inicio, 2), **r}
        with open(self.rutaCsv, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, self.CAMPOS).writerow(fila)

    def _contarEpisodios(self):
        for hecho, info in zip(self.locals["dones"], self.locals["infos"]):
            if hecho:
                self.episodios += 1
                if info.get("episode", {}).get("r", 0.0) > 0:
                    self.episodiosExito += 1

    def _on_step(self):
        self._contarEpisodios()
        if self.num_timesteps >= self.proximo:
            self._registrar()
            self.proximo += self.cfg.intervaloEval
        return True

    def _on_training_end(self):
        self.vecEval.close()
