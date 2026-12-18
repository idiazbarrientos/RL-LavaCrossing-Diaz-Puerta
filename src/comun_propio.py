import csv
import json
import os
import time

import torch
from torch import nn

from entornos import crearVecEntorno
from evaluacion import evaluacionFinal, evaluar
from redes import CnnPequena


def aTensor(obs):
    return torch.as_tensor(obs).float()


class RedQ(nn.Module):
    def __init__(self, espacioObs, nAcciones, featuresDim, epsEval=0.05):
        super().__init__()
        self.extractor = CnnPequena(espacioObs, featuresDim)
        self.salida = nn.Linear(self.extractor.features_dim, nAcciones)
        self.nAcciones = nAcciones
        self.epsEval = epsEval

    def forward(self, obs):
        return self.salida(self.extractor(obs))

    def predict(self, obs, deterministic=True):
        with torch.no_grad():
            acciones = self(aTensor(obs)).argmax(dim=1)
            if deterministic:
                return acciones.numpy(), None
            azar = torch.rand(acciones.shape) < self.epsEval
            aleatorias = torch.randint(self.nAcciones, acciones.shape)
            return torch.where(azar, aleatorias, acciones).numpy(), None


class RedActorCritico(nn.Module):
    def __init__(self, espacioObs, nAcciones, featuresDim):
        super().__init__()
        self.extractor = CnnPequena(espacioObs, featuresDim)
        self.politica = nn.Linear(self.extractor.features_dim, nAcciones)
        self.valor = nn.Linear(self.extractor.features_dim, 1)

    def forward(self, obs):
        f = self.extractor(obs)
        return self.politica(f), self.valor(f).squeeze(-1)

    def actuar(self, obs):
        with torch.no_grad():
            logits, valor = self(aTensor(obs))
            dist = torch.distributions.Categorical(logits=logits)
            accion = dist.sample()
            return accion.numpy(), dist.log_prob(accion).numpy(), valor.numpy()

    def valorDe(self, obs):
        with torch.no_grad():
            return self(aTensor(obs))[1].numpy()

    def predict(self, obs, deterministic=True):
        with torch.no_grad():
            logits, _ = self(aTensor(obs))
            if deterministic:
                return logits.argmax(dim=1).numpy(), None
            return torch.distributions.Categorical(logits=logits).sample().numpy(), None


class Registro:
    CAMPOS = ["pasos", "episodios", "episodiosExito", "segundos", "tasaExito", "pasosExitoMedio", "recompensaMedia"]

    def __init__(self, cfg, carpeta):
        self.cfg = cfg
        self.rutaCsv = os.path.join(carpeta, "curva_eval.csv")
        self.vecEval = crearVecEntorno(cfg, shaping=False)
        self.proximo = cfg.intervaloEval
        self.episodios = 0
        self.episodiosExito = 0
        self.inicio = time.time()
        with open(self.rutaCsv, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, self.CAMPOS).writeheader()

    def episodio(self, recompensaOriginal):
        self.episodios += 1
        if recompensaOriginal > 0:
            self.episodiosExito += 1

    def paso(self, red, pasos):
        if pasos < self.proximo:
            return
        r = evaluar(red, self.vecEval, self.cfg.episodiosEval, self.cfg.semillaEval, determinista=False)
        fila = {"pasos": pasos, "episodios": self.episodios, "episodiosExito": self.episodiosExito, "segundos": round(time.time() - self.inicio, 2), **r}
        with open(self.rutaCsv, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, self.CAMPOS).writerow(fila)
        self.proximo += self.cfg.intervaloEval

    def cerrar(self):
        self.vecEval.close()


def prepararCorrida(cfg):
    carpeta = os.path.join(cfg.dirSalida, cfg.nombreCorrida())
    os.makedirs(carpeta, exist_ok=True)
    cfg.guardar(os.path.join(carpeta, "config.json"))
    return carpeta


def finalizarCorrida(cfg, carpeta, red, registro, segundos, pasosReales=None):
    final = evaluacionFinal(red, cfg)
    final["episodiosEntrenamiento"] = registro.episodios
    final["episodiosExitoEntrenamiento"] = registro.episodiosExito
    final["segundos"] = round(segundos, 2)
    final["pasosSolicitados"] = cfg.pasosTotales
    final["pasosReales"] = cfg.pasosTotales if pasosReales is None else pasosReales
    final["pasosPorSegundo"] = round(final["pasosReales"] / segundos, 1)
    with open(os.path.join(carpeta, "resultado_final.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)
    torch.save(red.state_dict(), os.path.join(carpeta, "modelo.pt"))
    registro.cerrar()
    return final
