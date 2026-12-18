import argparse
import json
from dataclasses import asdict, dataclass, field

from envolturas import OBSERVACIONES, SHAPINGS, etiquetaCondicion


@dataclass
class Config:
    algoritmo: str = "ppo"
    envId: str = "MiniGrid-LavaCrossingS9N1-v0"
    semilla: int = 0
    pasosTotales: int = 50_000
    gamma: float = 0.99
    shaping: str = "ninguno"
    beta: float = 0.0
    observacion: str = "imagen"
    framesApilados: int = 1
    nivelFijo: bool = False
    featuresDim: int = 128
    intervaloEval: int = 10_000
    episodiosEval: int = 50
    episodiosFinal: int = 500
    semillaEval: int = 10_000
    epsEval: float = 0.05
    dirSalida: str = "runs"
    hiperparametros: dict = field(default_factory=dict)

    def nombreCorrida(self):
        return f"{self.algoritmo}_{etiquetaCondicion(self.shaping, self.beta, self.observacion)}_{self.envId}_s{self.semilla}"

    def guardar(self, ruta):
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)


def parsearValor(texto):
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        return texto


def parserComun(algoritmos, defecto):
    p = argparse.ArgumentParser()
    p.add_argument("--algoritmo", choices=algoritmos, default=defecto)
    p.add_argument("--env", dest="envId", default="MiniGrid-LavaCrossingS9N1-v0")
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--pasos", dest="pasosTotales", type=int, default=50_000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--shaping", choices=SHAPINGS, default="ninguno")
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--observacion", choices=OBSERVACIONES, default="imagen")
    p.add_argument("--nivel-fijo", dest="nivelFijo", action="store_true")
    p.add_argument("--features-dim", dest="featuresDim", type=int, default=128)
    p.add_argument("--intervalo-eval", dest="intervaloEval", type=int, default=10_000)
    p.add_argument("--episodios-eval", dest="episodiosEval", type=int, default=50)
    p.add_argument("--episodios-final", dest="episodiosFinal", type=int, default=500)
    p.add_argument("--semilla-eval", dest="semillaEval", type=int, default=10_000)
    p.add_argument("--eps-eval", dest="epsEval", type=float, default=0.05)
    p.add_argument("--salida", dest="dirSalida", default="runs")
    p.add_argument("--hp", nargs="*", default=[], metavar="clave=valor")
    return p


def configDesdeArgs(args):
    a = dict(args)
    hp = dict(par.split("=", 1) for par in a.pop("hp"))
    a["hiperparametros"] = {k: parsearValor(v) for k, v in hp.items()}
    if a["shaping"] != "ninguno" and a["beta"] <= 0:
        raise SystemExit("con shaping hay que indicar --beta mayor que 0")
    if a["shaping"] == "ninguno":
        a["beta"] = 0.0
    return Config(**a)
