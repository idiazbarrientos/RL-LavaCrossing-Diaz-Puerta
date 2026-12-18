import gymnasium as gym
import minigrid
import numpy as np
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.wrappers import ImgObsWrapper

IDX_LAVA = OBJECT_TO_IDX["lava"]
FORMA_IMAGEN = (7, 7, 3)
TAM_IMAGEN = int(np.prod(FORMA_IMAGEN))
BITS_PELIGRO = 3


class NivelFijo(gym.Wrapper):
    def __init__(self, env, semilla):
        super().__init__(env)
        self.semillaNivel = semilla

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=self.semillaNivel, options=options)


def posicionMeta(env):
    grilla = env.unwrapped.grid
    for i in range(grilla.width):
        for j in range(grilla.height):
            celda = grilla.get(i, j)
            if celda is not None and celda.type == "goal":
                return i, j
    raise ValueError("el nivel no tiene meta")


def distanciaManhattan(a, b):
    return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))


class ShapingManhattan(gym.Wrapper):
    def __init__(self, env, gamma, beta, ceroTerminal=True):
        super().__init__(env)
        self.gamma = gamma
        self.beta = beta
        self.ceroTerminal = ceroTerminal
        self.meta = None
        self.phi = 0.0

    def potencial(self):
        return -float(distanciaManhattan(self.env.unwrapped.agent_pos, self.meta))

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.meta = posicionMeta(self.env)
        self.phi = self.potencial()
        return obs, info

    def step(self, accion):
        obs, recompensa, terminado, truncado, info = self.env.step(accion)
        phiSiguiente = 0.0 if terminado and self.ceroTerminal else self.potencial()
        bono = self.beta * (self.gamma * phiSiguiente - self.phi)
        self.phi = phiSiguiente
        info["recompensaOriginal"] = recompensa
        info["bonoShaping"] = bono
        return obs, recompensa + bono, terminado, truncado, info


def bitsPeligro(imagen):
    centro = FORMA_IMAGEN[0] // 2
    fondo = FORMA_IMAGEN[1] - 1
    celdas = [(centro, fondo - 1), (centro - 1, fondo), (centro + 1, fondo)]
    return np.array([imagen[x, y, 0] == IDX_LAVA for x, y in celdas], dtype=np.uint8)


class ObservacionPeligro(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        assert env.observation_space.shape == FORMA_IMAGEN
        self.observation_space = gym.spaces.Box(0, 255, (TAM_IMAGEN + BITS_PELIGRO,), np.uint8)

    def observation(self, imagen):
        return np.concatenate([imagen.reshape(-1), bitsPeligro(imagen) * 255]).astype(np.uint8)


def separarObservacion(obs):
    imagen = obs[..., :TAM_IMAGEN].reshape(obs.shape[:-1] + FORMA_IMAGEN)
    return imagen, obs[..., TAM_IMAGEN:]


SHAPINGS = {
    "ninguno": lambda env, cfg: env,
    "manhattan": lambda env, cfg: ShapingManhattan(env, cfg.gamma, cfg.beta, ceroTerminal=True),
    "manhattanReal": lambda env, cfg: ShapingManhattan(env, cfg.gamma, cfg.beta, ceroTerminal=False),
}
OBSERVACIONES = {
    "imagen": lambda env, cfg: ImgObsWrapper(env),
    "peligro": lambda env, cfg: ObservacionPeligro(ImgObsWrapper(env)),
}


def registrarShaping(nombre):
    def decorador(fabrica):
        SHAPINGS[nombre] = fabrica
        return fabrica
    return decorador


def registrarObservacion(nombre):
    def decorador(fabrica):
        OBSERVACIONES[nombre] = fabrica
        return fabrica
    return decorador


def etiquetaShaping(shaping, beta):
    return "ninguno" if shaping == "ninguno" else f"{shaping}-b{beta:g}"


def etiquetaCondicion(shaping, beta, observacion):
    etiqueta = etiquetaShaping(shaping, beta)
    return etiqueta if observacion == "imagen" else f"{etiqueta}_{observacion}"
