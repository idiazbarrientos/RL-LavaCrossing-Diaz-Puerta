import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from envolturas import OBSERVACIONES, SHAPINGS, NivelFijo, registrarObservacion, registrarShaping


def crearEntornoBase(cfg):
    env = gym.make(cfg.envId)
    if cfg.nivelFijo:
        env = NivelFijo(env, cfg.semillaEval)
    return env


def crearVecEntorno(cfg, shaping, rutaMonitor=None):
    def fabrica():
        env = crearEntornoBase(cfg)
        if rutaMonitor is not None:
            env = Monitor(env, rutaMonitor)
        if shaping:
            env = SHAPINGS[cfg.shaping](env, cfg)
        return OBSERVACIONES[cfg.observacion](env, cfg)

    vec = DummyVecEnv([fabrica])
    if cfg.framesApilados > 1:
        vec = VecFrameStack(vec, cfg.framesApilados)
    return vec
