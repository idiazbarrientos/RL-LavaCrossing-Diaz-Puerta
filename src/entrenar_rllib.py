import csv
import json
import os
import time
from dataclasses import asdict

import gymnasium as gym
import numpy as np
import ray
import torch
from ray.rllib.algorithms.appo import APPOConfig
from ray.rllib.algorithms.appo.torch.default_appo_torch_rl_module import DefaultAPPOTorchRLModule
from ray.rllib.algorithms.dqn import DQNConfig
from ray.rllib.algorithms.dqn.torch.default_dqn_torch_rl_module import DefaultDQNTorchRLModule
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core import Columns
from ray.rllib.core.models.base import ACTOR, CRITIC, ENCODER_OUT
from ray.rllib.core.models.configs import CNNEncoderConfig
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.tune.registry import register_env
from torch import nn

from config import Config, configDesdeArgs, parserComun
from envolturas import BITS_PELIGRO, FORMA_IMAGEN, OBSERVACIONES, SHAPINGS, TAM_IMAGEN, NivelFijo
from evaluacion_base import combinarFinal
from azar_evaluacion import azarEvaluacion

CAMPOS = ["pasos", "episodios", "episodiosExito", "segundos", "tasaExito", "pasosExitoMedio", "recompensaMedia"]
CONFIGS = {"ppo_rllib": PPOConfig, "dqn_rllib": DQNConfig, "appo_rllib": APPOConfig}
MODULOS = {"ppo_rllib": DefaultPPOTorchRLModule, "dqn_rllib": DefaultDQNTorchRLModule, "appo_rllib": DefaultAPPOTorchRLModule}
FILTROS = [(16, 2, 1), (32, 2, 1), (64, 2, 1)]
CLAVES_ENV_RUNNERS = {"num_env_runners", "rollout_fragment_length"}


class ObservacionFlotante(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0.0, 1.0, env.observation_space.shape, np.float32)

    def observation(self, obs):
        return obs.astype(np.float32) / 255.0


def crearEntorno(cfgEnv, conShaping=True):
    cfg = Config(**cfgEnv)
    env = gym.make(cfg.envId)
    if cfg.nivelFijo:
        env = NivelFijo(env, cfg.semillaEval)
    if conShaping:
        env = SHAPINGS[cfg.shaping](env, cfg)
    return ObservacionFlotante(OBSERVACIONES[cfg.observacion](env, cfg))


def configCnn(modelConfig):
    return CNNEncoderConfig(
        input_dims=FORMA_IMAGEN,
        cnn_filter_specifiers=modelConfig["conv_filters"],
        cnn_activation=modelConfig["conv_activation"],
        cnn_kernel_initializer=modelConfig["conv_kernel_initializer"],
        cnn_kernel_initializer_config=modelConfig["conv_kernel_initializer_kwargs"],
        cnn_bias_initializer=modelConfig["conv_bias_initializer"],
        cnn_bias_initializer_config=modelConfig["conv_bias_initializer_kwargs"],
    )


def dimensionCnn():
    defecto = asdict(DefaultModelConfig(conv_filters=FILTROS))
    return int(configCnn(defecto).output_dims[0])


class EncoderPeligro(nn.Module):
    def __init__(self, modelConfig, actorCritico):
        super().__init__()
        self.cnn = configCnn(modelConfig).build(framework="torch")
        self.actorCritico = actorCritico

    def forward(self, batch, **kwargs):
        obs = batch[Columns.OBS]
        imagen = obs[..., :TAM_IMAGEN].reshape((-1,) + FORMA_IMAGEN)
        salida = torch.cat([self.cnn({Columns.OBS: imagen})[ENCODER_OUT], obs[..., TAM_IMAGEN:]], dim=-1)
        if self.actorCritico:
            return {ENCODER_OUT: {ACTOR: salida, CRITIC: salida}}
        return {ENCODER_OUT: salida}


def moduloConPeligro(algoritmo):
    base = MODULOS[algoritmo]

    class ModuloPeligro(base):
        def setup(self):
            super().setup()
            self.encoder = EncoderPeligro(self.model_config, algoritmo != "dqn_rllib")

    ModuloPeligro.__name__ = f"{base.__name__}Peligro"
    return ModuloPeligro


class CallbackExito(RLlibCallback):
    def on_episode_end(self, *, episode, metrics_logger, **kwargs):
        ultimo = episode.get_infos(-1) or {}
        original = ultimo.get("recompensaOriginal")
        exito = (original > 0) if original is not None else (episode.get_return() > 0)
        metrics_logger.log_value("exitos", 1.0 if exito else 0.0, reduce="lifetime_sum")


def elegirAccion(modulo, obs, determinista, epsEval, nAcciones, rng):
    with torch.no_grad():
        salida = modulo.forward_inference({Columns.OBS: torch.as_tensor(obs[None]).float()})
    if Columns.ACTION_DIST_INPUTS not in salida:
        accion = int(salida[Columns.ACTIONS][0])
        if not determinista and rng.random() < epsEval:
            accion = int(rng.integers(nAcciones))
        return accion
    logits = salida[Columns.ACTION_DIST_INPUTS]
    if determinista:
        return int(logits.argmax(dim=-1)[0])
    return int(torch.distributions.Categorical(logits=logits).sample()[0])


@azarEvaluacion
def evaluar(algo, cfg, episodios, determinista):
    modulo = algo.get_module()
    env = crearEntorno(asdict(cfg), conShaping=False)
    rng = np.random.default_rng(cfg.semillaEval)
    exitos, pasosExito, recompensas = [], [], []
    for i in range(episodios):
        obs, _ = env.reset(seed=cfg.semillaEval + i)
        pasos, hecho, r = 0, False, 0.0
        while not hecho:
            accion = elegirAccion(modulo, obs, determinista, cfg.epsEval, env.action_space.n, rng)
            obs, r, terminado, truncado, _ = env.step(accion)
            pasos += 1
            hecho = terminado or truncado
        exito = r > 0
        exitos.append(exito)
        recompensas.append(float(r))
        if exito:
            pasosExito.append(pasos)
    env.close()
    return {
        "tasaExito": float(np.mean(exitos)),
        "pasosExitoMedio": float(np.mean(pasosExito)) if pasosExito else float("nan"),
        "recompensaMedia": float(np.mean(recompensas)),
    }


def construirConfig(cfg, nRunners):
    hp = dict(cfg.hiperparametros)
    deRunners = {k: hp.pop(k) for k in list(hp) if k in CLAVES_ENV_RUNNERS}
    if cfg.algoritmo == "appo_rllib":
        deRunners.setdefault("num_env_runners", nRunners)
    else:
        deRunners["num_env_runners"] = 0
    cfgEnv = asdict(cfg)
    if cfg.observacion == "peligro":
        modelo = DefaultModelConfig(conv_filters=FILTROS, fcnet_hiddens=[dimensionCnn() + BITS_PELIGRO], head_fcnet_hiddens=[cfg.featuresDim])
    else:
        modelo = DefaultModelConfig(conv_filters=FILTROS, head_fcnet_hiddens=[cfg.featuresDim])
    config = (
        CONFIGS[cfg.algoritmo]()
        .environment("lavacrossing", env_config=cfgEnv)
        .framework("torch")
        .debugging(seed=cfg.semilla)
        .callbacks(CallbackExito)
        .env_runners(**deRunners)
        .training(gamma=cfg.gamma, **hp)
    )
    if cfg.observacion == "peligro":
        config = config.rl_module(rl_module_spec=RLModuleSpec(module_class=moduloConPeligro(cfg.algoritmo), model_config=modelo))
    else:
        config = config.rl_module(model_config=modelo)
    return config


def entrenar(cfg, nRunners):
    carpeta = os.path.join(cfg.dirSalida, cfg.nombreCorrida())
    os.makedirs(carpeta, exist_ok=True)
    cfg.guardar(os.path.join(carpeta, "config.json"))

    ray.init(ignore_reinit_error=True, include_dashboard=False, logging_level="ERROR")
    register_env("lavacrossing", lambda c: crearEntorno(c, conShaping=True))
    algo = construirConfig(cfg, nRunners).build_algo()

    rutaCsv = os.path.join(carpeta, "curva_eval.csv")
    with open(rutaCsv, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, CAMPOS).writeheader()

    inicio = time.time()
    pasos, episodios, exitos = 0, 0, 0
    proximo = cfg.intervaloEval
    while pasos < cfg.pasosTotales:
        resultado = algo.train()
        er = resultado["env_runners"]
        pasos = int(er.get("num_env_steps_sampled_lifetime", pasos))
        episodios = int(er.get("num_episodes_lifetime", episodios))
        exitos = int(er.get("exitos", exitos))
        if pasos >= proximo:
            r = evaluar(algo, cfg, cfg.episodiosEval, determinista=False)
            fila = {"pasos": pasos, "episodios": episodios, "episodiosExito": exitos, "segundos": round(time.time() - inicio, 2), **r}
            with open(rutaCsv, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, CAMPOS).writerow(fila)
            while proximo <= pasos:
                proximo += cfg.intervaloEval
    segundos = time.time() - inicio

    final = combinarFinal(
        evaluar(algo, cfg, cfg.episodiosFinal, determinista=False),
        evaluar(algo, cfg, cfg.episodiosFinal, determinista=True),
    )
    final["episodiosEntrenamiento"] = episodios
    final["episodiosExitoEntrenamiento"] = exitos
    final["segundos"] = round(segundos, 2)
    final["pasosPorSegundo"] = round(pasos / segundos, 1)
    final["pasosReales"] = pasos
    with open(os.path.join(carpeta, "resultado_final.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)
    algo.save(os.path.abspath(os.path.join(carpeta, "checkpoint")))
    algo.stop()
    ray.shutdown()
    return final


def main():
    p = parserComun(CONFIGS, "ppo_rllib")
    p.add_argument("--runners", dest="nRunners", type=int, default=2)
    args = vars(p.parse_args())
    nRunners = args.pop("nRunners")
    print(entrenar(configDesdeArgs(args), nRunners))


if __name__ == "__main__":
    main()
