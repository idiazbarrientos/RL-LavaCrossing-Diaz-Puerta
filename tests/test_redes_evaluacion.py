
import numpy as np
import pytest
import torch


from comun_propio import RedActorCritico, RedQ
from config import Config, configDesdeArgs, parserComun
from entornos import crearVecEntorno
from evaluacion import combinarFinal, evaluar
from redes import CnnPequena


def vec(observacion, shaping="ninguno", beta=0.0):
    return crearVecEntorno(Config(observacion=observacion, shaping=shaping, beta=beta), shaping=True)


def test_cnn_con_imagen_y_con_bits_de_peligro():
    for observacion, extra in (("imagen", 0), ("peligro", 3)):
        v = vec(observacion)
        cnn = CnnPequena(v.observation_space, 128)
        obs = v.reset()
        salida = cnn(torch.as_tensor(obs))
        assert cnn.features_dim == 128 + extra
        assert salida.shape == (1, 128 + extra)
        if extra:
            assert torch.equal(salida[0, -3:], torch.as_tensor(obs[0, -3:] / 255.0, dtype=torch.float32))
        v.close()


def test_redes_propias_aceptan_bits_de_peligro():
    v = vec("peligro")
    obs = v.reset()
    q = RedQ(v.observation_space, v.action_space.n, 64)
    ac = RedActorCritico(v.observation_space, v.action_space.n, 64)
    assert q(torch.as_tensor(obs).float()).shape == (1, 7)
    logits, valor = ac(torch.as_tensor(obs).float())
    assert logits.shape == (1, 7) and valor.shape == (1,)
    v.close()


def test_dqn_estocastico_es_epsilon_greedy():
    v = vec("imagen")
    obs = np.repeat(v.reset(), 2000, axis=0)
    q = RedQ(v.observation_space, v.action_space.n, 64, epsEval=0.0)
    codiciosa, _ = q.predict(obs, deterministic=True)
    assert np.array_equal(q.predict(obs, deterministic=False)[0], codiciosa)
    q.epsEval = 1.0
    azar, _ = q.predict(obs, deterministic=False)
    assert len(np.unique(azar)) == 7
    q.epsEval = 0.05
    mezcla, _ = q.predict(obs, deterministic=False)
    assert 0.02 < np.mean(mezcla != codiciosa) < 0.08
    v.close()


def test_evaluar_usa_semillas_fijas_y_ambos_modos():
    cfg = Config()
    v = crearVecEntorno(cfg, shaping=False)
    red = RedActorCritico(v.observation_space, v.action_space.n, 64)
    a = evaluar(red, v, 3, cfg.semillaEval, determinista=True)
    b = evaluar(red, v, 3, cfg.semillaEval, determinista=True)
    assert a == pytest.approx(b, nan_ok=True)
    c = evaluar(red, v, 3, cfg.semillaEval, determinista=False)
    assert set(c) == {"tasaExito", "pasosExitoMedio", "recompensaMedia"}
    final = combinarFinal(c, a)
    assert final["diferenciaEstocasticaDeterminista"] == pytest.approx(c["tasaExito"] - a["tasaExito"])
    assert "tasaExitoDeterminista" in final
    v.close()


def test_parser_comun_y_nombres_de_corrida():
    p = parserComun(["ppo_propio"], "ppo_propio")
    cfg = configDesdeArgs(vars(p.parse_args(["--shaping", "manhattan", "--beta", "0.5", "--observacion", "peligro", "--hp", "lr=0.001", "doble=true"])))
    assert cfg.hiperparametros == {"lr": 0.001, "doble": True}
    assert cfg.nombreCorrida() == "ppo_propio_manhattan-b0.5_peligro_MiniGrid-LavaCrossingS9N1-v0_s0"
    with pytest.raises(SystemExit):
        configDesdeArgs(vars(p.parse_args(["--shaping", "manhattan"])))
    sinShaping = configDesdeArgs(vars(p.parse_args(["--beta", "0.5"])))
    assert sinShaping.beta == 0.0


def test_evaluacion_no_cambia_azar_entrenamiento():
    cfg = Config()
    v = crearVecEntorno(cfg, shaping=False)
    red = RedActorCritico(v.observation_space, v.action_space.n, 64)
    torch.manual_seed(42)
    esperado = torch.rand(8)
    torch.manual_seed(42)
    a = evaluar(red, v, 3, cfg.semillaEval, determinista=False)
    assert torch.equal(torch.rand(8), esperado)
    b = evaluar(red, v, 3, cfg.semillaEval, determinista=False)
    assert a == pytest.approx(b, nan_ok=True)
    v.close()
