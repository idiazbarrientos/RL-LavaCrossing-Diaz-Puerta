
import gymnasium as gym
import numpy as np
import pytest


from envolturas import (
    BITS_PELIGRO,
    IDX_LAVA,
    OBSERVACIONES,
    SHAPINGS,
    TAM_IMAGEN,
    ObservacionPeligro,
    ShapingManhattan,
    bitsPeligro,
    distanciaManhattan,
    etiquetaCondicion,
    posicionMeta,
    separarObservacion,
)
from minigrid.wrappers import ImgObsWrapper

ENV_ID = "MiniGrid-LavaCrossingS9N1-v0"
IZQUIERDA, DERECHA, AVANZAR = 0, 1, 2


class CfgFalsa:
    gamma = 0.97
    beta = 0.5


def caminoMasCorto(env):
    u = env.unwrapped
    inicio, meta = tuple(u.agent_pos), posicionMeta(env)
    previo = {inicio: None}
    cola = [inicio]
    while cola:
        actual = cola.pop(0)
        if actual == meta:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sig = (actual[0] + dx, actual[1] + dy)
            celda = u.grid.get(*sig)
            if sig in previo or (celda is not None and celda.type in ("wall", "lava")):
                continue
            previo[sig] = actual
            cola.append(sig)
    camino = [meta]
    while previo[camino[-1]] is not None:
        camino.append(previo[camino[-1]])
    return camino[::-1]


def accionesHacia(env, destino):
    u = env.unwrapped
    acciones = []
    direccion = int(u.agent_dir)
    dx, dy = destino[0] - u.agent_pos[0], destino[1] - u.agent_pos[1]
    objetivo = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}[(dx, dy)]
    while direccion != objetivo:
        acciones.append(DERECHA)
        direccion = (direccion + 1) % 4
    return acciones + [AVANZAR]


def test_potencial_crece_al_acercarse_a_la_meta():
    env = ShapingManhattan(gym.make(ENV_ID), gamma=0.99, beta=1.0)
    env.reset(seed=3)
    meta = posicionMeta(env)
    for celda in caminoMasCorto(env):
        env.unwrapped.agent_pos = np.array(celda)
        assert env.potencial() == -distanciaManhattan(celda, meta)
    env.unwrapped.agent_pos = np.array(meta)
    assert env.potencial() == 0.0


def test_suma_descontada_de_bonos_telescopica_y_potencial_terminal_cero():
    gamma, beta = 0.99, 0.5
    env = ShapingManhattan(gym.make(ENV_ID), gamma=gamma, beta=beta)
    env.reset(seed=5)
    phiInicial = env.potencial()
    suma, descuento, terminado, recompensa = 0.0, 1.0, False, 0.0
    for celda in caminoMasCorto(env)[1:]:
        for accion in accionesHacia(env, celda):
            _, recompensa, terminado, truncado, info = env.step(accion)
            suma += descuento * info["bonoShaping"]
            descuento *= gamma
            assert recompensa == pytest.approx(info["recompensaOriginal"] + info["bonoShaping"])
    assert terminado
    assert info["recompensaOriginal"] > 0
    assert env.phi == 0.0
    assert suma == pytest.approx(-beta * phiInicial)


def test_pisar_lava_tiene_potencial_terminal_cero():
    env = ShapingManhattan(gym.make(ENV_ID), gamma=0.99, beta=1.0)
    env.reset(seed=0)
    u = env.unwrapped
    lavas = [(i, j) for i in range(u.width) for j in range(u.height) if u.grid.get(i, j) is not None and u.grid.get(i, j).type == "lava"]
    lava = next(l for l in lavas if u.grid.get(l[0] - 1, l[1]) is None and (l[0] - 1, l[1]) != posicionMeta(env))
    u.agent_pos = np.array((lava[0] - 1, lava[1]))
    u.agent_dir = 0
    env.phi = env.potencial()
    phiAntes = env.phi
    _, recompensa, terminado, _, info = env.step(AVANZAR)
    assert terminado and info["recompensaOriginal"] == 0
    assert info["bonoShaping"] == pytest.approx(-1.0 * phiAntes)


def test_variante_real_usa_el_potencial_de_la_lava():
    env = SHAPINGS["manhattanReal"](gym.make(ENV_ID), CfgFalsa)
    env.reset(seed=0)
    u = env.unwrapped
    lavas = [(i, j) for i in range(u.width) for j in range(u.height) if u.grid.get(i, j) is not None and u.grid.get(i, j).type == "lava"]
    lava = next(l for l in lavas if u.grid.get(l[0] - 1, l[1]) is None and (l[0] - 1, l[1]) != posicionMeta(env))
    u.agent_pos = np.array((lava[0] - 1, lava[1]))
    u.agent_dir = 0
    env.phi = env.potencial()
    phiAntes = env.phi
    _, _, terminado, _, info = env.step(AVANZAR)
    phiLava = -distanciaManhattan(lava, posicionMeta(env))
    assert terminado
    assert info["bonoShaping"] == pytest.approx(CfgFalsa.beta * (CfgFalsa.gamma * phiLava - phiAntes))
    assert info["bonoShaping"] < 1.0


def test_la_recompensa_original_no_se_altera_sin_shaping():
    rng = np.random.default_rng(0)
    base = gym.make(ENV_ID)
    conShaping = SHAPINGS["ninguno"](gym.make(ENV_ID), CfgFalsa)
    base.reset(seed=7)
    conShaping.reset(seed=7)
    for _ in range(200):
        a = int(rng.integers(3))
        r1 = base.step(a)
        r2 = conShaping.step(a)
        assert r1[1] == r2[1]
        if r1[2] or r1[3]:
            break


def test_gamma_y_beta_del_shaping_vienen_de_la_config():
    env = SHAPINGS["manhattan"](gym.make(ENV_ID), CfgFalsa)
    assert env.gamma == CfgFalsa.gamma
    assert env.beta == CfgFalsa.beta


def test_monitor_registra_la_recompensa_original():
    from config import Config
    from entornos import crearVecEntorno

    cfg = Config(shaping="manhattan", beta=1.0, gamma=0.99)
    vec = crearVecEntorno(cfg, shaping=True, rutaMonitor=None)
    from stable_baselines3.common.monitor import Monitor

    def fabrica():
        return OBSERVACIONES["imagen"](SHAPINGS["manhattan"](Monitor(gym.make(ENV_ID)), cfg), cfg)

    env = fabrica()
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    total = 0.0
    while True:
        _, r, terminado, truncado, info = env.step(int(rng.integers(3)))
        total += info["recompensaOriginal"]
        if terminado or truncado:
            break
    assert info["episode"]["r"] == pytest.approx(total)
    vec.close()


def verdadPeligro(env):
    u = env.unwrapped
    pos = np.array(u.agent_pos)
    celdas = [pos + u.dir_vec, pos - u.right_vec, pos + u.right_vec]
    bits = []
    for x, y in celdas:
        celda = u.grid.get(int(x), int(y))
        bits.append(int(celda is not None and celda.type == "lava"))
    return np.array(bits)


def test_bits_de_peligro_coinciden_con_el_estado_interno():
    env = ImgObsWrapper(gym.make(ENV_ID))
    rng = np.random.default_rng(0)
    vistos = np.zeros(BITS_PELIGRO)
    for episodio in range(40):
        obs, _ = env.reset(seed=episodio)
        for _ in range(60):
            assert np.array_equal(bitsPeligro(obs), verdadPeligro(env))
            vistos += bitsPeligro(obs)
            obs, _, terminado, truncado, _ = env.step(int(rng.choice([0, 1, 2], p=[0.25, 0.25, 0.5])))
            if terminado or truncado:
                break
    assert (vistos > 0).all()


def test_observacion_peligro_forma_y_separacion():
    env = ObservacionPeligro(ImgObsWrapper(gym.make(ENV_ID)))
    obs, _ = env.reset(seed=2)
    assert obs.shape == (TAM_IMAGEN + BITS_PELIGRO,) and obs.dtype == np.uint8
    assert env.observation_space.contains(obs)
    imagen, bits = separarObservacion(obs)
    assert imagen.shape == (7, 7, 3)
    assert set(np.unique(bits)) <= {0, 255}
    assert np.array_equal(bits // 255, bitsPeligro(imagen))
    lote = np.stack([obs, obs])
    imagenes, bitsLote = separarObservacion(lote)
    assert imagenes.shape == (2, 7, 7, 3) and bitsLote.shape == (2, 3)


def test_etiquetas_de_condicion_distinguen_beta_y_observacion():
    assert etiquetaCondicion("ninguno", 0.0, "imagen") == "ninguno"
    assert etiquetaCondicion("manhattan", 0.1, "imagen") == "manhattan-b0.1"
    assert etiquetaCondicion("manhattan", 1.0, "peligro") == "manhattan-b1_peligro"
    assert etiquetaCondicion("ninguno", 0.0, "peligro") == "ninguno_peligro"
