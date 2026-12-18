
import numpy as np
import pytest
import torch


from appo_propio import vtrace
from ppo_propio import calcularGae


def test_gae_lambda_uno_reproduce_retorno_descontado():
    recompensas = np.array([0.0, 1.0], dtype=np.float32)
    valores = np.zeros(2, dtype=np.float32)
    terminado = np.array([0.0, 1.0], dtype=np.float32)
    ventajas = calcularGae(recompensas, valores, terminado, 20.0, 0.9, 1.0)
    assert ventajas == pytest.approx([0.9, 1.0])


def test_gae_corta_episodios_y_bootstrap_final():
    ventajas = calcularGae(
        np.array([1.0, 0.0], dtype=np.float32),
        np.zeros(2, dtype=np.float32),
        np.array([1.0, 0.0], dtype=np.float32),
        2.0, 0.9, 1.0,
    )
    assert ventajas == pytest.approx([1.0, 1.8])


def test_vtrace_sin_desfase_reproduce_retorno_n_pasos():
    valores = torch.zeros((1, 2))
    vs, ventajas = vtrace(
        torch.ones((1, 2)), valores, torch.tensor([10.0]),
        torch.tensor([[0.0, 1.0]]), torch.tensor([[0.0, 1.0]]),
        0.9, 1.0, 1.0,
    )
    assert torch.allclose(vs, torch.tensor([[0.9, 1.0]]))
    assert torch.allclose(ventajas, vs)


def test_vtrace_pesos_truncados_en_transicion_terminal():
    valores = torch.zeros((1, 1))
    vs, ventajaImpala = vtrace(
        torch.tensor([[0.5]]), valores, torch.tensor([10.0]),
        torch.tensor([[1.0]]), torch.tensor([[1.0]]),
        0.9, 1.0, 1.0,
    )
    assert torch.allclose(vs, torch.tensor([[0.5]]))
    assert torch.allclose(ventajaImpala, torch.tensor([[0.5]]))
