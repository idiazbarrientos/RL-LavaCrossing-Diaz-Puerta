import functools
import random

import numpy as np
import torch


def azarEvaluacion(funcion):
    @functools.wraps(funcion)
    def ejecutar(*args, **kwargs):
        estadoPython = random.getstate()
        estadoNumpy = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                random.seed(271828)
                np.random.seed(271828)
                torch.manual_seed(271828)
                return funcion(*args, **kwargs)
        finally:
            random.setstate(estadoPython)
            np.random.set_state(estadoNumpy)

    return ejecutar
