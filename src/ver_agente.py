"""Reproduce pesos propios en LavaCrossing, sin entrenar y sin shaping de evaluación."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from comun_propio import RedActorCritico, RedQ
from config import Config
from envolturas import OBSERVACIONES

RAIZ = Path(__file__).resolve().parents[1]
NOMBRE_PPO = 'ppo_propio_manhattan-b0.1_peligro_MiniGrid-LavaCrossingS9N1-v0_s0'
ACCIONES = ['girar izquierda', 'girar derecha', 'avanzar', 'recoger', 'soltar', 'activar', 'done']


def corridaDefecto():
    candidatos = [RAIZ / 'demo/modelo_ppo', RAIZ / 'runs/faseB' / NOMBRE_PPO]
    return next((p for p in candidatos if (p / 'modelo.pt').is_file()), candidatos[-1])


def cargar(corrida):
    cfg = Config(**json.loads((corrida / 'config.json').read_text()))
    if cfg.algoritmo not in ('dqn_propio', 'ppo_propio', 'appo_propio'):
        raise ValueError('Este visor carga las redes propias, no checkpoints de RLlib.')
    if cfg.framesApilados != 1:
        raise ValueError('Este visor corresponde a las campañas de una observación sin historial.')
    env = gym.make(cfg.envId, render_mode='rgb_array', highlight=True)
    env = OBSERVACIONES[cfg.observacion](env, cfg)
    # Deliberadamente no se aplica SHAPINGS: el éxito usa la recompensa original.
    red = (RedQ(env.observation_space, env.action_space.n, cfg.featuresDim, cfg.epsEval)
           if cfg.algoritmo == 'dqn_propio'
           else RedActorCritico(env.observation_space, env.action_space.n, cfg.featuresDim))
    red.load_state_dict(torch.load(corrida / 'modelo.pt', map_location='cpu', weights_only=True))
    red.eval()
    return cfg, env, red


def fuente(tamano):
    ruta = Path('/System/Library/Fonts/Supplemental/Arial.ttf')
    return ImageFont.truetype(str(ruta), tamano) if ruta.exists() else ImageFont.load_default(size=tamano)


def cuadro(env, cfg, semilla, modo, paso, accion, fin, recompensa, mapa):
    lienzo = Image.new('RGB', (980, 620), '#14263D')
    d = ImageDraw.Draw(lienzo)
    d.text((24, 16), f'{cfg.algoritmo} entrenado | {modo} | semilla de mapa {semilla}', font=fuente(24), fill='white')
    d.text((24, 94), f'Paso {paso}/324   Accion: {accion}   Recompensa original: {recompensa:.4f}', font=fuente(19), fill='#CEDCE7')
    completo = Image.fromarray(env.render()).resize((414, 414), Image.Resampling.NEAREST)
    local = Image.fromarray(env.unwrapped.get_pov_render(32)).resize((414, 414), Image.Resampling.NEAREST)
    lienzo.paste(completo, (24, 126))
    lienzo.paste(local, (518, 126))
    d.text((24, 57), 'Mapa completo', font=fuente(18), fill='#30B9B0')
    d.text((518, 57), 'Vista local', font=fuente(18), fill='#30B9B0')
    color = '#30B9B0' if fin == 'meta' else '#F3AA76' if fin != 'en curso' else 'white'
    d.text((24, 552), f'Estado: {fin.upper()}   |   mapa {mapa}', font=fuente(21), fill=color)
    d.text((24, 590), 'Espacio: pausa   R: repetir   N: siguiente mapa   Esc: cerrar', font=fuente(18), fill='#CEDCE7')
    return lienzo


def reproducir(corrida, semilla, modo='determinista', semillaAcciones=271828, fps=8, ventana=False, salida=None, pausaInicial=False):
    cfg, env, red = cargar(corrida)
    torch.manual_seed(semillaAcciones)
    obs, _ = env.reset(seed=semilla)
    mapa = hashlib.sha256(env.unwrapped.grid.encode().tobytes()).hexdigest()[:16]
    pasos = []
    fin, pausa = 'en curso', pausaInicial
    frames = [cuadro(env, cfg, semilla, modo, 0, 'inicio', fin, 0, mapa)]
    pygame = None
    if ventana:
        import pygame
        pygame.init()
        pantalla = pygame.display.set_mode(frames[0].size)
        pygame.display.set_caption('LavaCrossing - modelo entrenado (sin entrenar)')
    siguiente = None
    try:
        while True:
            if ventana:
                for e in pygame.event.get():
                    if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                        siguiente = 'cerrar'
                    elif e.type == pygame.KEYDOWN:
                        if e.key == pygame.K_SPACE:
                            pausa = not pausa
                        elif e.key == pygame.K_r:
                            siguiente = semilla
                        elif e.key == pygame.K_n:
                            siguiente = semilla + 1
                if siguiente is not None:
                    break
            if fin == 'en curso' and not pausa:
                accion, _ = red.predict(obs[None], deterministic=modo == 'determinista')
                a = int(accion[0])
                antes = list(map(int, env.unwrapped.agent_pos))
                obs, r, terminado, truncado, _ = env.step(a)
                if terminado or truncado:
                    fin = 'meta' if r > 0 else 'tiempo' if truncado else 'lava'
                pasos.append({'paso': len(pasos) + 1, 'accion': a, 'nombre_accion': ACCIONES[a],
                              'posicion_antes': antes, 'posicion_despues': list(map(int, env.unwrapped.agent_pos)),
                              'direccion': int(env.unwrapped.agent_dir), 'recompensa_original': float(r), 'fin': fin})
                frames.append(cuadro(env, cfg, semilla, modo, len(pasos), ACCIONES[a], fin, r, mapa))
            if ventana:
                pantalla.blit(pygame.image.fromstring(frames[-1].tobytes(), frames[-1].size, 'RGB'), (0, 0))
                pygame.display.flip()
                # Mantiene visible el estado final hasta R, N o Esc.
                time.sleep(1 / fps)
            elif fin != 'en curso':
                break
        resultado = {'algoritmo': cfg.algoritmo, 'semilla_entrenamiento': cfg.semilla,
                     'semilla_entorno': semilla, 'semilla_acciones': semillaAcciones, 'modo': modo,
                     'mapa_id': mapa, 'pasos': len(pasos), 'fin': fin, 'exito': fin == 'meta',
                     'episodio_completo': fin != 'en curso',
                     'modelo_sha256': hashlib.sha256((corrida / 'modelo.pt').read_bytes()).hexdigest(),
                     'observacion': cfg.observacion, 'shaping_evaluacion': False}
        if salida is not None:
            salida.mkdir(parents=True, exist_ok=True)
            nombre = f'{cfg.algoritmo}_{modo}_mapa{semilla}'
            (salida / f'{nombre}.json').write_text(json.dumps({**resultado, 'trayectoria': pasos}, ensure_ascii=False, indent=2)+'\n')
            frames[0].save(salida / f'{nombre}.gif', save_all=True, append_images=frames[1:],
                           duration=[int(1000 / fps)] * (len(frames)-1) + [2000], loop=0)
            frames[-1].save(salida / f'{nombre}_final.png')
        print(json.dumps(resultado, ensure_ascii=False), flush=True)
        return resultado, siguiente
    finally:
        env.close()
        if pygame is not None:
            pygame.quit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corrida', type=Path, default=corridaDefecto())
    p.add_argument('--semilla-entorno', type=int, default=10000)
    p.add_argument('--modo', choices=['determinista', 'estocastico'], default='determinista')
    p.add_argument('--semilla-acciones', type=int, default=271828)
    p.add_argument('--fps', type=int, default=8)
    p.add_argument('--pausa-inicial', action='store_true', help='Abre la ventana detenida; Espacio inicia el episodio.')
    p.add_argument('--sin-ventana', action='store_true', help='Evalúa un episodio y opcionalmente guarda GIF y trayectoria.')
    p.add_argument('--salida', type=Path, help='Carpeta para guardar GIF, estado final y trayectoria, sin tocar resultados originales.')
    a = p.parse_args()
    if not 1 <= a.fps <= 60:
        p.error('--fps debe estar entre 1 y 60')
    if not (a.corrida / 'modelo.pt').is_file():
        p.error(f'No se encuentran los pesos: {a.corrida / "modelo.pt"}')
    torch.set_num_threads(1)
    semilla = a.semilla_entorno
    while True:
        _, siguiente = reproducir(a.corrida, semilla, a.modo, a.semilla_acciones, a.fps,
                                  not a.sin_ventana, a.salida, a.pausa_inicial)
        if siguiente is None or siguiente == 'cerrar':
            break
        semilla = siguiente


if __name__ == '__main__':
    main()
