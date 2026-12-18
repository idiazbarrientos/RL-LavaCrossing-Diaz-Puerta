# Proyecto final: Aprendizaje por Refuerzo en LavaCrossing

**Integrantes:** Ignacio Díaz y Benjamín Puerta.

Entrega final con la presentación y el código de DQN, PPO y una variante simplificada de APPO, más las referencias RLlib. Estudiamos el efecto del shaping por potencial Manhattan y de tres indicadores de lava sobre MiniGrid LavaCrossingS9N1.

## Contenido

| Archivo o carpeta | Contenido |
|---|---|
| [presentacion_final.pptx](presentacion_final.pptx) | Presentación final de 12 diapositivas |
| [src/](src/) | Algoritmos propios, referencias RLlib, entorno, evaluación y visor |
| [tests/](tests/) | Pruebas de GAE, V-trace, wrappers, redes y evaluación |
| [demo/](demo/) | Pesos, configuraciones y resultados de tres modelos finales |
| [hiperparametros.json](hiperparametros.json) | Parámetros seleccionados y criterio del peso combinado |
| `requirements*.txt` | Dependencias para código propio, demostración y RLlib |

## Instalación y pruebas

Se usó Python 3.13.3. Las versiones de las dependencias están fijadas en los requisitos. Desde la raíz, en macOS/Linux:

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements_demo.txt pytest
venv/bin/python -m pytest tests -q
```

En Windows, crear el entorno con `py -3 -m venv venv` y sustituir `venv/bin/python` por `venv\Scripts\python.exe`.

## Ver un agente entrenado

```bash
venv/bin/python src/ver_agente.py --pausa-inicial --semilla-entorno 10000
```

El visor carga por defecto el PPO combinado con shaping beta 0,1 y bits, semilla de entrenamiento 0. Al evaluar quita el bono y conserva los bits. La vista completa es para el observador, mientras la red recibe su observación parcial. Espacio inicia o pausa, R repite el mapa, N cambia de semilla y Esc cierra.

Con ese modelo, el ejemplo determinista de semilla de entorno 10000 llega a meta en 31 pasos. El 10001 agota los 324 pasos. Son episodios concretos y no sustituyen la evaluación agregada.

```bash
venv/bin/python src/ver_agente.py --semilla-entorno 10001 --fps 20
venv/bin/python src/ver_agente.py --modo estocastico --semilla-entorno 10000
venv/bin/python src/ver_agente.py --corrida demo/modelo_dqn --semilla-entorno 10000
venv/bin/python src/ver_agente.py --corrida demo/modelo_appo --semilla-entorno 10000
```

DQN y APPO incluidos usan recompensa original, imagen y semilla de entrenamiento 0. Sus condiciones difieren de las del PPO combinado. Cada carpeta conserva `modelo.pt` (pesos), `config.json` (arquitectura y parámetros), `resultado_final.json` (evaluación) y `ORIGEN.txt` (procedencia).

Para ejecutar un episodio sin ventana ni entrenamiento:

```bash
venv/bin/python src/ver_agente.py --sin-ventana --semilla-entorno 10000
```

## Entrenar una implementación propia

```bash
venv/bin/python src/entrenar_propio.py --help
```

Ejemplo de PPO combinado con los parámetros seleccionados:

```bash
venv/bin/python src/entrenar_propio.py --algoritmo ppo_propio --pasos 1000000 --semilla 0 --shaping manhattan --beta 0.1 --observacion peligro --intervalo-eval 25000 --episodios-final 500 --hp lr=0.001 coefEntropia=0.01 nPasos=512 clip=0.2 --salida runs/reproduccion
```

Este último comando inicia un entrenamiento nuevo. Los valores de `hiperparametros.json` no se cargan automáticamente por ese punto de entrada: se pasan con `--hp`; el resto proviene de cada implementación. Las configuraciones completas de los modelos incluidos están en sus `config.json`.

Una corrida guarda configuración, curva de evaluación, resultado final y pesos. La evaluación final usa 500 episodios estocásticos y 500 deterministas, sin shaping. Estocástico muestrea la política de PPO/APPO o usa epsilon-greedy en DQN; determinista elige el máximo.

## Referencias RLlib

Instalar en un entorno separado, ya que usa otras dependencias:

```bash
python3 -m venv venv_rllib
venv_rllib/bin/python -m pip install -r requirements_rllib.txt
venv_rllib/bin/python src/entrenar_rllib.py --help
```

## Mapa del código

- `dqn_propio.py`: buffer replay, exploración epsilon-greedy, red objetivo y pérdida Huber.
- `ppo_propio.py`: recolección, GAE y objetivo recortado.
- `appo_propio.py`: actores, cola y aprendiz con V-trace. Es una variante simplificada de APPO.
- `redes.py` y `comun_propio.py`: CNN, cabezas de política/valor y registro.
- `envolturas.py` y `entornos.py`: entorno, potencial Manhattan y bits.
- `evaluacion.py`, `evaluacion_base.py`, `azar_evaluacion.py`: evaluación y conservación del azar.
- `ver_agente.py`: reproducción visual de los pesos guardados.

Los resultados describen las configuraciones ensayadas y presentan variación entre semillas. Las redes propias y RLlib no son idénticas. El 25% de PPO combinado es una media de cinco entrenamientos; el modelo incluido corresponde a la semilla 0, con 80,2% estocástico y 44,6% determinista. La selección del beta reutilizó evaluación de la fase B y se considera exploratoria.
