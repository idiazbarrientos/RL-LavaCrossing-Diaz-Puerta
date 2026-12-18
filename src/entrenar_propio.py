from appo_propio import entrenarAppo
from config import configDesdeArgs, parserComun
from dqn_propio import entrenarDqn
from ppo_propio import entrenarPpo

ALGORITMOS = {"dqn_propio": entrenarDqn, "ppo_propio": entrenarPpo, "appo_propio": entrenarAppo}


def main():
    cfg = configDesdeArgs(vars(parserComun(ALGORITMOS, "ppo_propio").parse_args()))
    print(ALGORITMOS[cfg.algoritmo](cfg))


if __name__ == "__main__":
    main()
