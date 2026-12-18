def combinarFinal(estocastica, determinista):
    final = dict(estocastica)
    for clave, valor in determinista.items():
        final[clave + "Determinista"] = valor
    final["diferenciaEstocasticaDeterminista"] = estocastica["tasaExito"] - determinista["tasaExito"]
    return final
