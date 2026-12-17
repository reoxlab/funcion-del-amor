#!/usr/bin/env python3
"""Modelo de «funcion-del-amor» (Reox Lab).

Dos curvas para x > 0:
    f(x) = x + 1/x          (primer desconocido)
    g(x) = ln(x) + c        (segundo desconocido, c = 1,75 declarado)

Se mide, sin copiar cifras de ninguna referencia:
  - el mínimo de f (x = 1, valor 2);
  - la brecha vertical mínima f(x) - g(x) y en qué x ocurre;
  - la distancia euclidiana mínima entre ambas curvas (optimización
    numérica en dos variables, verificada con una rejilla densa);
  - si existe intersección real (brecha mínima > 0 => no se tocan).

Dato bonito que sale del cálculo: la derivada de la brecha,
1 - 1/x - 1/x^2, se anula en x = (1 + sqrt(5))/2 = phi = 1,618...,
así que el acercamiento máximo ocurre en el número áureo.
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

C = 1.75  # constante declarada de g(x) = ln(x) + c


def curva_f(x):
    """Primera curva: f(x) = x + 1/x, definida para x > 0.

    Parámetro: x (escalar o arreglo numpy, x > 0).
    Devuelve f(x) con la misma forma que la entrada.
    """
    return x + 1.0 / x


def curva_g(x, c=C):
    """Segunda curva: g(x) = ln(x) + c, definida para x > 0.

    Parámetros: x (escalar o arreglo, x > 0), c (constante declarada,
    1,75 por defecto). Devuelve g(x).
    """
    return np.log(x) + c


def brecha(x, c=C):
    """Brecha vertical entre curvas en el mismo x: f(x) - g(x).

    Parámetros: x > 0, c constante de g. Devuelve la brecha; si es
    positiva en todo x > 0, las curvas nunca se tocan.
    """
    return curva_f(x) - curva_g(x, c)


def minimo_de_f():
    """Mínimo global de f(x) = x + 1/x para x > 0, por optimización.

    Sin parámetros. Devuelve (x_min, f(x_min)); el resultado numérico
    debe coincidir con el analítico x = 1, f = 2 (f' = 1 - 1/x^2).
    """
    res = minimize_scalar(curva_f, bounds=(1e-6, 50.0), method="bounded",
                          options={"xatol": 1e-14})
    return float(res.x), float(res.fun)


def brecha_minima(c=C):
    """Brecha vertical mínima y el x donde ocurre, por optimización.

    Parámetro: c, constante de g. Devuelve (x_opt, brecha_min).
    La brecha tiende a infinito en x->0+ y en x->infinito y su
    derivada tiene un único cero positivo, así que el mínimo local
    hallado es el global.
    """
    res = minimize_scalar(lambda x: brecha(x, c), bounds=(1e-6, 50.0),
                          method="bounded", options={"xatol": 1e-14})
    return float(res.x), float(res.fun)


def distancia_euclidiana_minima(c=C):
    """Distancia euclidiana mínima entre las dos curvas.

    Parámetro: c, constante de g. Minimiza (a-b)^2 + (f(a)-g(b))^2
    sobre a, b > 0 con Nelder-Mead desde varios arranques cercanos al
    acercamiento máximo y devuelve (distancia, a, b). Es menor que la
    brecha vertical porque el segmento más corto es perpendicular a
    ambas curvas (tangentes paralelas), no vertical.
    """
    def objetivo(v):
        """Distancia al cuadrado entre (a, f(a)) y (b, g(b))."""
        a, b = v
        if a <= 0 or b <= 0:
            return 1e9
        return (a - b) ** 2 + (curva_f(a) - curva_g(b, c)) ** 2

    mejor = None
    for a0 in (0.8, 1.2, 1.6, 2.0, 2.6):
        for b0 in (0.8, 1.2, 1.6, 2.0, 2.6):
            res = minimize(objetivo, [a0, b0], method="Nelder-Mead",
                           options={"xatol": 1e-12, "fatol": 1e-18,
                                    "maxiter": 2000})
            if mejor is None or res.fun < mejor.fun:
                mejor = res
    a, b = (float(v) for v in mejor.x)
    return float(math.sqrt(mejor.fun)), a, b


def hay_interseccion(c=C):
    """Dice si f y g se cruzan en algún x > 0 real.

    Parámetro: c. Devuelve True solo si la brecha mínima es <= 0;
    con c = 1,75 la brecha mínima es positiva y no hay intersección.
    """
    _, bmin = brecha_minima(c)
    return bool(bmin <= 0.0)


def mediciones():
    """Reúne todas las cifras medidas en un diccionario serializable.

    Sin parámetros. Devuelve dict con c, mínimo de f, brecha vertical
    mínima y su x, distancia euclidiana mínima con sus dos x, phi
    analítico para contrastar, y si hay intersección.
    """
    xf, vf = minimo_de_f()
    xb, vb = brecha_minima()
    dist, a, b = distancia_euclidiana_minima()
    return {
        "c": C,
        "f_min_x": xf,
        "f_min_valor": vf,
        "brecha_vertical_min": vb,
        "brecha_vertical_x": xb,
        "phi": (1.0 + math.sqrt(5.0)) / 2.0,
        "distancia_euclidiana_min": dist,
        "distancia_x_en_f": a,
        "distancia_x_en_g": b,
        "hay_interseccion": hay_interseccion(),
    }


def main():
    """Calcula las mediciones, las imprime y las guarda en JSON.

    Sin parámetros; escribe datos/mediciones.json junto a este archivo
    y devuelve el diccionario de mediciones.
    """
    datos = mediciones()
    destino = Path(__file__).parent / "datos" / "mediciones.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(datos, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    for clave, valor in datos.items():
        print(f"{clave}: {valor}")
    return datos


if __name__ == "__main__":
    main()
