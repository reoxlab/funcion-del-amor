"""Pruebas del modelo de «funcion-del-amor».

Verifican las cifras que salen en pantalla contra resultados
analíticos y contra una rejilla densa independiente del optimizador.
"""

import math

import numpy as np
import pytest

from modelo import (C, brecha, brecha_minima, curva_f, curva_g,
                    distancia_euclidiana_minima, hay_interseccion,
                    minimo_de_f)


def test_minimo_de_f_es_2_en_x_1():
    """El mínimo numérico de x + 1/x coincide con el analítico (1, 2)."""
    x, v = minimo_de_f()
    assert x == pytest.approx(1.0, abs=1e-6)
    assert v == pytest.approx(2.0, abs=1e-9)


def test_brecha_minima_en_phi():
    """La brecha mínima ocurre en phi y vale sqrt(5) - ln(phi) - c."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    x, v = brecha_minima()
    assert x == pytest.approx(phi, abs=1e-6)
    # En phi: f(phi) = phi + 1/phi = sqrt(5).
    assert v == pytest.approx(math.sqrt(5.0) - math.log(phi) - C, abs=1e-9)
    assert v == pytest.approx(0.0048561524, abs=1e-9)


def test_no_hay_interseccion():
    """Con c = 1,75 las curvas no se tocan: brecha siempre positiva."""
    assert hay_interseccion() is False
    xs = np.concatenate([np.linspace(0.01, 5.0, 20001),
                         np.linspace(5.0, 200.0, 5001)])
    assert np.all(brecha(xs) > 0.0)


def test_distancia_euclidiana_contra_rejilla():
    """La distancia euclidiana óptima no supera la de una rejilla densa.

    Rejilla fina alrededor del acercamiento (x en [1,4, 1,85]) como
    comprobación independiente del optimizador de Nelder-Mead.
    """
    dist, a, b = distancia_euclidiana_minima()
    assert dist == pytest.approx(0.0041313134, abs=1e-7)
    assert dist < brecha_minima()[1]  # perpendicular < vertical
    xs = np.linspace(1.4, 1.85, 1801)
    pf = np.column_stack([xs, curva_f(xs)])
    pg = np.column_stack([xs, curva_g(xs)])
    # Mínimo de la rejilla por bloques para no agotar memoria.
    mejor = math.inf
    for i in range(0, len(xs), 300):
        d = np.linalg.norm(pf[i:i + 300, None, :] - pg[None, :, :], axis=2)
        mejor = min(mejor, float(d.min()))
    assert dist <= mejor + 1e-12
    assert mejor - dist < 2e-5  # la rejilla casi alcanza el óptimo
    assert a == pytest.approx(1.61706, abs=1e-4)
    assert b == pytest.approx(1.61923, abs=1e-4)


def test_tangentes_paralelas_en_el_optimo():
    """En el óptimo euclidiano las pendientes casi coinciden.

    f'(a) = 1 - 1/a^2 y g'(b) = 1/b; el segmento más corto es
    perpendicular a ambas, así que las tangentes son paralelas.
    """
    _, a, b = distancia_euclidiana_minima()
    assert (1.0 - 1.0 / a ** 2) == pytest.approx(1.0 / b, abs=1e-3)
