#!/usr/bin/env python3
"""Render del vídeo «funcion-del-amor» (Reox Lab, 45,0 s, 1080x1920).

Esqueleto maestro §2.3: gancho con promesa (0-3 s), referencia
(3-10 s), acercamiento (10-20 s), núcleo técnico con fragmento de
código fijo (20-24 s), bucle abierto antes del acercamiento máximo
(24-27 s), contraste con zoom extremo al punto de máxima cercanía
(27-36 s), veredicto (36-42 s) y tarjeta de suscripción (42-45 s).
Logo v2 en cabecera, pastilla «Simulado con Python», español, una
cifra por plano. Etiquetas «desconocido» -> «amante» -> «desconocido».

Música: tema propio CC0 de Reox Lab; variante por hash MD5 del slug
módulo 3 sobre [épica, ambiente, pulso]: «funcion-del-amor» da 1,
así que suena la variante ambiente (master en ~/musica-reoxlab/).
"""

import argparse
import hashlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modelo import C, brecha, curva_f, curva_g, mediciones

W, H, FPS, DUR = 1080, 1920, 30, 45.0
CARBON = (19, 19, 21)
VINO = (128, 0, 30)
DORADO = (204, 167, 87)
CREMA = (245, 238, 225)
GRIS = (170, 165, 155)
ROSA = (232, 116, 133)
PHI = (1.0 + math.sqrt(5.0)) / 2.0
MED = mediciones()
PLOT = (40, 250, 1040, 1450)  # rectángulo de la simulación (x0,y0,x1,y1)
AQUI = Path(__file__).parent


def fuente(tam, peso="Bold", mono=False):
    """Carga una fuente Montserrat (o monoespaciada) del tamaño dado.

    Parámetros: tam (px), peso (nombre de variación de la variable
    Montserrat), mono (True para el fragmento de código). Devuelve un
    ImageFont; si Montserrat no está, cae a DejaVu Sans.
    """
    if mono:
        for ruta in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                     "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf"):
            if Path(ruta).exists():
                return ImageFont.truetype(ruta, tam)
    for ruta in (str(Path.home() / ".fonts" / "Montserrat-Variable.ttf"),
                 "/usr/share/fonts/truetype/montserrat/Montserrat-Bold.ttf"):
        if Path(ruta).exists():
            f = ImageFont.truetype(ruta, tam)
            try:
                f.set_variation_by_name(peso)
            except Exception:
                pass
            return f
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", tam)


def logo_redondo(tam):
    """Logo v2 recortado en círculo y escalado a tam x tam px.

    Parámetro: tam (lado en px). Devuelve imagen RGBA con fondo
    transparente fuera del círculo, lista para pegar en cabecera o
    tarjeta final.
    """
    img = Image.open(AQUI / "assets" / "logo-v2.png").convert("RGB")
    img = img.resize((tam, tam), Image.LANCZOS)
    mascara = Image.new("L", (tam, tam), 0)
    ImageDraw.Draw(mascara).ellipse((0, 0, tam - 1, tam - 1), fill=255)
    salida = Image.new("RGBA", (tam, tam), (0, 0, 0, 0))
    salida.paste(img, (0, 0), mascara)
    return salida


LOGO_CAB = logo_redondo(108)
LOGO_TARJETA = logo_redondo(430)


def suave(u):
    """Suaviza una interpolación con smoothstep en [0, 1].

    Parámetro: u (fracción entre fotogramas clave). Devuelve
    u*u*(3-2u) recortado a [0, 1], para cámaras sin tirones.
    """
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def interpolar_claves(t, claves, logaritmica=False):
    """Interpola un valor entre fotogramas clave (tiempo, valor).

    Parámetros: t (s), claves (lista ordenada de pares), logaritmica
    (True para escalar la cámara en logaritmo, zoom uniforme).
    Devuelve el valor interpolado con smoothstep; fuera del rango,
    el valor del extremo.
    """
    if t <= claves[0][0]:
        return claves[0][1]
    if t >= claves[-1][0]:
        return claves[-1][1]
    for (t0, v0), (t1, v1) in zip(claves, claves[1:]):
        if t0 <= t <= t1:
            u = suave((t - t0) / (t1 - t0))
            if logaritmica:
                return math.exp(math.log(v0) + u * (math.log(v1) - math.log(v0)))
            return v0 + u * (v1 - v0)
    return claves[-1][1]


def punta_x(t):
    """Posición x de las puntas de ambas curvas en el instante t.

    Parámetro: t (s, 0-42). Devuelve x de la punta: avanza, se detiene
    en phi durante el acercamiento máximo (30-31 s) y sigue de largo.
    """
    claves = [(0, 0.42), (3, 0.75), (6.5, 0.92), (10, 1.05), (16, 1.30),
              (20, 1.42), (24, 1.50), (27, 1.565), (30, PHI), (31, PHI),
              (33, 1.70), (36, 2.15), (39, 2.90), (42, 3.80)]
    return interpolar_claves(t, claves)


def camara(t):
    """Centro y escala (px por unidad) de la cámara en el instante t.

    Parámetro: t (s). Devuelve (cx, cy, escala): vista amplia, zoom
    siguiendo las puntas y zoom extremo (9000 px/unidad) en el
    acercamiento máximo para que la brecha de 0,00486 se vea.
    """
    cx = interpolar_claves(t, [(0, 1.95), (10, 1.85), (16, 1.35),
                               (20, 1.42), (24, 1.50), (27, 1.60),
                               (29, PHI), (31.5, PHI), (33, 1.66),
                               (36, 1.95), (42, 1.95)])
    cy = interpolar_claves(t, [(0, 2.65), (10, 2.55), (16, 2.20),
                               (20, 2.24), (24, 2.27), (27, 2.233),
                               (31.5, 2.233), (33, 2.26), (36, 2.60),
                               (42, 2.60)])
    escala = interpolar_claves(
        t, [(0, 235), (10, 250), (16, 420), (20, 560), (24, 800),
            (27, 2200), (29, 6500), (30, 9000), (31.5, 9000),
            (33, 2600), (36, 245), (42, 245)], logaritmica=True)
    return cx, cy, escala


def a_pantalla(x, y, cam):
    """Convierte un punto matemático (x, y) a píxeles de pantalla.

    Parámetros: x, y (unidades del plano), cam (cx, cy, escala de
    camara()). Devuelve (px, py) con escala uniforme en ambos ejes,
    para que las distancias se vean como son.
    """
    cx, cy, escala = cam
    return (540.0 + (x - cx) * escala, 850.0 - (y - cy) * escala)


def etiqueta_de(t):
    """Etiqueta narrativa de las puntas según el instante t.

    Parámetro: t (s). Devuelve «desconocido» al principio y al final,
    y «amante» durante el acercamiento (18-35,5 s).
    """
    return "amante" if 18.0 <= t < 35.5 else "desconocido"


def numero(v, decimales=5):
    """Formatea un número con coma decimal, como manda la marca.

    Parámetros: v (valor), decimales (cifras tras la coma). Devuelve
    texto tipo «0,00486».
    """
    return f"{v:.{decimales}f}".replace(".", ",")


def texto_centrado(dib, centro_x, y, texto, fnt, color, alfa=255):
    """Dibuja texto centrado horizontalmente en centro_x, a altura y.

    Parámetros: dib (ImageDraw), centro_x, y (borde superior), texto,
    fnt (fuente), color RGB, alfa. Devuelve el alto del texto en px.
    """
    caja = dib.textbbox((0, 0), texto, font=fnt)
    ancho = caja[2] - caja[0]
    dib.text((centro_x - ancho / 2 - caja[0], y - caja[1]), texto,
             font=fnt, fill=color + (alfa,))
    return caja[3] - caja[1]


def pastilla(img, x, y, texto, fnt, fondo, color_texto, alfa=255):
    """Dibuja una pastilla redondeada con texto en (x, y).

    Parámetros: img (imagen RGBA), x, y (esquina superior izquierda),
    texto, fnt, fondo RGB, color_texto RGB, alfa. Devuelve el ancho
    total de la pastilla en px.
    """
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dib = ImageDraw.Draw(capa)
    caja = dib.textbbox((0, 0), texto, font=fnt)
    ancho = caja[2] - caja[0] + 44
    alto = caja[3] - caja[1] + 26
    dib.rounded_rectangle((x, y, x + ancho, y + alto), alto // 2,
                          fill=fondo + (alfa,))
    dib.text((x + 22 - caja[0], y + 13 - caja[1]), texto, font=fnt,
             fill=color_texto + (alfa,))
    img.alpha_composite(capa)
    return ancho


def cabecera(img):
    """Dibuja logo v2, «REOX LAB» y la pastilla de herramienta.

    Parámetro: img (fotograma RGBA que se modifica en sitio). La
    pastilla «Simulado con Python» va bajo la cabecera (y=168), fuera
    de la zona que tapa la interfaz de las redes.
    """
    img.alpha_composite(LOGO_CAB, (52, 40))
    dib = ImageDraw.Draw(img)
    dib.text((186, 62), "REOX LAB", font=fuente(56, "ExtraBold"),
             fill=CREMA + (255,))
    pastilla(img, 52, 168, "Simulado con Python", fuente(36, "SemiBold"),
             VINO, CREMA)


def rejilla(img, cam):
    """Dibuja la rejilla matemática y sus rótulos dentro del panel.

    Parámetros: img, cam (cámara). El paso se elige para que las
    líneas queden a >= 90 px; en el zoom extremo los rótulos llevan
    los decimales que hagan falta. Todo recortado al panel PLOT.
    """
    cx, cy, escala = cam
    paso = next(p for p in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
                if escala * p >= 90)
    decimales = max(0, -int(math.floor(math.log10(paso))))
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dib = ImageDraw.Draw(capa)
    x_min = cx - 500 / escala
    x_max = cx + 500 / escala
    y_min = cy - 600 / escala
    y_max = cy + 600 / escala
    fnt = fuente(30, "SemiBold")
    gx = math.ceil(x_min / paso) * paso
    while gx <= x_max:
        px, _ = a_pantalla(gx, cy, cam)
        dib.line((px, PLOT[1], px, PLOT[3]), fill=(255, 255, 255, 26), width=2)
        rotulo = f"{gx:.{decimales}f}".replace(".", ",")
        caja = dib.textbbox((0, 0), rotulo, font=fnt)
        lx = min(max(px - (caja[2] - caja[0]) / 2, PLOT[0] + 8),
                 PLOT[2] - (caja[2] - caja[0]) - 8)
        dib.text((lx, PLOT[3] - 46), rotulo,
                 font=fnt, fill=GRIS + (200,))
        gx += paso
    gy = math.ceil(y_min / paso) * paso
    while gy <= y_max:
        _, py = a_pantalla(cx, gy, cam)
        dib.line((PLOT[0], py, PLOT[2], py), fill=(255, 255, 255, 26), width=2)
        rotulo = f"{gy:.{decimales}f}".replace(".", ",")
        dib.text((PLOT[0] + 14, py - 40), rotulo, font=fnt,
                 fill=GRIS + (200,))
        gy += paso
    mascara = Image.new("L", img.size, 0)
    ImageDraw.Draw(mascara).rounded_rectangle(PLOT, 28, fill=255)
    img.paste(Image.alpha_composite(img, capa), (0, 0), mascara)


def trazo_curva(img, cam, funcion, x_hasta, color, ancho, alfa):
    """Traza una curva dentro del panel, hasta x_hasta si se pide.

    Parámetros: img, cam, funcion (curva_f o curva_g), x_hasta (None
    para la curva completa tenue, o la x de la punta para el trazo
    brillante), color RGB, ancho (px), alfa. Muestrea 900 puntos en
    el rango visible, recortado a x en [0,03, 8].
    """
    cx, _, escala = cam
    x0 = max(0.03, cx - 520 / escala)
    x1 = min(8.0, cx + 520 / escala)
    if x_hasta is not None:
        x1 = min(x1, x_hasta)
    if x1 <= x0:
        return
    xs = np.linspace(x0, x1, 900)
    puntos = [a_pantalla(float(x), float(y), cam)
              for x, y in zip(xs, funcion(xs))]
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(capa).line(puntos, fill=color + (alfa,), width=ancho,
                              joint="curve")
    mascara = Image.new("L", img.size, 0)
    ImageDraw.Draw(mascara).rounded_rectangle(PLOT, 28, fill=255)
    img.paste(Image.alpha_composite(img, capa), (0, 0), mascara)


def punta(img, cam, x, y, color, etiqueta, hacia_arriba):
    """Dibuja una punta brillante con su etiqueta narrativa.

    Parámetros: img, cam, x, y (posición matemática), color RGB,
    etiqueta («desconocido»/«amante»), hacia_arriba (True si la
    etiqueta va sobre la punta, False si va debajo). La etiqueta se
    mantiene dentro del panel.
    """
    px, py = a_pantalla(x, y, cam)
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dib = ImageDraw.Draw(capa)
    for radio, alfa in ((34, 60), (24, 110)):
        dib.ellipse((px - radio, py - radio, px + radio, py + radio),
                    fill=color + (alfa,))
    dib.ellipse((px - 15, py - 15, px + 15, py + 15), fill=color + (255,),
                outline=CARBON + (255,), width=4)
    img.alpha_composite(capa)
    fnt = fuente(38, "Bold")
    caja = ImageDraw.Draw(img).textbbox((0, 0), etiqueta, font=fnt)
    ancho = caja[2] - caja[0] + 44
    lx = min(max(px - ancho / 2, PLOT[0] + 12), PLOT[2] - ancho - 12)
    ly = py - 108 if hacia_arriba else py + 42
    ly = min(max(ly, PLOT[1] + 14), PLOT[3] - 92)
    pastilla(img, lx, ly, etiqueta, fnt, (10, 10, 12), color, alfa=225)


def segmento_brecha(img, cam, x):
    """Dibuja el segmento vertical entre curvas en la x dada.

    Parámetros: img, cam, x. Línea discontinua crema entre (x, f(x))
    y (x, g(x)) con extremos marcados: es la brecha que se mide.
    """
    p1 = a_pantalla(x, float(curva_f(x)), cam)
    p2 = a_pantalla(x, float(curva_g(x)), cam)
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dib = ImageDraw.Draw(capa)
    largo = abs(p2[1] - p1[1])
    pasos = max(1, int(largo // 18))
    for i in range(pasos):
        if i % 2 == 0:
            ya = p1[1] + (p2[1] - p1[1]) * i / pasos
            yb = p1[1] + (p2[1] - p1[1]) * (i + 1) / pasos
            dib.line((p1[0], ya, p1[0], yb), fill=CREMA + (235,), width=5)
    for px, py in (p1, p2):
        dib.ellipse((px - 7, py - 7, px + 7, py + 7), fill=CREMA + (255,))
    img.alpha_composite(capa)


def ecuaciones(img, alfa=255):
    """Pastillas con las dos ecuaciones, arriba a la izquierda del panel.

    Parámetros: img, alfa (para fundirlas al entrar el zoom extremo).
    Declara c = 1,75 en la segunda ecuación, como pide el SPEC.
    """
    pastilla(img, 150, 282, "y = x + 1/x", fuente(42, "Bold"),
             (10, 10, 12), DORADO, alfa=alfa)
    pastilla(img, 150, 368, "y = ln(x) + 1,75", fuente(42, "Bold"),
             (10, 10, 12), ROSA, alfa=alfa)


def pie(img, titulo, detalle=None, color_titulo=CREMA):
    """Banda de texto bajo el panel: título grande y detalle opcional.

    Parámetros: img, titulo (una línea, 60 px), detalle (segunda
    línea dorada de 48 px o None), color_titulo. Todo por encima de
    y=1600, fuera de la zona que tapa la interfaz de las redes.
    """
    dib = ImageDraw.Draw(img)
    tam = 60
    while tam > 40 and dib.textbbox((0, 0), titulo,
                                     font=fuente(tam, "ExtraBold"))[2] > 1000:
        tam -= 2
    texto_centrado(dib, 540, 1478, titulo, fuente(tam, "ExtraBold"),
                   color_titulo)
    if detalle:
        texto_centrado(dib, 540, 1552, detalle, fuente(48, "Bold"), DORADO)


def panel_codigo(img):
    """Fragmento de código fijo del núcleo técnico (20-24 s).

    Parámetro: img. Tres líneas reales del modelo, letra grande
    monoespaciada sobre panel oscuro en la parte baja de la
    simulación; el archivo completo queda en el repo.
    """
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dib = ImageDraw.Draw(capa)
    dib.rounded_rectangle((70, 1080, 1010, 1400), 26,
                          fill=(8, 8, 10, 232), outline=DORADO + (255,),
                          width=3)
    lineas = ["def brecha(x):",
              "    return x + 1/x - log(x) - 1.75",
              "x_min = minimize_scalar(brecha).x"]
    fnt = fuente(41, mono=True)
    for i, linea in enumerate(lineas):
        dib.text((108, 1128 + i * 82), linea, font=fnt,
                 fill=CREMA + (255,))
    img.alpha_composite(capa)


def tarjeta_final(img):
    """Tarjeta de suscripción de cierre (42-45 s), diseño único §2.3.

    Parámetro: img, que se pinta entera de vino con logo v2,
    «¡Suscríbete!» en dorado, lema en blanco y @reoxlab en dorado.
    Solo aparece al final, nunca en medio.
    """
    dib = ImageDraw.Draw(img)
    dib.rectangle((0, 0, W, H), fill=VINO + (255,))
    img.alpha_composite(LOGO_TARJETA, ((W - 430) // 2, 430))
    texto_centrado(dib, 540, 950, "¡Suscríbete!", fuente(92, "ExtraBold"),
                   DORADO)
    texto_centrado(dib, 540, 1100, "Ciencia y tecnología", fuente(58, "Bold"),
                   CREMA)
    texto_centrado(dib, 540, 1178, "sin humo", fuente(58, "Bold"), CREMA)
    texto_centrado(dib, 540, 1320, "@reoxlab", fuente(64, "ExtraBold"),
                   DORADO)


def fotograma(t):
    """Compone el fotograma completo del instante t.

    Parámetro: t (s, 0 <= t < 45). Devuelve imagen RGB 1080x1920 con
    cabecera, simulación según la fase del esqueleto maestro y pie
    con una sola cifra por plano.
    """
    img = Image.new("RGBA", (W, H), CARBON + (255,))
    if t >= 42.0:
        tarjeta_final(img)
        return img.convert("RGB")
    dib = ImageDraw.Draw(img)
    for i in range(320):
        mezcla = 0.38 * (i / 320) ** 2
        color = tuple(int(CARBON[k] + (VINO[k] - CARBON[k]) * mezcla)
                      for k in range(3))
        dib.line((0, 1600 + i, W, 1600 + i), fill=color + (255,))
    dib.rounded_rectangle(PLOT, 28, fill=(24, 22, 28, 255),
                          outline=(70, 62, 52, 255), width=3)
    cam = camara(t)
    x_punta = punta_x(t)
    rejilla(img, cam)
    # Curvas completas tenues y trazo brillante hasta la punta.
    trazo_curva(img, cam, curva_f, None, DORADO, 4, 90)
    trazo_curva(img, cam, curva_g, None, ROSA, 4, 90)
    trazo_curva(img, cam, curva_f, x_punta, DORADO, 9, 255)
    trazo_curva(img, cam, curva_g, x_punta, ROSA, 9, 255)
    if 6.5 <= t < 20.0:
        # Mínimo de f marcado mientras se cuenta en el pie.
        mx, my = a_pantalla(1.0, 2.0, cam)
        capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d2 = ImageDraw.Draw(capa)
        d2.ellipse((mx - 13, my - 13, mx + 13, my + 13),
                   outline=CREMA + (255,), width=5)
        img.alpha_composite(capa)
    if t >= 10.0:
        segmento_brecha(img, cam, x_punta)
    if 24.0 <= t < 42.0:
        # Vertical discontinua en phi: dónde ocurre el máximo acercamiento.
        px, _ = a_pantalla(PHI, cam[1], cam)
        if PLOT[0] < px < PLOT[2]:
            capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
            d2 = ImageDraw.Draw(capa)
            for y in range(PLOT[1] + 10, PLOT[3] - 10, 36):
                d2.line((px, y, px, y + 20), fill=CREMA + (90,), width=3)
            img.alpha_composite(capa)
    etiqueta = etiqueta_de(t)
    punta(img, cam, x_punta, float(curva_f(x_punta)), DORADO, etiqueta, True)
    punta(img, cam, x_punta, float(curva_g(x_punta)), ROSA, etiqueta, False)
    if t < 20.0 or t >= 36.0:
        ecuaciones(img)
    cabecera(img)
    brecha_actual = float(brecha(x_punta))
    if t < 3.0:
        pie(img, "¿Se tocan o no se tocan?",
            "Al final, la distancia exacta")
    elif t < 6.5:
        pie(img, "Dos desconocidos, dos curvas",
            "c = 1,75, declarado")
    elif t < 10.0:
        pie(img, "La dorada baja hasta…",
            "mínimo 2 en x = 1")
    elif t < 16.0:
        pie(img, "Se acercan…",
            f"brecha vertical: {numero(brecha_actual, 4)}")
    elif t < 20.0:
        pie(img, "Casi se tocan",
            f"brecha vertical: {numero(brecha_actual, 4)}")
    elif t < 24.0:
        panel_codigo(img)
        pie(img, "El cálculo, en tres líneas",
            "x mínimo = 1,618…")
    elif t < 27.0:
        pie(img, "Pero espera…",
            "¿y si sí se cruzan?", color_titulo=DORADO)
    elif t < 30.0:
        pie(img, "Acercamiento máximo",
            "en x = 1,618… = φ")
    elif t < 33.0:
        pie(img, "No se tocan: queda hueco",
            f"brecha mínima: {numero(MED['brecha_vertical_min'])}")
    elif t < 36.0:
        pie(img, "Y se vuelven a separar",
            f"brecha vertical: {numero(brecha_actual, 4)}")
    elif t < 39.0:
        pie(img, "Veredicto: no se tocan",
            f"distancia mínima: {numero(MED['distancia_euclidiana_min'])}")
    else:
        pie(img, "Cada quien sigue su trayectoria",
            "desconocidos otra vez")
    return img.convert("RGB")


def variante_musical():
    """Variante del tema CC0 según hash MD5 del slug módulo 3.

    Sin parámetros. Devuelve (nombre, ruta del master WAV en
    ~/musica-reoxlab/): «funcion-del-amor» da índice 1, ambiente.
    """
    variantes = ["epica", "ambiente", "pulso"]
    indice = int(hashlib.md5(b"funcion-del-amor").hexdigest(), 16) % 3
    nombre = variantes[indice]
    ruta = Path.home() / "musica-reoxlab" / f"reoxlab-tema-{nombre}-45s-norm.wav"
    return nombre, ruta


def renderizar_video(salida):
    """Renderiza los 1350 fotogramas y los muxa con la música CC0.

    Parámetro: salida (ruta del MP4). Tubería de fotogramas crudos a
    ffmpeg (libx264, 30 fps) con el master WAV de la variante que
    toca por hash; duración exacta 45,0 s. Devuelve la ruta.
    """
    nombre, musica = variante_musical()
    if not musica.exists():
        raise FileNotFoundError(f"falta el master musical: {musica}")
    print(f"música: variante {nombre} ({musica.name})", flush=True)
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", str(musica), "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
           "-preset", "medium", "-c:a", "aac", "-b:a", "192k",
           "-t", f"{DUR:.1f}", "-movflags", "+faststart", str(salida)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(DUR * FPS)
    for i in range(total):
        proc.stdin.write(fotograma(i / FPS).tobytes())
        if i % 150 == 0:
            print(f"fotograma {i}/{total}", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg falló al muxar el vídeo")
    return salida


def main():
    """Punto de entrada: vídeo completo o fotogramas sueltos de control.

    Sin --fotogramas renderiza video/funcion-del-amor-9x16-v100.mp4 y
    la portada en t=30 s. Con --fotogramas t1,t2,... guarda esos
    instantes como PNG en video/ para verificación visual.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fotogramas", default=None,
                        help="instantes separados por comas, p. ej. 1,8,22,30")
    args = parser.parse_args()
    carpeta = AQUI / "video"
    carpeta.mkdir(exist_ok=True)
    if args.fotogramas:
        for texto in args.fotogramas.split(","):
            t = float(texto)
            destino = carpeta / f"frame-t{t:g}.png"
            fotograma(t).save(destino)
            print(destino)
        return
    salida = carpeta / "funcion-del-amor-9x16-v100.mp4"
    renderizar_video(salida)
    portada = carpeta / "funcion-del-amor-portada.png"
    fotograma(30.0).save(portada)
    print(f"vídeo: {salida}\nportada: {portada}")


if __name__ == "__main__":
    sys.exit(main())
