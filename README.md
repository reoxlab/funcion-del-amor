# funcion-del-amor

Vídeo corto de Reox Lab (45,0 s, 1080×1920, 30 fps): dos desconocidos
como dos funciones, y = x + 1/x e y = ln(x) + 1,75 (c declarado). Se
acercan, casi se tocan y cada quien sigue su trayectoria. La pregunta
«¿se tocan o no se tocan?» se responde con cálculo, sin copiar cifras
de ninguna referencia.

## Cifras medidas (Python, `modelo.py`)

- Mínimo de x + 1/x: **2 en x = 1**.
- Brecha vertical mínima: **0,00486** en **x = 1,618… = φ** (la
  derivada de la brecha, 1 − 1/x − 1/x², se anula en el número áureo;
  ahí f(φ) = √5).
- Distancia euclidiana mínima entre curvas: **0,00413**, entre
  x = 1,617 en la primera curva y x = 1,619 en la segunda
  (optimización en dos variables, verificada contra rejilla densa).
- **No hay intersección real**: la brecha mínima es positiva.

## Cómo se construye

```sh
python3 modelo.py        # mediciones -> datos/mediciones.json
python3 -m pytest -q     # pruebas contra analítico y rejilla densa
python3 render.py        # vídeo + portada t=30 s en video/
python3 render.py --fotogramas 1,8,22,30,37,43.5   # control visual
```

Simulado con Python (numpy/scipy/Pillow + ffmpeg). Música propia
CC0 1.0 de Reox Lab, variante ambiente por hash MD5 del slug módulo 3
(master en `~/musica-reoxlab/`). Publicación prevista: lunes 31 de
mayo de 2027, 19:00 CST, en las 5 redes de Reox Lab + TikTok en
tanda posterior. Ciencia y tecnología sin humo — @reoxlab.
