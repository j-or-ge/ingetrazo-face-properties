# SPDX-License-Identifier: MIT
# Plugin para IngeTrazo — propiedades de sección de caras seleccionadas.
#
# Basado en los plugins para sketchup de
# Osvaldo Salas (https://sketchucation.com/extensions/SectionProp)
# y Alex Schreyer (https://sketchucation.com/extensions/GetCentroid)
#
# Instalación: copia este archivo a la carpeta de plugins de IngeTrazo:
#   Linux:   ~/.local/share/ingetrazo/plugins/
#   Windows: %APPDATA%\ingetrazo\plugins\
# Reinicia IngeTrazo. Aparece en Extensions ▸ Propiedades de la Cara y en
# el menú contextual (clic derecho sobre una cara).

from __future__ import annotations

import math

from PySide6.QtCore import QTimer
from PySide6.QtGui import QVector3D

from core.history import SnapshotImport
from core.guide import Guide
from core.textlabel import TextLabel
from core.mesh import Face
from core.units import fmt_area, fmt_len
from core.i18n import tr
from tools.base import Tool

# Tag de capa para marcar todas las entidades que dibuja este plugin.
# No crea una capa visible: es solo una etiqueta para filtrar en el borrado.
PLUGIN_LAYER = "_face_properties"


# ---------------------------------------------------------------------------
# Formateo de valores con la unidad del documento
# ---------------------------------------------------------------------------

# Superíndices Unicode para las potencias de la unidad.
_SUP = {1: "", 2: "²", 3: "³", 4: "⁴"}


def _unit_factor_and_label():
    """Devuelve (factor_m→unidad, etiqueta_unidad) infiriéndolo de fmt_len.

    ``fmt_len`` respeta el estilo de cotas del documento pero solo formatea
    longitudes (m). Para mostrar momentos de inercia (m⁴) y módulos de
    sección (m³) necesitamos el factor y la etiqueta de la unidad activa.
    Llamamos a ``fmt_len(1.0)`` y parseamos el resultado: para 1 metro da
    «1.000 m», «1000.000 mm», «100.000 cm», etc.
    """
    try:
        sample = fmt_len(1.0).strip()
        parts = sample.split()
        if len(parts) >= 2:
            val = float(parts[0].replace(",", ""))
            unit = parts[-1]
            return val, unit
    except Exception:  # noqa: BLE001
        pass
    return 1000.0, "mm"  # fallback razonable para ingeniería


def _fmt_qty(value, factor, unit, exponent=1, precision=3):
    """Formatea ``value`` (en metros^exponent) en la unidad del documento.

    ``factor`` es el valor de 1 metro en la unidad del documento (1000 si mm,
    100 si cm, 1 si m, …). ``exponent`` es la potencia (1 longitud, 2 área,
    3 módulo de sección, 4 momento de inercia).
    """
    if value is None or not math.isfinite(value):
        return f"— {unit}{_SUP.get(exponent, '')}"
    v = value * (factor ** exponent)
    if abs(v) < 1e-4:
        return f"0.{'0' * precision} {unit}{_SUP.get(exponent, '')}"
    s = f"{abs(v):.{precision}f}"
    int_part, _, dec_part = s.partition(".")
    # Separador de miles en la parte entera
    groups = []
    while len(int_part) > 3:
        groups.insert(0, int_part[-3:])
        int_part = int_part[:-3]
    groups.insert(0, int_part)
    int_part = ",".join(groups)
    result = int_part + (("." + dec_part) if dec_part else "")
    if v < 0:
        result = "-" + result
    return f"{result} {unit}{_SUP.get(exponent, '')}"


# ---------------------------------------------------------------------------
# Cálculo numérico (shoelace / método del trapecio, igual que el original)
# ---------------------------------------------------------------------------

def _loop_moments(x, y):
    """Área y momentos de primer y segundo orden de un loop 2D cerrado
    (shoelace), normalizados a sentido antihorario (CCW).

    Devuelve (area, Qx, Qy, Ix, Iy, Ixy) donde:
      area = |A|            (siempre positiva)
      Qx   = ∫ y dA         (primer momento sobre X)
      Qy   = ∫ x dA         (primer momento sobre Y)
      Ix   = ∫ y² dA        (segundo momento sobre X)
      Iy   = ∫ x² dA        (segundo momento sobre Y)
      Ixy  = ∫ x·y dA       (producto de inercia)

    Todos los momentos están referidos a los ejes locales del loop (origen
    en el primer vértice). Para pasarlos a ejes centroidales se usa el
    teorema del eje paralelo en `_face_properties`.

    Los momentos se normalizan a CCW para que restar los huecos dé siempre
    el resultado correcto, independientemente del winding con que IngeTrazo
    almacene cada loop.

    Fórmulas shoelace (Σ sobre edges i→j=i+1 mod n,
    cross = x[i]·y[j] − x[j]·y[i]):
      A_signed = ½ Σ cross
      Qx = (1/6)  Σ (y[i] + y[j]) · cross
      Qy = (1/6)  Σ (x[i] + x[j]) · cross
      Ix = (1/12) Σ (y[i]² + y[i]·y[j] + y[j]²) · cross
      Iy = (1/12) Σ (x[i]² + x[i]·x[j] + x[j]²) · cross
      Ixy = (1/24) Σ (x[i]·y[j] + 2·x[i]·y[i] + 2·x[j]·y[j] + x[j]·y[i]) · cross
    """
    n = len(x)
    if n < 3:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    a_signed = 0.0
    qx = 0.0
    qy = 0.0
    ix = 0.0
    iy = 0.0
    ixy = 0.0
    for i in range(n):
        j = (i + 1) % n
        xi, yi = x[i], y[i]
        xj, yj = x[j], y[j]
        cross = xi * yj - xj * yi
        a_signed += cross
        qx += (yi + yj) * cross
        qy += (xi + xj) * cross
        ix += (yi * yi + yi * yj + yj * yj) * cross
        iy += (xi * xi + xi * xj + xj * xj) * cross
        ixy += (xi * yj + 2.0 * xi * yi + 2.0 * xj * yj + xj * yi) * cross
    a_signed *= 0.5
    qx /= 6.0
    qy /= 6.0
    ix /= 12.0
    iy /= 12.0
    ixy /= 24.0
    area = abs(a_signed)
    if a_signed < 0:
        # Loop horario: normalizar a CCW invirtiendo los signos
        qx, qy, ix, iy, ixy = -qx, -qy, -ix, -iy, -ixy
    return area, qx, qy, ix, iy, ixy


def _perimeter_3d(pts):
    """Perímetro de un loop 3D cerrado (suma de longitudes de edges)."""
    n = len(pts)
    if n < 2:
        return 0.0
    total = 0.0
    for i in range(n):
        j = (i + 1) % n
        total += (pts[j] - pts[i]).length()
    return total


def _plane_basis(normal):
    """Dos ejes ortonormales (u, v) en el plano perpendicular a `normal`.

    Para planos principales (XY, XZ, YZ) devuelve los ejes mundiales
    correspondientes, de modo que «Ancho X» y «Alto Y» del texto coincidan
    con lo que el usuario espera. Para planos oblicuos construye una base
    ortonormal arbitraria pero estable en el plano."""
    n = QVector3D(normal)
    length = n.length()
    if length < 1e-9:
        return QVector3D(1, 0, 0), QVector3D(0, 1, 0)
    n = n / length
    ax, ay, az = abs(n.x()), abs(n.y()), abs(n.z())
    tol = 1e-4
    # Plano XY (normal ≈ ±Z) → u=X, v=Y
    if ax < tol and ay < tol:
        return QVector3D(1, 0, 0), QVector3D(0, 1, 0)
    # Plano XZ (normal ≈ ±Y) → u=X, v=Z
    if ax < tol and az < tol:
        return QVector3D(1, 0, 0), QVector3D(0, 0, 1)
    # Plano YZ (normal ≈ ±X) → u=Y, v=Z
    if ay < tol and az < tol:
        return QVector3D(0, 1, 0), QVector3D(0, 0, 1)
    # Plano oblicuo: elegir referencia no paralela a n y construir base
    if az < 0.9:
        r = QVector3D(0, 0, 1)
    else:
        r = QVector3D(1, 0, 0)
    u = QVector3D.crossProduct(n, r)
    u_len = u.length()
    if u_len < 1e-9:
        r = QVector3D(0, 1, 0)
        u = QVector3D.crossProduct(n, r)
        u_len = u.length()
    if u_len < 1e-9:
        return QVector3D(1, 0, 0), QVector3D(0, 1, 0)
    u = u / u_len
    v = QVector3D.crossProduct(n, u).normalized()
    return u, v


def _project_loop_to_2d(pts_3d, origin, u, v):
    """Proyecta una lista de puntos 3D al plano (origin, u, v).
    Devuelve (xs, ys) en coordenadas locales 2D (en metros)."""
    xs = []
    ys = []
    for p in pts_3d:
        rel = p - origin
        xs.append(float(QVector3D.dotProduct(rel, u)))
        ys.append(float(QVector3D.dotProduct(rel, v)))
    return xs, ys


def _face_properties(face):
    """Calcula las propiedades de sección de una cara en su plano local.

    Soporta cualquier orientación (no solo planos principales) y huecos
    internos. Los momentos se calculan con la fórmula shoelace (idéntica al
    método trapezoidal del MassProp.rb original) y se normalizan a CCW para
    que la resta de huecos sea correcta independientemente del winding.

    Devuelve un dict con:
      Básicas:
        area (m²), perimeter (m),
        centroid (QVector3D en world), centroid_x, centroid_y (m, locales),
        width, height (m, bounding box local),
      Inercia (ejes centroidales):
        Ixc, Iyc, Ixy (m⁴),
      Radios de giro:
        rx, ry (m),
      Distancias a fibras extremas desde el centroide:
        x_max, x_min, y_max, y_min (m, todas positivas),
      Módulo de sección elástico:
        Sx_top, Sx_bot, Sy_right, Sy_left (m³),
      Momentos principales:
        Imax, Imin (m⁴), theta_p_deg (grados, eje principal mayor),
      Ejes del plano:
        u_axis, v_axis (QVector3D),
    o None si la cara es degenerada."""
    verts = list(face.vertices)
    if len(verts) < 3:
        return None

    normal = face.normal()
    u, v = _plane_basis(normal)
    origin = QVector3D(verts[0])  # cualquier punto del plano sirve

    # Outer loop
    xs, ys = _project_loop_to_2d(verts, origin, u, v)
    area_o, qx_o, qy_o, ix_o, iy_o, ixy_o = _loop_moments(xs, ys)

    # Acumuladores netos (outer − huecos, todos en CCW normalizado)
    area_net = area_o
    qx_net = qx_o
    qy_net = qy_o
    ix_net = ix_o
    iy_net = iy_o
    ixy_net = ixy_o

    for hole in face.holes:
        if len(hole) < 3:
            continue
        hxs, hys = _project_loop_to_2d(hole, origin, u, v)
        ah, qhx, qhy, ihx, ihy, ihxy = _loop_moments(hxs, hys)
        area_net -= ah
        qx_net -= qhx
        qy_net -= qhy
        ix_net -= ihx
        iy_net -= ihy
        ixy_net -= ihxy

    area = area_net
    if area < 1e-12:
        return None

    # Centroide en coordenadas locales 2D
    xc = qy_net / area
    yc = qx_net / area

    # Convertir a 3D
    cg_3d = origin + u * xc + v * yc

    # Perímetro del outer loop (en 3D, con la longitud real de los edges)
    perimeter = _perimeter_3d(verts)

    # Bounding box en el plano local (ancho según u, alto según v)
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)

    # Pasar segundos momentos a ejes centroidales (teorema eje paralelo):
    #   Ixc = Ix - A · yc²
    #   Iyc = Iy - A · xc²
    #   Ixyc = Ixy - A · xc · yc
    ixc = ix_net - area * yc * yc
    iyc = iy_net - area * xc * xc
    ixyc = ixy_net - area * xc * yc

    # Radios de giro: r = sqrt(I / A)
    rx = math.sqrt(ixc / area) if ixc > 0 else 0.0
    ry = math.sqrt(iyc / area) if iyc > 0 else 0.0

    # Distancias del centroide a las fibras extremas (valores absolutos)
    x_max_d = max(xs) - xc   # fibra extrema hacia +u
    x_min_d = xc - min(xs)   # fibra extrema hacia -u
    y_max_d = max(ys) - yc   # fibra extrema hacia +v
    y_min_d = yc - min(ys)   # fibra extrema hacia -v

    # Módulo de sección elástico: S = I / c (c = distancia a fibra extrema)
    sx_top = ixc / y_max_d if y_max_d > 1e-12 else 0.0
    sx_bot = ixc / y_min_d if y_min_d > 1e-12 else 0.0
    sy_right = iyc / x_max_d if x_max_d > 1e-12 else 0.0
    sy_left = iyc / x_min_d if x_min_d > 1e-12 else 0.0

    # Momentos principales de inercia:
    #   Imax/Imin = (Ixc+Iyc)/2 ± sqrt( ((Ixc-Iyc)/2)² + Ixyc² )
    #   tan(2θp) = 2·Ixyc / (Ixc - Iyc)
    i_avg = (ixc + iyc) * 0.5
    i_diff = (ixc - iyc) * 0.5
    radius = math.sqrt(i_diff * i_diff + ixyc * ixyc)
    imax = i_avg + radius
    imin = i_avg - radius
    # Ángulo del eje principal mayor respecto al eje u local.
    # atan2(2·Ixyc, Ixc-Iyc) da 2θp en [-π, π]; θp en [-π/2, π/2].
    theta_p_rad = 0.5 * math.atan2(2.0 * ixyc, ixc - iyc)
    theta_p_deg = math.degrees(theta_p_rad)

    return {
        # Básicas
        "area": area,
        "perimeter": perimeter,
        "centroid": cg_3d,
        "centroid_x": xc,
        "centroid_y": yc,
        "width": width,
        "height": height,
        # Inercia (ejes centroidales u, v)
        "Ixc": ixc,
        "Iyc": iyc,
        "Ixy": ixyc,
        # Radios de giro
        "rx": rx,
        "ry": ry,
        # Distancias a fibras extremas
        "x_max": x_max_d,
        "x_min": x_min_d,
        "y_max": y_max_d,
        "y_min": y_min_d,
        # Módulo de sección
        "Sx_top": sx_top,
        "Sx_bot": sx_bot,
        "Sy_right": sy_right,
        "Sy_left": sy_left,
        # Momentos principales
        "Imax": imax,
        "Imin": imin,
        "theta_p_deg": theta_p_deg,
        # Ejes del plano
        "u_axis": u,
        "v_axis": v,
    }


def _selected_faces(scene):
    """Las caras planares de la selección actual."""
    return [e for e in scene.selection
            if isinstance(e, Face) and e in scene.mesh.faces]


# ---------------------------------------------------------------------------
# Lógica de los comandos (extraída para poder llamar desde menú contextual)
# ---------------------------------------------------------------------------

def _run_calculate(viewport):
    scene = viewport.scene
    faces = _selected_faces(scene)
    if not faces:
        viewport.flash_status(
            tr("Selecciona una cara planar antes de ejecutar el comando."),
            4000)
        return

    # Pre-calcular propiedades fuera de mutate (si algo falla, no abrimos
    # transacción y el documento queda intacto).
    results = []
    for face in faces:
        props = _face_properties(face)
        if props is not None:
            results.append((face, props))

    if not results:
        viewport.flash_status(
            tr("No se pudieron calcular las caras seleccionadas "
               "(¿caras degeneradas?)."), 5000)
        return

    def mutate(sc):
        for _face, props in results:
            cg = props["centroid"]
            u_axis = props["u_axis"]
            v_axis = props["v_axis"]

            # Tamaño relativo del offset: 6 % de la dimensión mayor,
            # mínimo 5 mm (IngeTrazo trabaja en metros).
            d_max = max(props["width"], props["height"])
            offset = max(d_max * 0.06, 0.005)

            # 1) Guide point en el centroide
            sc.guides.append(Guide(QVector3D(cg), layer=PLUGIN_LAYER))

            # 2) TextLabel con las propiedades, anclado en el centroide.
            factor, unit = _unit_factor_and_label()
            f1 = lambda v: _fmt_qty(v, factor, unit, 1)   # longitud
            f2 = lambda v: _fmt_qty(v, factor, unit, 2)   # área
            f3 = lambda v: _fmt_qty(v, factor, unit, 3)   # módulo de sección
            f4 = lambda v: _fmt_qty(v, factor, unit, 4)   # momento de inercia

            text_lines = [
                f"A:   {f2(props['area'])}    P: {f1(props['perimeter'])}",
                f"X:   {f1(props['width'])}    Y: {f1(props['height'])}",
                f"CG:  ({f1(abs(props['centroid_x']))}, "
                f"{f1(abs(props['centroid_y']))})",
                "",
                f"Ix:  {f4(props['Ixc'])}   Iy: {f4(props['Iyc'])}",
                f"Ixy: {f4(props['Ixy'])}",
                f"rx:  {f1(props['rx'])}   ry: {f1(props['ry'])}",
                "",
                f"Sx:  {f3(props['Sx_top'])} / {f3(props['Sx_bot'])}",
                f"Sy:  {f3(props['Sy_right'])} / {f3(props['Sy_left'])}",
                "",
                f"Imax: {f4(props['Imax'])}   Imin: {f4(props['Imin'])}",
                f"θp: {props['theta_p_deg']:+.1f}°",
            ]

            text_offset = u_axis * (offset * 1.4) + v_axis * (offset * 0.4)
            sc.text_labels.append(TextLabel(
                anchor=QVector3D(cg),
                offset=text_offset,
                text="\n".join(text_lines),
                layer=PLUGIN_LAYER,
            ))

    try:
        viewport.history.execute(SnapshotImport(mutate))
        viewport.notify_scene_changed()
        viewport.flash_status(
            tr("Propiedades calculadas en {n} cara(s).",
               n=len(results)),
            3000)
    except Exception as exc:  # noqa: BLE001
        viewport.flash_status(f"{tr('Error')}: {exc}", 6000)


def _run_clear(viewport):
    scene = viewport.scene
    old_guides = [g for g in scene.guides if g.layer == PLUGIN_LAYER]
    old_labels = [t for t in scene.text_labels if t.layer == PLUGIN_LAYER]

    if not old_guides and not old_labels:
        viewport.flash_status(
            tr("No hay marcas de Propiedades de la Cara para borrar."),
            3000)
        return

    total = len(old_guides) + len(old_labels)

    def mutate(sc):
        sc.guides[:] = [g for g in sc.guides if g.layer != PLUGIN_LAYER]
        sc.text_labels[:] = [
            t for t in sc.text_labels if t.layer != PLUGIN_LAYER
        ]

    try:
        viewport.history.execute(SnapshotImport(mutate))
        viewport.notify_scene_changed()
        viewport.flash_status(
            tr("Borradas {n} marcas del plugin.", n=total),
            2500)
    except Exception as exc:  # noqa: BLE001
        viewport.flash_status(f"{tr('Error')}: {exc}", 6000)


# ---------------------------------------------------------------------------
# Tools (aparecen automáticamente en el menú Extensions)
# ---------------------------------------------------------------------------

class FacePropertiesTool(Tool):
    name = "Propiedades de la Cara"
    shortcut = None
    description = (
        "Calcula área, perímetro, dimensiones y centroide de la cara "
        "seleccionada y los dibuja sobre la cara (punto + texto)."
    )

    def on_activate(self, viewport):
        _run_calculate(viewport)

    def on_deactivate(self, viewport):
        pass


class ClearFacePropertiesTool(Tool):
    name = "Borrar Propiedades de la Cara"
    shortcut = None
    description = (
        "Borra las marcas (guides y textos) dibujadas por "
        "«Propiedades de la Cara»."
    )

    def on_activate(self, viewport):
        _run_clear(viewport)

    def on_deactivate(self, viewport):
        pass


# ---------------------------------------------------------------------------
# setup(app): menú contextual (clic derecho sobre una cara)
# ---------------------------------------------------------------------------

def setup(app):
    """Registra el plugin en el menú contextual del viewport.

    Las dos Tool de arriba ya aparecen automáticamente en el menú
    Extensions; aquí añadimos los mismos comandos al clic derecho, donde
    tienen más sentido para un flujo de modelado."""
    viewport_of = lambda: app.viewport  # noqa: E731

    def run_calc_later():
        QTimer.singleShot(0, lambda: _run_calculate(viewport_of()))

    def run_clear_later():
        QTimer.singleShot(0, lambda: _run_clear(viewport_of()))

    def context(menu, selection):
        scene = app.viewport.scene
        has_faces = any(isinstance(e, Face) for e in scene.selection)
        if not has_faces:
            return
        menu.addSeparator()
        menu.addAction(tr("Propiedades de la Cara"), run_calc_later)
        menu.addAction(tr("Borrar Propiedades de la Cara"), run_clear_later)

    app.add_context_menu(context)
