"""Exteriores: geometria y reglas, sin modelos ni Blender."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import analisis  # noqa: E402
import escena  # noqa: E402
import exterior as X  # noqa: E402


def mascara(tmp_path, nombre, m):
    f = tmp_path / f"{nombre}.png"
    Image.fromarray((m * 255).astype(np.uint8)).save(f)
    return str(f)


def det(tmp_path, etiqueta, m, p=.9, n=0):
    ys, xs = np.where(m)
    return {"etiqueta": etiqueta, "puntuacion": p, "mascara": mascara(tmp_path, f"{etiqueta}{n}".replace(" ", "_"), m),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "area": int(m.sum())}


def test_cielo_ancho_es_exterior_y_ventana_no(tmp_path):
    cielo, ventana = np.zeros((100, 200), bool), np.zeros((100, 200), bool)
    cielo[:30] = True
    ventana[20:60, 20:70] = True
    assert X.es_exterior([det(tmp_path, "sky", cielo)], 100, 200)
    assert not X.es_exterior([det(tmp_path, "sky", ventana, n=1)], 100, 200)
    assert not X.es_exterior([], 100, 200)


def test_repartir_prefiere_el_nombre_concreto(tmp_path):
    m = np.zeros((100, 100), bool)
    m[20:80, 30:60] = True
    r = X.repartir([det(tmp_path, "tree", m, .90), det(tmp_path, "conifer tree", m, .88)], X.vocabulario())
    assert [d["obj"]["tipo"] for d in r] == ["conifera"]


def test_repartir_coche_que_es_suv(tmp_path):
    m = np.zeros((100, 100), bool)
    m[40:80, 10:90] = True
    r = X.repartir([det(tmp_path, "car", m, .92), det(tmp_path, "suv", m, .7)], X.vocabulario())
    assert [d["obj"]["tipo"] for d in r] == ["suv"]


@pytest.mark.parametrize("rgb,nombre", [((240, 240, 238), "blanco"), ((190, 25, 35), "rojo"), ((25, 25, 27), "negro"), ((90, 92, 95), "gris"), ((30, 60, 140), "azul")])
def test_color_de_coche(rgb, nombre):
    img = np.zeros((40, 60, 3), np.uint8) + np.array(rgb, np.uint8)
    assert X.color_coche(img, np.ones((40, 60), bool)) == nombre


def test_hoja_fina_distingue_vertical():
    img = np.zeros((80, 80, 3), np.uint8)
    img[:, ::6] = 200
    m = np.ones((80, 80), bool)
    assert X._hoja_fina(img, m) and not X._hoja_fina(img.transpose(1, 0, 2), m)


def test_contorno_y_simplificar():
    m = np.zeros((60, 60), bool)
    m[10:40, 15:50] = True
    c = X._contorno(m)
    assert 4 <= len(c) <= 14 and abs(np.ptp(c[:, 0]) - 34) < 2
    p = np.column_stack([np.linspace(0, 10, 50), np.r_[np.zeros(25), np.ones(25)]])
    assert len(X._simplificar(p, .1)) <= 5


def test_ventanas_de_una_planta_comparten_altura():
    hs = [{"vol": 0, "tipo": "ventana", "z0": z, "z1": z + 1.5, "u0": i * 3, "u1": i * 3 + 2} for i, z in enumerate((1.0, 1.1, 1.05, 4.0))]
    X._igualar(hs)
    assert len({h["z0"] for h in hs[:3]}) == 1 and hs[3]["z0"] == 4.0


def test_escala_por_ejes():
    e = {"objetos": [{"asset": "roca_a", "ruta": "plantilla", "medidas": [1.0, .5, .4]}, {"asset": "coche", "ruta": "trellis", "medidas": [2, 4, 1.5]}]}
    X.escalar_instancias(e, {"roca_a": [.5, .5, .4]})
    assert e["objetos"][0]["escala3"] == [2.0, 1.0, 1.0] and "escala3" not in e["objetos"][1]


def test_construir_escena_sintetica(tmp_path):
    """Suelo plano, fachada a 20 m y un arbusto a 5 m: salen un edificio, sus medidas y la planta en su sitio."""
    H, W, f, alto = 240, 400, 200.0, 1.6
    v, u = np.mgrid[:H, :W] + .5
    x, y = (u - W / 2) / f, (v - H / 2) / f
    zs = np.where(y > 1e-6, alto / np.maximum(y, 1e-6), np.inf)
    fach = (zs > 20) & (y * 20 > alto - 8) & (np.abs(x * 20) < 8)
    z = np.where(fach, 20.0, np.where(zs < 60, zs, np.nan))
    arb = (np.abs(x * 5 - 1) < .5) & (y * 5 > alto - .8) & (y * 5 < alto)
    z = np.where(arb, 5.0, z)
    P = np.stack([x * z, y * z, z], -1)
    img = np.full((H, W, 3), 120, np.uint8)
    cielo = ~np.isfinite(z)
    ds = X.repartir([det(tmp_path, "building", fach & ~arb), det(tmp_path, "asphalt parking lot", (zs < 20) & ~arb), det(tmp_path, "bush", arb),
                     det(tmp_path, "sky", cielo)], X.vocabulario())
    e = X.construir(P, f, ds, {}, img, log=lambda *_: None)
    b = e["exterior"]["edificios"][0]["volumenes"][0]
    assert b["cara"] == "frente" and abs(b["plano"] - 20) < .6 and abs(b["u1"] - b["u0"] - 16) < 1
    assert abs(max(p[1] for p in b["perfil"]) - 8) < .6
    o = next(o for o in e["objetos"] if o["clase"] == "planta")
    assert abs(o["pos"][0] - 1) < .4 and abs(o["pos"][1] - 5) < 1.2 and .5 < o["medidas"][2] < 1.1
    t = e["exterior"]["terreno"]
    assert len(t["clase"]) == len(t["x"]) - 1 and len(t["clase"][0]) == len(t["y"]) - 1


def test_lampara_encendida_solo_si_es_lo_mas_claro(tmp_path):
    img = np.full((100, 100, 3), 60, np.uint8)
    m = np.zeros((100, 100), bool)
    m[20:80, 40:60] = True
    o = {"tipo": "lampara", "mascara": mascara(tmp_path, "lamp", m), "medidas": [.3, .3, .5]}
    assert escena._encendida(img, o) is None
    img[20:50, 40:60] = (255, 235, 190)
    l = escena._encendida(img, o)
    assert l and l["color"][0] > l["color"][2] and l["vatios"] > 5


def test_luces_para_unreal():
    e = {"exterior": {"sol_altura": 48}, "objetos": [{"pos": [1, 2, 0], "medidas": [.3, .3, .5], "luz": {"z": .8, "color": [1, .8, .6], "vatios": 20}}]}
    r = escena.luces_unreal(e)
    assert [x["tipo"] for x in r] == ["sol", "lampara"] and r[0]["rotacion"]["pitch"] == -48
    assert r[1]["posicion"] == [100, -200, 40.0]


def test_vocabulario_tiene_los_campos_del_catalogo():
    v = X.vocabulario()
    assert len({o["consulta"] for o in v}) == len(v)
    assert set(analisis._entrada(None, "x", "y", {})) <= set(v[0]) | {"max"}


def test_rehacer_no_genera_un_coche_por_color():
    e = {"objetos": [{"asset": "coche_suv_rojo", "asset_base": "coche_suv"}, {"asset": "coche_suv_gris", "asset_base": "coche_suv"}, {"asset": "roca_a"}]}
    assert escena._sin_pintar(e, {"coche_suv_rojo"}) >= {"coche_suv"}
    assert [o["asset"] for o in e["objetos"]] == ["coche_suv", "coche_suv", "roca_a"]


def test_ajuste_del_puente_ignora_puntos_sueltos():
    t = np.linspace(-20, 20, 60)
    y = .01 * t ** 2 + 3
    y[::9] += 15                                          # MoGe falla en una barandilla fina
    assert np.allclose(np.polyval(X._encajar(t, y), t), .01 * t ** 2 + 3, atol=.05)


def test_un_arbol_que_acaba_sobre_el_puente_esta_detras():
    s = np.zeros((100, 100), bool)
    s[60:80] = True                                       # el puente
    m = np.zeros_like(s)
    m[30:59, 40:50] = True                                # una copa que acaba en la barandilla
    assert X._detras(m, s, [40, 30, 50, 59])
    assert not X._detras(m, s, [40, 10, 50, 30])          # acaba en cielo o suelo: esta donde esta


def test_la_viga_ignora_lo_que_cuelga_debajo():
    t = np.linspace(-30, 30, 80)
    z = -.002 * t ** 2 + 2.0
    z[5:20] -= 3.0                                        # una pila y su cabezal, pegados a la viga en la mascara
    assert np.allclose(np.polyval(X._ajustar_arriba(t, z), t), -.002 * t ** 2 + 2.0, atol=.1)


def test_steps_find_the_levels_of_a_stepped_girder_and_ignore_a_smooth_one():
    z = np.concatenate([np.full(6, -2.0), np.full(8, -1.4), np.full(10, -.9), np.full(8, -1.4), np.full(6, -2.0)])
    s = X._escalones(z + np.random.default_rng(0).normal(0, .03, len(z)))
    assert s is not None and len(np.unique(np.round(s, 1))) == 3
    assert X._escalones(np.linspace(-1.2, -1.0, 40)) is None


class _VistaPlana:
    marco = {"t": [0.0, 0.0, 1.7]}

    def z(self, y):
        return 0.0 * np.asarray(y)


def test_known_bridge_takes_span_rise_and_depth_from_the_document():
    P = np.column_stack([np.linspace(-20, 25, 30), np.full(30, 40.0)])
    b = {"eje": np.column_stack([P, np.full(30, 4.0), np.full(30, 2.5)]).tolist(), "hacia_dentro": [[0, 1]] * 30, "ancho": 3.6,
         "pilas": [], "barandilla": 1.1}
    k = {"luz_m": 80, "flecha_luz": .05, "luz_canto": 65, "escalones_viga": 3}
    r = X._puente_conocido(b, k, _VistaPlana())
    A = np.array(r["eje"])
    assert abs(np.linalg.norm(A[-1, :2] - A[0, :2]) - 80) < .5
    assert abs((A[:, 2].max() - A[[0, -1], 2].max()) - 4.0) < .2          # rise = span / 20
    mid = len(A) // 2
    assert abs(A[mid, 2] - .25 - A[mid, 3] - 80 / 65) < .05                # canto en el centro = luz / 65
    assert (A[0, 2] - A[0, 3]) > 1.8 * (A[mid, 2] - A[mid, 3])             # mas alta en los extremos
    assert len(r["estribos"]) == 2 and r["pilas"] == []


def test_terrain_frame_turns_the_scene_so_the_bridge_and_the_view_match_the_map():
    import terreno
    s = {"exterior": {"puentes": [{"eje": [[-10, 50, 0, 0], [10, 50, 0, 0]]}]}}      # el puente cruza la foto
    f = terreno.marco(s, {"rumbo_deg": 90, "rumbo_vista_deg": 0})               # en realidad oeste-este, y la foto mira al norte
    R = terreno._giro(f["angle"])
    assert np.allclose(R @ [0, 1], [0, 1], atol=1e-6) and np.allclose(R @ [1, 0], [1, 0], atol=1e-6)
    f = terreno.marco(s, {"rumbo_deg": 0, "rumbo_vista_deg": 90})              # norte-sur, la foto mira al este
    assert np.allclose(terreno._giro(f["angle"]) @ [0, 1], [1, 0], atol=1e-6)


def test_mapped_bridge_is_straight_level_and_symmetric_between_the_map_ends():
    b = {"ancho": 3.6, "barandilla": 1.1, "eje": [[0, 0, 0, 0]], "hacia_dentro": [[0, 1]], "pilas": []}
    k = {"luz_m": 80, "flecha_luz": .05, "luz_canto": 65, "escalones_viga": 3}
    suelo = lambda x, y: np.where(np.asarray(x) < 45, -5.0, 1.0)            # una orilla mas baja que la otra
    r = X.puente_mapa(b, k, [(0, 0), (90, 0)], suelo)
    A, IN = np.array(r["eje"]), np.array(r["hacia_dentro"])
    assert np.allclose(A[:, 1] + IN[:, 1] * 1.8, 0, atol=1e-6)             # centrado en la linea del mapa, recto
    s0, s1 = r["apoyos"]
    assert abs(A[s0, 2] - A[s1, 2]) < 1e-6                                  # los dos extremos de la luz a la misma altura
    mid = (s0 + s1) // 2
    assert abs(A[mid, 2] - A[s0, 2] - 4.0) < .2                             # rise = span / 20
    assert A[s0, 3] > 1.0 and r["pilas"] == [] and len(r["estribos"]) == 2   # libre de la orilla mas alta, sin pilas en el rio
