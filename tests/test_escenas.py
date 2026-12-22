"""Tests sin red, sin GPU y sin Blender:  .venv\\Scripts\\python.exe -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import analisis  # noqa: E402
import cerebro  # noqa: E402
import comparar  # noqa: E402
import comun  # noqa: E402
import disposicion  # noqa: E402
import escena  # noqa: E402
import geometria as geo  # noqa: E402
import materiales as mt  # noqa: E402
import objetos as ob  # noqa: E402

CFG = comun.cargar_config()


@pytest.fixture
def png(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (64, 48), (200, 30, 30)).save(p)
    return p


# ---------------------------------------------------------------- proveedores
def test_peticion_openai_lmstudio(png):
    prov = CFG["llm"]["proveedores"]["lmstudio"]
    r = cerebro.peticion_openai(prov, "m", "sis", "hola", [png], 100)
    assert r["url"] == "http://127.0.0.1:1234/v1/chat/completions"
    assert "Authorization" not in r["headers"]
    c = r["json"]["messages"][1]["content"]
    assert c[0] == {"type": "text", "text": "hola"} and c[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert r["json"]["max_tokens"] == 100


def test_peticion_openai_oficial(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "clave-de-prueba")
    r = cerebro.peticion_openai(CFG["llm"]["proveedores"]["openai"], "m", "s", "p", [], 50)
    assert r["headers"]["Authorization"] == "Bearer clave-de-prueba"
    assert r["json"]["max_completion_tokens"] == 50 and "max_tokens" not in r["json"]
    assert r["json"]["messages"][1]["content"] == "p"


def test_peticion_sin_clave(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        cerebro.peticion_openai(CFG["llm"]["proveedores"]["openai"], "m", "s", "p", [], 50)


def test_peticion_claude(png):
    r = cerebro.peticion_claude(CFG["llm"]["proveedores"]["claude"], "modelo-x", "sis", "hola", [png], 100)
    assert r["model"] == "modelo-x" and r["system"] == "sis" and r["max_tokens"] == 100
    c = r["messages"][0]["content"]
    assert c[0]["source"]["media_type"] == "image/jpeg" and c[-1] == {"type": "text", "text": "hola"}


def test_config_sin_claves():
    for n, p in CFG["llm"]["proveedores"].items():
        assert p["tipo"] in ("openai", "anthropic"), n
        assert set(p["modelos"]) == {"analista_vision", "modelador_codigo", "revisor"}, n
        assert p.get("clave_env") is None or p["clave_env"].isupper()


def test_ninguno_no_llama(monkeypatch):
    monkeypatch.setattr(cerebro.requests, "post", lambda *a, **k: pytest.fail("no debe haber red"))
    c = cerebro.Cerebro({"llm": {**CFG["llm"], "proveedor": "ninguno"}})
    assert c.preguntar("revisor", "x") is None and c.programar("x") is None


def test_fallo_del_llm_no_detiene(monkeypatch):
    def falla(*a, **k):
        raise cerebro.requests.ConnectionError("caido")
    monkeypatch.setattr(cerebro.requests, "post", falla)
    c = cerebro.Cerebro({"llm": {**CFG["llm"], "proveedor": "ollama"}}, log=lambda m: None)
    assert c.preguntar("revisor", "x") is None
    assert [x["ok"] for x in c.llamadas] == [False, False]


@pytest.mark.parametrize("t", ['{"a": 1}', '<think>{"b":2}</think>\n```json\n{"a": 1}\n```', 'Claro: {"a": 1,} fin', '{"a": 1} {"c": 3}'])
def test_extraer_json(t):
    assert cerebro.extraer_json(t) == {"a": 1}


def test_extraer_json_invalido():
    with pytest.raises(ValueError):
        cerebro.extraer_json("no hay nada")


# ---------------------------------------------------------------- analisis
@pytest.mark.parametrize("texto,tipo", [
    ("window curtain", "cortina"), ("window", "ventana"), ("dining chair", "silla"), ("upper cabinet", "armario_alto"), ("base cabinet", "armario_bajo"),
    ("rooster figurine", "figura"), ("wall outlet", "enchufe"), ("floor lamp", "lampara"), ("table lamp", "lampara"), ("coffee table", "mesa_centro"),
    ("placemat", "mantel"), ("floor tile", "suelo"), ("wall", "pared"), ("mantel individual", "mantel"), ("kitchen stove", "cocina"), ("unicorn", None)])
def test_tipo_de(texto, tipo):
    assert analisis.tipo_de(texto) == tipo


def test_normalizar_fusiona_y_corrige():
    o = analisis.normalizar([
        {"nombre": "jarron", "consulta": "vase", "instancias": 1}, {"nombre": "ramo", "consulta": "flower bouquet", "instancias": 1},
        {"nombre": "gallo", "consulta": "rooster figurine", "ruta": "modelar_blender", "instancias": 2, "medidas_cm": [8, 8, 900]},
        {"nombre": "robot", "consulta": "toy robot", "ruta": "modelar_blender", "apoyo": "encima de mesa", "instancias": "dos"}, "basura", {}])
    por = {x["id"]: x for x in o}
    assert set(por) == {"jarron", "gallo", "robot"}
    assert por["gallo"]["ruta"] == "trellis" and por["gallo"]["max"] == 2 and por["gallo"]["medidas_cm"][2] <= 18
    assert por["robot"]["ruta"] == "codigo" and por["robot"]["apoyo"] == "sobre" and por["robot"]["max"] == 1


def test_catalogo_coherente():
    from pathlib import Path as P
    src = (P(escena.ROOT) / "scripts/blender/plantillas.py").read_text(encoding="utf-8")
    for t, c in analisis.CATALOGO.items():
        assert c["ruta"] in ("plantilla", "trellis", "plano", "tela", "ventana", "superficie"), t
        assert c["apoyo"] in ("suelo", "pared", "techo", "sobre"), t
        if c["ruta"] == "plantilla":
            assert f"def {c['plantilla']}(" in src, t


def test_analizar_usa_vocabulario_sin_llm(tmp_path):
    c = cerebro.Cerebro({"llm": {**CFG["llm"], "proveedor": "ninguno"}})
    r = analisis.analizar(c, [], tmp_path, lambda m: None)
    assert r["fuente"] == "vocabulario" and len(r["objetos"]) == len(analisis.CATALOGO)


def test_analizar_lista_manual(tmp_path):
    (tmp_path / "objetos.json").write_text(json.dumps([{"nombre": "silla", "consulta": "chair", "instancias": 4}, {"nombre": "mesa", "consulta": "table"}]))
    r = analisis.analizar(None, [], tmp_path, lambda m: None)
    assert r["fuente"] == "manual" and {"silla", "mesa", "suelo", "pared", "ventana"} <= {o["tipo"] for o in r["objetos"]}


# ---------------------------------------------------------------- geometria: habitacion sintetica
F, W, H = 700.0, 640, 480


@pytest.fixture(scope="module")
def sala():
    """Camara a 1.5 m girada 35 grados e inclinada 12; pared izquierda a x=-2, fondo a y=4, y un cubo de 0.6 m."""
    g, i = np.radians(35), np.radians(12)
    frente = np.array([-np.sin(g) * np.cos(i), np.cos(g) * np.cos(i), -np.sin(i)])
    der = np.array([np.cos(g), np.sin(g), 0])
    R = np.stack([der, np.cross(frente, der), frente], 1)        # columnas: ejes OpenCV en la sala
    t = np.array([0, 0, 1.5])
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u + .5 - W / 2) / F, (v + .5 - H / 2) / F, np.ones((H, W))], -1) @ R.T
    k, et = np.full((H, W), np.inf), np.zeros((H, W), int)

    def plano(eje, val, e, lim=None):
        with np.errstate(all="ignore"):
            q = (val - t[eje]) / d[..., eje]
            ok = (q > 0) & (q < k)
            if lim is not None:
                p = t + d * np.nan_to_num(q)[..., None]
                for a, (lo, hi) in lim.items():
                    ok &= (p[..., a] >= lo) & (p[..., a] <= hi)
        k[ok], et[ok] = q[ok], e
    plano(2, 0, 1)
    plano(0, -2, 2)
    plano(1, 4, 2)
    c = {0: (-1.3, -.7), 1: (2.2, 2.8), 2: (0, .6)}
    for eje, val in ((1, 2.2), (0, -.7), (2, .6)):
        plano(eje, val, 3, {a: l for a, l in c.items() if a != eje})
    P = np.stack([(u + .5 - W / 2) / F, (v + .5 - H / 2) / F, np.ones((H, W))], -1) * k[..., None]
    return P, et


def test_marco_y_paredes(sala):
    P, et = sala
    m = geo.marco_habitacion(P, et == 1, et == 2)
    assert m["t"][2] == pytest.approx(1.5, abs=.02)
    Q, N = geo.a_habitacion(P, m), geo.normales(P) @ m["R"].T
    p = geo.buscar_paredes(Q, N, et == 2)
    assert p["izquierda"] == pytest.approx(-2, abs=.05) and p["fondo"] == pytest.approx(4, abs=.05)
    caja = geo.caja_objeto(Q, et == 3)
    assert caja["max"][2] == pytest.approx(.6, abs=.03) and caja["min"][1] == pytest.approx(2.2, abs=.04)


def test_proyeccion_ida_y_vuelta(sala):
    P, et = sala
    m = geo.marco_habitacion(P, et == 1, et == 2)
    Q = geo.a_habitacion(P, m)
    uv = geo.proyectar(Q[300:301, 400], m, F, W, H)[0]
    assert uv[:2] == pytest.approx([400.5, 300.5], abs=.1)
    M = np.array(geo.matriz_camara_blender(m))
    assert np.linalg.det(M[:3, :3]) == pytest.approx(1) and M[2, 1] > .9      # Y de la camara hacia arriba


def test_ajustar_pose(sala):
    P, et = sala
    m = geo.marco_habitacion(P, et == 1, et == 2)
    rng = np.random.default_rng(0)
    p = rng.random((6000, 3)) * .6 - [.3, .3, 0]
    cara = rng.integers(0, 3, 6000)
    lado = rng.integers(0, 2, 6000)
    p[np.arange(6000), cara] = np.where(cara == 2, lado * .6, lado * .6 - .3)
    r = geo.ajustar_pose(p, et == 3, P[..., 2], m, F, [-.85, 2.4, 0], 1.0, np.radians(np.arange(0, 90, 30)))
    assert r["x"] == pytest.approx(-1, abs=.05) and r["y"] == pytest.approx(2.5, abs=.06) and r["puntuacion"] > .8


def test_rect_minimo():
    q = np.random.default_rng(1).random((4000, 2)) * [1.2, .7] - [.6, .35]
    g = np.radians(20)
    q = q @ np.array([[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]]) + [3, 1]
    c, w, d, a = disposicion.rect_minimo(q)
    assert c == pytest.approx([3, 1], abs=.03) and (w, d) == pytest.approx((1.2, .7), abs=.05) and np.degrees(a) == pytest.approx(20, abs=2)


def test_encajar_cierra_rendijas():
    def arm(a, b, pl="armario", pared="fondo"):
        return {"pared": pared, "ruta": "plantilla", "plantilla": pl, "apoyo": "suelo", "pos": [(a + b) / 2, -.3, 0], "medidas": [b - a, .6, .9]}
    e = {"paredes": {"fondo": 0.0, "izquierda": 0.0}, "objetos": [arm(.05, .5), arm(.56, 1.28, "cocina"), arm(1.3, 1.7)]}
    disposicion._encajar(e)
    lim = [disposicion._lim(o, 0) for o in e["objetos"]]
    assert lim[0] == pytest.approx((0, .56)) and lim[1] == pytest.approx((.56, 1.28)) and lim[2] == pytest.approx((1.28, 1.7))


def test_filtrar():
    o = [{"consulta": "chair", "ruta": "trellis", "plantilla": None, "max": 4}, {"consulta": "door", "ruta": "plantilla", "plantilla": "puerta", "max": 3}]
    d = [{"etiqueta": "chair", "puntuacion": x} for x in (.95, .5, .4, .3)] + [{"etiqueta": "door", "puntuacion": .69}]
    assert len(disposicion.filtrar(d, o, False, .5)) == 4            # 3 sillas + puerta
    assert [x["puntuacion"] for x in disposicion.filtrar(d, o, True, .5)] == [.95, .5]


# ---------------------------------------------------------------- codigo del LLM, materiales, salida
@pytest.mark.parametrize("c,ok", [
    ("import bpy\ndef construir(w,d,h):\n    return []", True), ("import os\ndef construir(w,d,h):\n    return []", False),
    ("def construir(w,d,h):\n    open('x')", False), ("import bpy\ndef construir(w,d,h):\n    bpy.ops.wm.save_as_mainfile()", False),
    ("def construir(w,d,h):\n    return ().__class__", False), ("from subprocess import run\ndef construir(w,d,h): pass", False),
    ("import bpy", False), ("def construir(:", False)])
def test_validar_codigo(c, ok):
    assert (ob.validar_codigo(c) is None) == ok


def test_color_ida_y_vuelta():
    c = np.array([.01, .2, .5, .9])
    assert mt.a_srgb(mt.a_lineal(c)) == pytest.approx(c, abs=1e-6)


def test_tenir_alcanza_el_color(tmp_path):
    Image.fromarray(np.random.default_rng(0).integers(90, 160, (64, 64, 3), np.uint8)).save(tmp_path / "t.png")
    r = mt.tenir(tmp_path / "t.png", [.55, .33, .15], tmp_path / "o.png")
    m = mt.a_srgb(mt.a_lineal(np.asarray(Image.open(r)) / 255).reshape(-1, 3).mean(0))
    assert m == pytest.approx([.55, .33, .15], abs=.02)


def test_mosaico_repetible():
    g = Image.fromarray(np.tile(np.linspace(0, 255, 256).astype(np.uint8)[None, :, None], (256, 1, 3)))
    a = np.asarray(mt.hacer_mosaico(g)).astype(int)
    assert np.abs(a[:, 0] - a[:, -1]).max() < 12


def test_biblioteca_sin_red_no_falla(tmp_path, monkeypatch):
    monkeypatch.setattr(mt, "D_LIB", tmp_path)
    b = mt.Biblioteca({"materiales": {"polyhaven": False}}, lambda m: None)
    assert b.familia("madera", [.5, .3, .1], tmp_path)["color"] == [.5, .3, .1]


def test_layout_unreal(tmp_path):
    o = {"instancia": "silla_1", "asset": "silla", "tipo": "silla", "pos": [1, -2, 0], "giro": np.pi / 2, "medidas": [.5, .5, .9],
         "glb": str(tmp_path / "objetos/silla/SM_silla.glb")}
    M = np.eye(4)
    M[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]                   # camara de Blender mirando a +Y
    M[:3, 3] = [0, -4, 1.5]
    e = {"nombre": "x", "limites": {"x0": 0, "x1": 3, "y0": -4, "y1": 0}, "techo": 2.4, "objetos": [o], "camara": M.tolist(), "W": 100, "H": 100, "f": 100}
    l = escena.layout_unreal(e, tmp_path)
    assert l["objetos"][0]["posicion"] == [100, 200, 0] and l["objetos"][0]["rotacion"]["yaw"] == -90
    assert l["objetos"][0]["glb"] == "objetos/silla/SM_silla.glb"
    assert l["camara"]["rotacion"]["yaw"] == -90 and l["camara"]["posicion"] == [0, 400, 150]


def test_leer_ids(tmp_path):
    a = np.zeros((4, 4, 3), np.uint8)
    n = 300
    a[1, 1] = [round((n % 16) / 15 * 255), round((n // 16 % 16) / 15 * 255), round((n // 256) / 15 * 255)]
    Image.fromarray(a).save(tmp_path / "i.png")
    assert comparar.leer_ids(tmp_path / "i.png", (4, 4))[1, 1] == n


def test_grafo_reintenta_y_termina(monkeypatch, tmp_path):
    """El grafo completo con etapas simuladas: una correccion vuelve a ensamblar y luego exporta."""
    orden = []
    for n in escena.ETAPAS:
        if n != "revisar":
            monkeypatch.setattr(escena, n, lambda c, n=n: orden.append(n) or {})
    monkeypatch.setattr(escena, "revisar", lambda c, r: orden.append("revisar") or {"siguiente": "ensamblar" if r == 0 else "exportar"})

    class C:
        informe, tmp = {"tiempos_s": {}}, tmp_path
        log = staticmethod(lambda m: None)
        anotar = staticmethod(lambda *a, **k: None)
    escena.construir_grafo(C()).invoke({"ronda": 0})
    assert orden == escena.ETAPAS[:-1] + ["ensamblar", "revisar", "exportar"]
    orden.clear()
    s = escena.construir_grafo(C(), "pausas").invoke({"ronda": 0})
    assert s["pausado"] == "maqueta" and orden[-1] == "maqueta"
    orden.clear()
    escena.construir_grafo(C(), desde="materiales").invoke({"ronda": 1})
    assert orden[0] == "materiales" and orden[-1] == "exportar"


def test_sin_colores_deja_mandar_a_la_foto():
    import objetos
    assert objetos.sin_colores("small ceramic rooster figurine with red comb and green body") == "small ceramic rooster figurine with comb and body"
    assert objetos.sin_colores("cream colored metal range hood") == "metal range hood"
    assert objetos.sin_colores("wooden chair, carved legs") == "wooden chair, carved legs"
    assert objetos.sin_colores("red") == "red"


def test_hoja_de_revision_empareja_recorte_y_referencia(tmp_path):
    import objetos
    from types import SimpleNamespace as NS
    from PIL import Image
    for a, col in (("a_recorte", "red"), ("a_r", "blue")):
        Image.new("RGB", (50, 80), col).save(tmp_path / f"{a}.png")
    visto = {}
    def preguntar(rol, prompt, imgs, **k):
        visto["im"] = Image.open(imgs[0]).convert("RGB")
        return {"malas": [{"numero": 1, "problema": "color", "ajuste": "brown body."}, {"numero": 9}]}
    t = {"asset": "a", "desc": "x", "ref": str(tmp_path / "a_r.png")}
    malas = objetos._revisar_hoja(NS(cerebro=NS(preguntar=preguntar), log=lambda *_: None), [t], tmp_path)
    assert malas == [t] and t["ajuste"] == "brown body, "
    assert visto["im"].getpixel((160, 160)) == (255, 0, 0) and visto["im"].getpixel((480, 160)) == (0, 0, 255)


def test_restaurar_lmstudio_no_rompe_y_conserva_el_estado(tmp_path, monkeypatch):
    import cerebro
    g = cerebro.GestorLMStudio(str(tmp_path), log=lambda *_: None)
    g.ESTADO = tmp_path / "estado.json"
    g.ESTADO.write_text('[{"key": "m", "ctx": 8}]', encoding="utf-8")
    monkeypatch.setattr(cerebro.time, "sleep", lambda s: None)
    def mal(*a, **k):
        raise RuntimeError("lms load: abortado")
    g._run, g.cargados = mal, lambda: []
    g.restaurar()
    assert g.ESTADO.exists()
    g._run = lambda *a, **k: ""
    g.restaurar()
    assert not g.ESTADO.exists()


def test_factor_de_color_prudente_con_el_matiz():
    import comparar
    import numpy as np
    f = comparar._factor(np.log([1.5, 1.0, 1 / 1.5]))
    assert 1 < f[0] < 1.5 and abs(f[1] - 1) < 1e-6
    assert comparar._factor(np.array([9.0, 9, 9])).max() == 1.8


def test_igualar_contraste_solo_aumenta():
    import materiales
    import numpy as np
    from PIL import Image
    r = np.random.default_rng(0)
    flojo = Image.fromarray(np.repeat(r.integers(118, 138, (128, 128, 1)), 3, 2).astype(np.uint8))
    fuerte = np.repeat(r.integers(80, 176, (128, 128, 1)), 3, 2).astype(np.uint8)
    m = np.ones((128, 128), bool)
    assert np.asarray(materiales.igualar_contraste(flojo, fuerte, m)).std() > 1.8 * np.asarray(flojo).std()
    assert abs(np.asarray(materiales.igualar_contraste(Image.fromarray(fuerte), np.asarray(flojo), m)).std() - fuerte.std()) < 2


def test_madera_de_la_foto_no_reutiliza_una_textura_vieja(tmp_path):
    import materiales
    from PIL import Image
    b = materiales.Biblioteca({"materiales": {"polyhaven": False}})
    rutas = []
    for c in ("red", "green"):
        Image.new("RGB", (8, 8), c).save(tmp_path / "madera.png")
        b.propias["madera"] = {"base": str(tmp_path / "madera.png"), "escala_m": .4}
        m = b.familia("madera", [.5, .3, .2], tmp_path / "t")
        assert m["escala_m"] == .4
        rutas.append(m["tex"]["base"])
    assert rutas[0] != rutas[1]


def test_resolver_luces_recupera_el_reparto():
    import comparar
    import materiales as mt
    import numpy as np
    h = w = 96
    x = np.linspace(0, 1, w)[None, :, None] * np.ones((h, 1, 3))
    capas = {"interior": .3 + 0 * x, "ventana": .02 + .5 * x ** 2}
    foto = mt.a_srgb(.6 * (1.0 * capas["interior"] + .3 * capas["ventana"]))     # material gris .6, ventana al 30 %
    f = comparar.resolver_luces(capas, foto, [("pared", np.ones((h, w), bool))])
    assert .2 < f["ventana"] / f["interior"] < .5
    assert comparar.resolver_luces(capas, foto, [])["ventana"] == 1.0


def test_solo_una_corrida_a_la_vez(tmp_path):
    import comun
    a, b = comun.Turno(tmp_path / "x.lock"), comun.Turno(tmp_path / "x.lock")
    assert a.tomar() and not b.tomar()
    a.soltar()
    assert b.tomar()
    b.soltar()


def test_color_comun_de_un_juego_de_muebles(tmp_path):
    import materiales
    import numpy as np
    from PIL import Image
    img = np.zeros((60, 90, 3), np.uint8)
    img[:, :30], img[:, 30:60], img[:, 60:] = (60, 30, 10), (120, 60, 20), (240, 200, 150)
    objs = []
    for i, a in enumerate((900, 1800, 900)):
        m = np.zeros((60, 90), np.uint8)
        m[:, i * 30:(i + 1) * 30] = 255
        Image.fromarray(m).save(tmp_path / f"{i}.png")
        objs.append({"mascara": str(tmp_path / f"{i}.png"), "area": a})
    c = np.array(materiales.color_comun(img, objs)) * 255
    Y = np.array([.2126, .7152, .0722])
    lum = lambda x: float(materiales.a_lineal(np.array(x) / 255) @ Y)
    assert abs(lum(c) - lum((120, 60, 20))) < .004 and c[0] > c[1] > c[2] > 20     # nivel de la mediana, matiz de lo iluminado
    assert materiales.color_comun(img, []) is None


def test_vocabulario_resuelve_nombres_que_compiten(tmp_path):
    import disposicion as D
    import numpy as np
    from PIL import Image
    def mascara(n, x0, x1):
        m = np.zeros((100, 100), np.uint8)
        m[20:80, x0:x1] = 255
        Image.fromarray(m).save(tmp_path / f"{n}.png")
        return str(tmp_path / f"{n}.png")
    def obj(q, mx=4):
        return {"id": q, "consulta": q, "ruta": "trellis", "plantilla": None, "max": mx}
    objs = [obj("chair"), obj("armchair"), obj("stove", 1), obj("bed", 1)]
    A, B, C = mascara("a", 0, 30), mascara("b", 35, 60), mascara("c", 65, 95)
    d = lambda q, p, m: {"etiqueta": q, "puntuacion": p, "mascara": m, "bbox": [0, 0, 1, 1]}
    dets = [d("chair", .95, A), d("armchair", .83, A), d("armchair", .53, B), d("chair", .46, B), d("stove", .79, C), d("bed", .76, A)]
    r = D.depurar(D.filtrar(dets, objs, True, .5), objs, True)
    assert sorted((x["etiqueta"], x["puntuacion"]) for x in r) == [("chair", .46), ("chair", .95), ("stove", .79)]


def test_planta_y_su_maceta_son_un_solo_objeto(tmp_path):
    import disposicion as D
    import numpy as np
    from PIL import Image
    def det(n, consulta, x0, y0, x1, y1):
        m = np.zeros((100, 100), np.uint8)
        m[y0:y1, x0:x1] = 255
        Image.fromarray(m).save(tmp_path / f"{n}.png")
        return {"etiqueta": consulta, "puntuacion": .9, "mascara": str(tmp_path / f"{n}.png"), "bbox": [x0, y0, x1, y1],
                "area": int((m > 0).sum()), "obj": {"tipo": "planta", "consulta": consulta, "nombre": n}}
    planta, maceta = det("planta", "potted plant", 30, 10, 60, 70), det("maceta", "flower pot", 38, 70, 52, 90)
    lejos, otra = det("maceta2", "flower pot", 80, 70, 95, 90), det("ficus", "potted plant", 38, 70, 52, 90)
    r = D._con_maceta([planta, maceta, lejos])
    assert [x["etiqueta"] for x in r] == ["potted plant", "flower pot"]
    assert r[0]["bbox"] == [30, 10, 60, 90] and r[0]["area"] == 30 * 60 + 14 * 20 and r[1] is lejos
    assert len(D._con_maceta([planta, otra])) == 2     # dos plantas juntas siguen siendo dos


def test_planta_alta_se_apoya_en_el_suelo_y_los_libros_van_con_la_estanteria(tmp_path):
    import disposicion as D
    import numpy as np
    from PIL import Image
    m = np.zeros((200, 100), bool)
    m[10:120, 10:90], m[120:190, 48:52] = True, True               # copa enorme y apenas un hilo de tronco y maceta
    Q = np.zeros((200, 100, 3))
    Q[..., 2] = np.linspace(2.0, 0.0, 200)[:, None]
    assert D._altura_base(m, {"Q": Q}) < .2 < .45 < np.percentile(Q[m][:, 2], 2) + .2
    m[120:] = False
    assert D._altura_base(m, {"Q": Q}) > .7                        # en una repisa sigue en la repisa
    def det(q, plantilla, x0, y0, x1, y1):
        z = np.zeros((100, 100), np.uint8)
        z[y0:y1, x0:x1] = 255
        if q == "bookshelf":
            z[8:22, 55:95] = 0                                     # donde estan los libros, la foto no ensena mueble
        Image.fromarray(z).save(tmp_path / f"{q}{x0}.png")
        return {"etiqueta": q, "puntuacion": .9, "mascara": str(tmp_path / f"{q}{x0}.png"), "bbox": [x0, y0, x1, y1]}
    objs = [{"id": q, "consulta": q, "ruta": "trellis", "plantilla": t, "max": 9} for q, t in (("bookshelf", "estanteria"), ("books", None))]
    dets = [det("bookshelf", "", 50, 0, 100, 100), det("books", "", 60, 10, 80, 20), det("books", "", 5, 50, 20, 60)]
    assert [(d["etiqueta"], d["bbox"][0]) for d in D._repartir(dets, objs)] == [("bookshelf", 50), ("books", 5)]


def test_recorte_con_contexto_borra_a_los_vecinos(tmp_path):
    import objetos
    import numpy as np
    from PIL import Image
    for n, (a, b) in {"yo": (20, 50), "vecino": (60, 80)}.items():
        m = np.zeros((100, 100), np.uint8)
        m[20:80, a:b] = 255
        Image.fromarray(m).save(tmp_path / f"{n}.png")
    img = Image.new("RGB", (100, 100), (10, 120, 10))
    img.paste((250, 0, 0), (60, 20, 80, 80))
    o = {"tipo": "florero", "mascara": str(tmp_path / "yo.png"), "bbox": [20, 20, 80, 80]}
    f = objetos.recorte(img, o, tmp_path / "r.png", margen=0, vecinos=[str(tmp_path / "vecino.png")])
    r = np.asarray(Image.open(f))
    assert r[512, 200, 1] < 130 and np.allclose(r[512, 900], (10, 120, 10), atol=3)


def _addon_falso(respuestas):
    """Servidor con el protocolo del addon MCP; cada conexion consume una respuesta (None = cuelga la conexion)."""
    import json
    import socket
    import threading
    srv = socket.create_server(("127.0.0.1", 0))
    codigos = []

    def bucle():
        for r in respuestas:
            c, _ = srv.accept()
            with c:
                b = b""
                while True:
                    b += c.recv(65536)
                    try:
                        codigos.append(json.loads(b)["params"]["code"])
                        break
                    except ValueError:
                        continue
                if r is not None:
                    t = json.dumps({"status": "success", "result": {"executed": True, "result": "hola\n##ESCENAS3D##" + json.dumps(r)}}).encode()
                    c.sendall(t[:9])
                    c.sendall(t[9:])
        srv.close()
    threading.Thread(target=bucle, daemon=True).start()
    return srv.getsockname()[1], codigos


def _selector(monkeypatch, puerto, modo="auto"):
    import comun
    monkeypatch.setattr(comun, "_blender_headless", lambda *a: "headless")
    return comun.SelectorBlender({"blender": {"modo": modo, "mcp_puerto": puerto}}, lambda m: None)


LIBRE = {"motivo": "", "version": "5.2", "soltar": False}


def test_blender_auto_usa_mcp_si_responde(monkeypatch):
    from pathlib import Path
    p, cod = _addon_falso([LIBRE, {"error": ""}])
    s = _selector(monkeypatch, p)
    assert s.ejecutar({}, Path("x.py"), ["a b"], "prueba_mcp", 5).startswith("hola")
    assert s.resumen["pasos_mcp"] == 1 and s.resumen["pasos_headless"] == 0 and "a b" in cod[1]


def test_blender_auto_sin_addon_va_sin_interfaz(monkeypatch):
    import socket
    from pathlib import Path
    with socket.create_server(("127.0.0.1", 0)) as x:
        p = x.getsockname()[1]
    s = _selector(monkeypatch, p)
    assert s.ejecutar({}, Path("x.py"), [], "prueba_mcp", 5) == "headless" and s.resumen["avisos"]


def test_blender_no_toca_trabajo_del_usuario(monkeypatch):
    from pathlib import Path
    p, cod = _addon_falso([{**LIBRE, "motivo": "hay un archivo del usuario abierto", "soltar": True}])
    s = _selector(monkeypatch, p)
    assert s.ejecutar({}, Path("x.py"), [], "prueba_mcp", 5) == "headless" and len(cod) == 1


def test_blender_fallo_a_medias_no_rompe_ni_insiste(monkeypatch):
    from pathlib import Path
    for r in (None, {"error": "Traceback..."}):
        p, cod = _addon_falso([LIBRE, r])
        s = _selector(monkeypatch, p)
        assert [s.ejecutar({}, Path("x.py"), [], "prueba_mcp", 5) for _ in range(2)] == ["headless"] * 2
        assert s.resumen["pasos_headless"] == 2 and len(cod) == 2


def test_blender_headless_ni_pregunta(monkeypatch):
    from pathlib import Path
    s = _selector(monkeypatch, 1, "headless")
    assert s.ejecutar({}, Path("x.py"), [], "prueba_mcp", 5) == "headless" and not s.resumen["avisos"]


def test_color_comun_toma_el_matiz_de_lo_iluminado(monkeypatch):
    import materiales as mt
    cols = iter([[.66, .42, .22], [.36, .17, .03], [.35, .16, .03]])
    monkeypatch.setattr(mt, "color_mascara", lambda *a: next(cols))
    monkeypatch.setattr(mt.geo, "cargar_mascara", lambda r: None)
    c = mt.color_comun(None, [{"mascara": "", "area": a} for a in (10, 20, 10)])
    assert c[0] < .45 and 1 - c[2] / c[0] < .85


def test_rellenar_tapa_lo_que_no_es_suelo():
    import materiales as mt
    import numpy as np
    t = np.full((60, 60, 4), 255, np.uint8)
    t[..., :3] = 200
    t[20:30, :, :3], t[20:30, :, 3] = 0, 0
    assert mt.rellenar(t, 3).min() == 200


def test_mesa_gris_no_sale_de_madera(tmp_path):
    import materiales as mt
    import numpy as np
    from PIL import Image
    Image.fromarray(np.full((80, 80), 255, np.uint8)).save(tmp_path / "m.png")
    o = {"mascara": str(tmp_path / "m.png"), "tipo": "mesa", "plantilla": "mesa", "descripcion": "dining table"}
    img = np.full((80, 80, 3), (165, 150, 125), np.uint8)
    assert mt.para_objeto(o, img, None, tmp_path, {})[0]["tablero"].get("tex") is None
    img[40:, ::4] = (20, 20, 20)
    img[40:, 1::4] = 250
    assert mt.para_objeto(o, img, None, tmp_path, {})[1]["estilo"] == "dinette"


def test_rellenar_repitiendo_continua_el_dibujo():
    import materiales as mt
    import numpy as np
    y, x = np.mgrid[:384, :384]
    d = np.where((x // 64 + y // 64) % 2, 210, 120).astype(np.uint8)
    t = np.dstack([d, d, d, np.full_like(d, 255)])
    t[150:190, :300, :3], t[150:190, :300, 3] = 0, 0
    r = mt.rellenar_repitiendo(t, 4)
    assert np.corrcoef(r[150:190, 8:290, 0].ravel(), d[150:190, 8:290].ravel())[0, 1] > .8


def test_mesa_redonda_se_distingue_de_la_cuadrada():
    import disposicion as D
    import numpy as np
    from PIL import Image, ImageDraw
    c = {"W": 800, "H": 800, "f": 800.0}
    # camara a 1.4 m mirando a +Y, 20 grados hacia abajo (x derecha, y abajo, z delante -> habitacion)
    a = np.radians(20)
    R = np.array([[1, 0, 0], [0, -np.sin(a), np.cos(a)], [0, -np.cos(a), -np.sin(a)]])
    c["marco"] = {"R": R, "t": np.array([0, -2.0, 1.4])}

    def mascara(p2, z=.5):
        q = (np.column_stack([p2, np.full(len(p2), z)]) - c["marco"]["t"]) @ R
        im = Image.new("L", (800, 800))
        ImageDraw.Draw(im).polygon([(800 * x / w + 400, 800 * y / w + 400) for x, y, w in q], fill=255)
        return np.asarray(im) > 127
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    red = np.column_stack([np.cos(t), np.sin(t)]) * .3
    assert D._es_redonda(mascara(red), red, c, .5)
    for g in (0, 15, 30, 45):
        s = np.radians(g)
        cu = np.array([[-.3, -.3], [.3, -.3], [.3, .3], [-.3, .3]]) @ np.array([[np.cos(s), np.sin(s)], [-np.sin(s), np.cos(s)]])
        assert not D._es_redonda(mascara(cu), cu, c, .5), g


def test_el_texto_hace_de_inventario(tmp_path):
    import analisis
    t = "Un sillón de cuero, una mesita redonda con una lampara de mesa y dos plantas; estantería con libros"
    assert analisis.mencionados(t) == {"sillon", "mesa_centro", "lampara", "planta", "estanteria"}
    (tmp_path / "descripcion.txt").write_text(t, encoding="utf-8")

    class SinLLM:
        def preguntar(self, *a, **k):
            return None
    r = {o["tipo"]: o.get("mencion", 0) for o in analisis.analizar(SinLLM(), [], tmp_path, print, True)["objetos"]}
    assert r["sillon"] == 1 and r["silla"] == -1
    d = {o["tipo"]: o["descripcion"] for o in analisis.analizar(SinLLM(), [], tmp_path, print, True)["objetos"]}
    assert d["mesa_centro"] == "round coffee table"
    r = {o["tipo"]: o.get("mencion", 0) for o in analisis.analizar(SinLLM(), [], tmp_path, print, False)["objetos"]}
    assert r["silla"] == 0


def test_dos_tamanos_muy_distintos_son_dos_modelos():
    import disposicion as D
    os_ = [{"objeto": "planta", "unico": False, "ruta": "trellis", "medidas": [.4, .4, z]} for z in (1.44, .14, 1.3, .16)]
    D._numerar(os_)
    assert [o["asset"] for o in os_] == ["planta", "planta_tipo2", "planta", "planta_tipo2"]


def test_aplanar_quita_manchas_y_deja_el_dibujo():
    import materiales as mt
    import numpy as np
    from PIL import Image
    y, x = np.mgrid[:256, :256]
    base = np.where((x // 8) % 2, 150, 110).astype(float)
    a = np.dstack([base * (1 + .3 * np.sin(x / 256 * 2 * np.pi)), base, base]).clip(0, 255).astype(np.uint8)
    r = np.asarray(mt.aplanar(Image.fromarray(a))).astype(float)
    columnas = r[:, :, 0].reshape(256, 16, 16).mean((0, 2))
    assert np.ptp(columnas) < 40 and r[..., 1].std() > 12


def test_modelo_de_biblioteca_toma_la_altura_de_la_escena():
    import objetos
    import numpy as np
    pts = np.random.default_rng(0).uniform([0, 0, 0], [.3, .3, .8], (5000, 3))
    assert abs(objetos.escala_base([{"medidas": [.6, .6, 1.44]}], pts) - 1.8) < .02
    assert objetos.escala_base([{"medidas": [.6, .6, .82]}], pts) == 1.0


def test_el_llm_llama_a_los_armarios_como_quiera(tmp_path):
    import analisis

    class LLM:
        def preguntar(self, *a, **k):
            return {"objetos": [{"nombre": n, "consulta": q, "instancias": 3} for n, q in
                                (("gabinete_alto", "cabinet"), ("estufa", "stove"), ("mesa", "dining table"))]}
    r = {o["tipo"]: o for o in analisis.analizar(LLM(), [], tmp_path, print)["objetos"]}
    assert r["armario_alto"]["max"] == 24 and "armario_bajo" in r
    assert analisis.tipo_de("kitchen base cabinet") == "armario_bajo" and analisis.tipo_de("gabinete inferior") == "armario_bajo"
    assert analisis.tipo_de("wooden wall cabinet") == "armario_alto"


def test_breve_no_repite_adornos_del_llm():
    import objetos
    assert objetos.breve("jar", "cream ceramic lidded jar with painted orange butterfly motif") == "lidded jar"
    assert objetos.breve("chair", "green upholstered vinyl chair with chrome frame") == "upholstered chair made of vinyl with chrome parts"
    assert objetos.breve("rooster", "small ceramic rooster figurine with red comb and multicolor body") == "rooster"


def test_distancia_color_prefiere_la_referencia_parecida(tmp_path):
    import objetos
    from PIL import Image
    for n, c in {"foto": (70, 60, 20), "verde": (90, 95, 40), "cromo": (180, 180, 185)}.items():
        im = Image.new("RGB", (256, 256), "white")
        im.paste(c, (60, 60, 200, 200))
        im.save(tmp_path / f"{n}.png")
    d = {n: objetos.distancia_color(tmp_path / f"{n}.png", tmp_path / "foto.png") for n in ("verde", "cromo")}
    assert d["verde"] * 2 < d["cromo"]


def test_peticion_con_campos_extra():
    import cerebro
    p = cerebro.peticion_openai({"base_url": "http://x/v1", "extra": {"reasoning_effort": "none"}}, "m", "s", "p", [], 10)
    assert p["json"]["reasoning_effort"] == "none"


def test_un_tarro_es_de_revolucion_y_una_caja_no():
    import objetos
    import numpy as np
    a = np.random.default_rng(0).uniform(0, 2 * np.pi, 6000)
    z = np.linspace(0, 1, 6000)
    assert objetos.es_de_revolucion(np.column_stack([np.cos(a), np.sin(a), z]))
    q = np.random.default_rng(1).uniform(-1, 1, (6000, 3))
    assert not objetos.es_de_revolucion(q)


def test_los_armarios_del_juego_existen_en_el_catalogo():
    assert all(analisis.CATALOGO[k]["plantilla"] == "armario" for k in comun.ARMARIOS)


def test_texturas_foto_activa_por_defecto_y_la_linea_de_ordenes_la_apaga(monkeypatch, tmp_path):
    from comun import cargar_config
    assert cargar_config().get("texturas_foto") is True
    visto = {}
    monkeypatch.setattr(escena, "pendientes", lambda: [])
    monkeypatch.setattr(escena, "cargar_config", lambda: visto.setdefault("cfg", cargar_config()))
    monkeypatch.setattr(sys, "argv", ["escena.py", "--sin-texturas-foto"])
    escena.main()
    assert visto["cfg"]["texturas_foto"] is False
