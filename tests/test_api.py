"""API local: contrato, cola y descargas, con un pipeline simulado (sin GPU ni servicios)."""
import io
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import api  # noqa: E402
import api_cola  # noqa: E402
import api_procesos  # noqa: E402
import escena  # noqa: E402
from comun import Turno, cargar_config  # noqa: E402

FALSO = '''
import json, pathlib, subprocess, sys, time
a = sys.argv; n = a[a.index("--escena") + 1]; raiz = pathlib.Path(__file__).parent
d = raiz / "salida" / n; (d / "objetos" / "silla").mkdir(parents=True, exist_ok=True); (d / "trabajo").mkdir(exist_ok=True)
with open(raiz / "orden.txt", "a") as f: f.write(" ".join(a[1:]) + "\\n")
print("[10:00:00] == preparar", flush=True)
i = {"estado": "en_curso", "tiempos_s": {"preparar": 0.1}}
(d / "informe.json").write_text(json.dumps(i))
print("[10:00:01] == medir", flush=True)
if (raiz / "espera").exists():
    nieto = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]); (raiz / "nieto.txt").write_text(str(nieto.pid))
while (raiz / "espera").exists(): time.sleep(.02)
if "muere" in n: print("se acabo la memoria"); sys.exit(9)
pausa = "pausas" in a and "--continuar" not in a
i.update(estado="error" if "falla" in n else "pausa_maqueta" if pausa else "ok", total_s=1, puntuacion=8)
if "falla" in n: i["error"] = "RuntimeError: sin camara"
(d / "escena.blend").write_bytes(b"blend"); (d / "escena.blend1").write_bytes(b"x"); (d / "trabajo" / "escena.json").write_text("{}")
(d / "objetos" / "silla" / "SM_silla.fbx").write_bytes(b"fbx")
(d / "informe.json").write_text(json.dumps(i))
sys.exit(i["estado"] == "error")
'''


def foto(fmt="PNG", lado=80):
    b = io.BytesIO()
    Image.new("RGB", (lado, lado), "red").save(b, fmt)
    return b.getvalue()


@pytest.fixture
def e(tmp_path):
    (tmp_path / "falso.py").write_text(FALSO, encoding="utf-8")
    (tmp_path / "salida").mkdir()

    class E:
        raiz = tmp_path

        def cola(self):
            return api_cola.Cola(tmp_path / "api", [sys.executable, "-u", str(tmp_path / "falso.py")], .05,
                                 tmp_path / "entrada", tmp_path / "salida", tmp_path / "turno.lock",
                                 [sys.executable, "-c", "open('limpio.txt', 'a').write('x')".replace("limpio.txt", (tmp_path / "limpio.txt").as_posix())])

        def cliente(self):
            return TestClient(api.crear_app(self.cola(), cargar_config()), base_url="http://127.0.0.1")

        def retener(self, si=True):
            (tmp_path / "espera").touch() if si else (tmp_path / "espera").unlink()
    return E()


def esperar(c, id, *estados, seg=15):
    fin = time.time() + seg
    while time.time() < fin:
        t = c.get(f"/escenas/{id}").json()
        if t["estado"] in estados:
            return t
        time.sleep(.03)
    raise AssertionError(t)


def enviar(c, nombre=None, **d):
    d.setdefault("llm", "ninguno")
    return c.post("/escenas", files={"fotos": ("x.png", foto())}, data={**({"nombre": nombre} if nombre else {}), **d})


def test_las_etapas_son_las_del_pipeline():
    assert api_cola.ETAPAS == escena.ETAPAS


def test_de_la_foto_al_resultado(e):
    with e.cliente() as c:
        r = enviar(c, "Cocina Retró", notas="estilo 50")
        assert r.status_code == 202 and r.json()["nombre"] == "cocina_retro"
        t = esperar(c, r.json()["id"], "terminado", "error")
        assert t["estado"] == "terminado" and t["puntuacion"] == 8 and t["etapas_hechas"] == {"preparar": .1}
        assert {p.name for p in (e.raiz / "entrada/cocina_retro").iterdir()} == {"referencia.png", "notas.txt"}
        res = c.get(t["enlaces"]["resultado"]).json()
        assert {a["ruta"] for a in res["archivos"]} == {"escena.blend", "informe.json", "objetos/silla/SM_silla.fbx"}
        assert all(c.get(a["url"]).status_code == 200 for a in res["archivos"])
        assert c.get(t["enlaces"]["resultado"] + "/escena.blend").content == b"blend"
        assert "== medir" in c.get(t["enlaces"]["registro"]).text
        assert "--escena cocina_retro --llm ninguno --revision nunca --blender auto" in (e.raiz / "orden.txt").read_text()


def test_solo_texto(e):
    with e.cliente() as c:
        t = c.post("/escenas", data={"texto": "un café con sillas", "llm": "ninguno"}).json()
        assert (e.raiz / "entrada" / t["nombre"] / "descripcion.txt").read_text(encoding="utf-8") == "un café con sillas"


@pytest.mark.parametrize("datos,codigo", [
    ({}, 422), ({"texto": "  "}, 422), ({"texto": "x", "llm": "inventado"}, 422), ({"texto": "x", "llm": "claude"}, 422),
    ({"texto": "x", "revision": "a veces"}, 422), ({"texto": "x", "nombre": "con"}, 422), ({"texto": "x", "nombre": "///"}, 422)])
def test_contrato_rechaza(e, datos, codigo):
    with e.cliente() as c:
        assert c.post("/escenas", data={"llm": "ninguno", **datos}).status_code == codigo
        assert not (e.raiz / "entrada").exists() and c.get("/escenas").json() == []


def test_fotos_malas_y_foto_con_texto(e):
    with e.cliente() as c:
        def f(b, **d):
            return c.post("/escenas", files={"fotos": ("x.png", b)}, data={"llm": "ninguno", **d}).status_code
        assert f(b"hola") == 422 and f(foto("GIF")) == 422 and f(foto(lado=10)) == 422 and f(foto(), texto="x") == 422


def test_la_extension_sale_del_contenido(e):
    with e.cliente() as c:
        t = c.post("/escenas", files=[("fotos", ("../../a.png", foto("JPEG"))), ("fotos", ("b.png", foto()))], data={"llm": "ninguno"}).json()
        assert {p.name for p in (e.raiz / "entrada" / t["nombre"]).iterdir()} == {"referencia.jpg", "vista_2.png"}


def test_no_pisa_una_escena_existente(e):
    (e.raiz / "salida" / "vieja").mkdir()
    with e.cliente() as c:
        assert enviar(c, "vieja").status_code == 409
        assert enviar(c, "nueva").status_code == 202 and enviar(c, "nueva").status_code == 409


def test_de_uno_en_uno_y_cancelar(e):
    e.retener()
    with e.cliente() as c:
        a, b, d = (enviar(c, n).json()["id"] for n in ("a", "b", "d"))
        assert esperar(c, a, "ejecutando")
        time.sleep(.5)
        assert c.get(f"/escenas/{a}").json()["etapa"] == "medir"
        assert [c.get(f"/escenas/{x}").json()["posicion"] for x in (b, d)] == [1, 2]
        assert c.get(f"/escenas/{b}/resultado").status_code == 409
        assert c.delete(f"/escenas/{a}").status_code == 409
        assert c.delete(f"/escenas/{b}").json()["estado"] == "cancelado" and not (e.raiz / "entrada/b").exists()
        e.retener(False)
        esperar(c, d, "terminado")
        assert [x.split()[1] for x in (e.raiz / "orden.txt").read_text().splitlines()] == ["a", "d"]


def test_errores_con_motivo(e):
    with e.cliente() as c:
        a, b = enviar(c, "falla").json()["id"], enviar(c, "muere").json()["id"]
        assert esperar(c, a, "error")["error"] == "RuntimeError: sin camara"
        assert "se acabo la memoria" in esperar(c, b, "error")["error"]


def test_pausa_y_continuar(e):
    with e.cliente() as c:
        t = enviar(c, "p", revision="pausas").json()
        t = esperar(c, t["id"], "pausado")
        assert t["motivo"] == "maqueta"
        assert c.post(t["enlaces"]["continuar"]).status_code == 202
        esperar(c, t["id"], "terminado")
        assert c.post(f"/escenas/{t['id']}/continuar").status_code == 409


def test_espera_si_hay_otra_escena_fuera(e):
    x = Turno(e.raiz / "turno.lock")
    assert x.tomar()
    with e.cliente() as c:
        id = enviar(c, "a").json()["id"]
        time.sleep(.4)
        t = c.get(f"/escenas/{id}").json()
        assert t["estado"] == "en_cola" and "espera" in t["motivo"] and c.get("/salud").json()["ocupado"]
        x.soltar()
        assert esperar(c, id, "terminado")["motivo"] is None


def vivo(pid):
    if sys.platform == "win32":
        import subprocess
        return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    import os
    try:
        os.kill(pid, 0)
        return "Z" not in Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
    except OSError:
        return False


def hasta(f, seg=10):
    fin = time.time() + seg
    while not f():
        assert time.time() < fin
        time.sleep(.05)


def test_al_cerrar_corta_todo_y_no_repite_solo(e):
    e.retener()
    nieto = e.raiz / "nieto.txt"
    with e.cliente() as c:
        a, b = enviar(c, "a").json()["id"], enviar(c, "b").json()["id"]
        hasta(lambda: nieto.exists() and nieto.read_text())
        pid = int(nieto.read_text())
        assert vivo(pid)
    hasta(lambda: not vivo(pid))                        # tambien lo que habia arrancado el pipeline
    hasta((e.raiz / "limpio.txt").exists)
    e.retener(False)
    with e.cliente() as c:
        t = c.get(f"/escenas/{a}").json()
        assert t["estado"] == "interrumpido" and "medir" in t["motivo"]
        esperar(c, b, "terminado")                      # la cola sigue, pero lo interrumpido no
        assert c.get(f"/escenas/{a}").json()["estado"] == "interrumpido"
        assert c.post(t["enlaces"]["reintentar"]).status_code == 202
        esperar(c, a, "terminado")
        assert (e.raiz / "orden.txt").read_text().splitlines()[-1].endswith("--continuar")
        assert c.post(f"/escenas/{a}/reintentar").status_code == 409


def test_si_la_api_murio_de_golpe(e):
    q = e.cola()
    t = q.encolar("a", {"llm": "ninguno", "revision": "nunca", "blender": "auto"}, [])
    q._cambiar(t["id"], estado="ejecutando", inicio=time.time())
    with e.cliente() as c:
        assert c.get(f"/escenas/{t['id']}").json()["estado"] == "interrumpido"
        hasta((e.raiz / "limpio.txt").exists)


def test_cerrar_sin_nada_en_marcha_no_limpia(e):
    with e.cliente() as c:
        esperar(c, enviar(c, "a").json()["id"], "terminado")
        time.sleep(.3)
    assert not (e.raiz / "limpio.txt").exists()


def test_apagar_por_http(e):
    app = api.crear_app(e.cola(), cargar_config())
    with TestClient(app, base_url="http://127.0.0.1") as c:
        assert c.post("/apagar").status_code == 501
        avisos = []
        app.state.apagar = lambda: avisos.append(1)
        assert c.post("/apagar", headers={"origin": "https://malo.com"}).status_code == 403 and not avisos
        assert c.post("/apagar").status_code == 202 and avisos


def test_de_comfyui_solo_se_corta_lo_nuestro():
    assert api_procesos.es_nuestro({"1": {"inputs": {"filename_prefix": "escenas3d/silla"}}})
    assert not api_procesos.es_nuestro({"1": {"inputs": {"filename_prefix": "ComfyUI"}}, "2": {"inputs": {}}})


def test_dos_servidores_no(e):
    with e.cliente(), pytest.raises(RuntimeError, match="otra API"):
        with e.cliente():
            pass


def test_solo_este_pc(e):
    with e.cliente() as c:
        assert c.get("/escenas", headers={"host": "malo.com"}).status_code == 400
        assert c.post("/escenas", data={"texto": "x"}, headers={"origin": "https://malo.com"}).status_code == 403
        assert c.get("/escenas", headers={"origin": "http://localhost:3000"}).status_code == 200


def test_no_se_sale_de_la_carpeta(e):
    with e.cliente() as c:
        id = enviar(c, "a").json()["id"]
        esperar(c, id, "terminado")
        for r in ("trabajo/escena.json", "..%2F..%2Ffalso.py", "%2E%2E/a", "C:/Windows/win.ini"):
            assert c.get(f"/escenas/{id}/resultado/{r}").status_code == 404
        assert c.get("/escenas/nada").status_code == 404


def test_openapi_publica_el_contrato(e):
    with e.cliente() as c:
        s = c.get("/openapi.json").json()
        assert set(s["paths"]) == {"/escenas", "/escenas/{id}", "/escenas/{id}/continuar", "/escenas/{id}/registro", "/escenas/{id}/reintentar", "/apagar",
                                   "/escenas/{id}/resultado", "/escenas/{id}/resultado/{ruta}", "/salud"}


def test_salud_no_da_por_bueno_un_blender_que_no_esta(e):
    cfg = cargar_config()
    cfg["blender"]["exe"] = ""
    with TestClient(api.crear_app(e.cola(), cfg), base_url="http://127.0.0.1") as c:
        s = c.get("/salud").json()
    assert s["blender"] is False and s["ok"] is False


def test_texturas_foto_viaja_de_la_peticion_a_la_linea_de_ordenes(e):
    with e.cliente() as c:
        t = enviar(c, "plain", texturas_foto="false").json()
        assert t["opciones"]["texturas_foto"] is False
        esperar(c, t["id"], "terminado")
        t2 = enviar(c, "foto").json()
        assert t2["opciones"]["texturas_foto"] is True
        esperar(c, t2["id"], "terminado")
        lineas = (e.raiz / "orden.txt").read_text().splitlines()
    assert lineas[0].endswith("--sin-texturas-foto") and "--sin-texturas-foto" not in lineas[1]
    schema = api.crear_app(e.cola(), cargar_config()).openapi()
    form = next(s for k, s in schema["components"]["schemas"].items() if "texturas_foto" in s.get("properties", {}) and "fotos" in s["properties"])
    assert form["properties"]["texturas_foto"]["default"] is True
