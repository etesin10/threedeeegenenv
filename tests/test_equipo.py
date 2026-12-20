"""Lo que hace que funcione en otro equipo: configuracion por capas, descarga de modelos, cliente de ComfyUI y cierres limpios. Sin red."""
import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cerebro  # noqa: E402
import comfy_client  # noqa: E402
import comprobar_equipo  # noqa: E402
import comun  # noqa: E402
import descargar_modelos as dm  # noqa: E402
import escena  # noqa: E402
import objetos as ob  # noqa: E402
import vision  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


@pytest.fixture
def servidor():
    """Servidor local que responde con `s.ruta(metodo, camino, cabeceras, cuerpo) -> (codigo, cabeceras, bytes)`."""
    s = NS(pedidos=[])

    class H(BaseHTTPRequestHandler):
        def _ir(self):
            n = int(self.headers.get("Content-Length") or 0)
            b = self.rfile.read(n)
            s.pedidos.append((self.command, self.path))
            cod, cab, cuerpo = s.ruta(self.command, self.path.split("?")[0], self.headers, b)
            self.send_response(cod)
            for k, v in {"Content-Length": str(len(cuerpo)), **cab}.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(cuerpo)
        do_GET = do_POST = do_HEAD = _ir

        def log_message(self, *a):
            pass
    h = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=h.serve_forever, daemon=True).start()
    s.url = f"http://127.0.0.1:{h.server_port}"
    yield s
    h.shutdown()


# ---------------------------------------------------------------- configuracion
def test_la_configuracion_local_solo_cambia_lo_suyo():
    base = {"llm": {"proveedor": "lmstudio", "timeout_s": 9}, "a": 1}
    r = comun.fundir(base, {"llm": {"proveedor": "ninguno"}, "b": 2})
    assert r == {"llm": {"proveedor": "ninguno", "timeout_s": 9}, "a": 1, "b": 2}
    assert base["llm"]["proveedor"] == "lmstudio"
    assert comun.fundir(base, None) == base


def test_config_local_se_lee_y_si_esta_mal_se_dice(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text((RAIZ / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(comun, "ROOT", tmp_path)
    (tmp_path / "config.local.yaml").write_text("blender: {exe: D:/b/blender.exe}", encoding="utf-8")
    c = comun.cargar_config()
    assert c["blender"]["exe"] == "D:/b/blender.exe" and c["blender"]["mcp_puerto"] == 9876
    (tmp_path / "config.local.yaml").write_text("blender: [", encoding="utf-8")
    with pytest.raises(SystemExit, match="config.local.yaml"):
        comun.cargar_config()


def test_elige_el_blender_mas_nuevo(tmp_path, monkeypatch):
    for v in ("4.5", "5.2", "5.10"):
        d = tmp_path / "Blender Foundation" / f"Blender {v}"
        d.mkdir(parents=True)
        (d / "blender.exe").touch()
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.delenv("ProgramW6432", raising=False)
    assert "5.10" in comun.buscar_blender()


def test_nada_versionado_depende_de_este_pc():
    malo = ("Pipeline3D" + "/", "Pipeline3D" + "\\", "Users" + "\\", "Users" + "/")
    for f in [*RAIZ.glob("scripts/**/*.py"), *RAIZ.glob("*.cmd"), *RAIZ.glob("scripts/*.cmd"), RAIZ / "config.yaml", RAIZ / "config.local.ejemplo.yaml"]:
        t = f.read_text(encoding="utf-8")
        assert not [m for m in malo if m in t], f


def test_todo_el_codigo_esta_documentado():
    import ast
    for f in RAIZ.glob("scripts/**/*.py"):
        a = ast.parse(f.read_text(encoding="utf-8"))
        assert ast.get_docstring(a), f
        for n in a.body + [m for c in a.body if isinstance(c, ast.ClassDef) for m in c.body]:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                assert ast.get_docstring(n), f"{f.name}: {n.name}"


# ---------------------------------------------------------------- modelos
def test_descarga_por_trozos_y_sigue_donde_iba(servidor, tmp_path, monkeypatch):
    datos = bytes(range(256)) * 40
    sha = hashlib.sha256(datos).hexdigest()

    def ruta(metodo, camino, cab, _):
        if metodo == "HEAD":
            return 200, {"x-linked-size": str(len(datos)), "x-linked-etag": f'"{sha}"'}, b""
        a, b = cab["Range"][6:].split("-")
        return 206, {}, datos[int(a):int(b) + 1]
    servidor.ruta = ruta
    monkeypatch.setattr(dm, "HF", servidor.url + "/{}/{}")
    monkeypatch.setattr(dm, "TROZO", 1000)
    monkeypatch.setitem(dm.MODELOS, "vae/x.safetensors", ("yo/x", "x", len(datos)))
    d = tmp_path / "vae" / "x.safetensors"
    d.parent.mkdir()
    parte = d.with_name(d.name + ".part")               # una descarga cortada, con los dos primeros trozos
    parte.write_bytes(datos[:2000] + bytes(len(datos) - 2000))
    comun.guardar_json(d.with_name(d.name + ".part.json"), [0, 1000])
    dm.descargar("vae/x.safetensors", d)
    assert d.read_bytes() == datos and not parte.exists()
    assert len([p for p in servidor.pedidos if p[0] == "GET"]) == len(range(0, len(datos), 1000)) - 2
    assert dm.instalado("vae/x.safetensors", [d]) == d


def test_una_descarga_danada_no_se_da_por_buena(servidor, tmp_path, monkeypatch):
    servidor.ruta = lambda m, *_: (200, {"x-linked-size": "5", "x-linked-etag": "0" * 64}, b"") if m == "HEAD" else (206, {}, b"hola!")
    monkeypatch.setattr(dm, "HF", servidor.url + "/{}/{}")
    monkeypatch.setitem(dm.MODELOS, "vae/x.safetensors", ("yo/x", "x", 5))
    with pytest.raises(RuntimeError, match="danado"):
        dm.descargar("vae/x.safetensors", tmp_path / "x.safetensors")
    assert not (tmp_path / "x.safetensors").exists()


def test_los_modelos_de_config_se_pueden_descargar():
    c = comun.cargar_config(RAIZ / "config.yaml")
    quiere = {*c["modelos"].values(), c["vision"]["sam3"], c["vision"]["moge"]}
    assert quiere == {m.split("/")[1] for m in dm.MODELOS}


def test_comprobar_dice_lo_que_falta(monkeypatch):
    c = comun.cargar_config(RAIZ / "config.yaml")
    c["blender"]["exe"], c["comfyui"]["url"], c["llm"]["proveedor"] = "", "http://127.0.0.1:9", "ninguno"
    monkeypatch.delenv("COMFY_MODELS", raising=False)
    r = {q.split(" ")[0]: n for n, q, _ in comprobar_equipo.revisar(c)}
    assert r["Blender"] == "falta" and r["ComfyUI"] == "falta" and r["Modelos"] == "aviso" and r["LLM:"] == "ok"
    assert {"SAM3_Detect", "MoGeInference", "SaveImage"} <= comprobar_equipo.nodos_necesarios()


# ---------------------------------------------------------------- ComfyUI y LM Studio
def test_cliente_de_comfyui_baja_los_resultados(servidor):
    salidas = {"7": {"images": [{"filename": "a.png", "subfolder": "escenas3d", "type": "output"}, {"filename": "b.png", "subfolder": "", "type": "temp"}]}}
    servidor.ruta = lambda m, c, *_: (200, {}, {
        "/system_stats": b"{}", "/prompt": b'{"prompt_id": "p"}', "/view": b"imagen",
        "/history/p": json.dumps({"p": {"status": {"completed": True}, "outputs": salidas}}).encode()}[c])
    cliente = comfy_client.Comfy({"comfyui": {"url": servidor.url}}, lambda *_: None)
    fs = cliente.collect(cliente.run({}, 10), (".png",))
    assert [f.name for f in fs] == ["a.png"] and fs[0].read_bytes() == b"imagen"


def test_si_comfyui_se_cae_no_parece_una_foto_vacia(monkeypatch, tmp_path):
    def cae(*a):
        raise comfy_client.ComfyError("caido")
    monkeypatch.setattr(vision, "_segmentar_lote", cae)
    cfg = {"vision": {"umbral_deteccion": .5}}
    vivo = NS(upload_image=lambda p: "x", alive=lambda: True)
    assert vision.segmentar(vivo, cfg, tmp_path / "f.png", [("chair", 1)], tmp_path / "m") == []      # falla la etiqueta, no el servidor
    with pytest.raises(comfy_client.ComfyError):
        vision.segmentar(NS(upload_image=lambda p: "x", alive=lambda: False), cfg, tmp_path / "f.png", [("chair", 1)], tmp_path / "m")


def test_si_lmstudio_estaba_vacio_se_deja_vacio(tmp_path):
    g = cerebro.GestorLMStudio(str(tmp_path), log=lambda *_: None)
    g.ESTADO, hay, ordenes = tmp_path / "e.json", [], []

    def run(*a, **k):
        ordenes.append(a)
        if a[0] == "load":
            hay.append({"modelKey": a[1], "contextLength": 8})
        return ""
    g._run, g.cargados = run, lambda: list(hay)
    g.asegurar("vision")
    g.restaurar()
    assert ordenes[-1] == ("unload", "vision") and not g.ESTADO.exists()


@pytest.mark.parametrize("c,ok", [
    ("    bpy.ops.export_mesh.stl()", False), ("    o = bpy.ops\n    o.image.save_as()", False), ("    bpy.ops.mesh.primitive_cube_add()", True),
    ("    bmesh.ops.create_cube(None, size=1)", True), ("    from bpy import ops", False), ("    import bpy.ops as x", False)])
def test_codigo_del_llm_solo_usa_operadores_de_malla(c, ok):
    assert (ob.validar_codigo("import bpy, bmesh\ndef construir(w, d, h):\n" + c) is None) == ok


def test_ctrl_c_deja_el_pc_como_estaba(monkeypatch, tmp_path):
    import api_procesos
    hecho = []
    c = NS(informe={"historial": [], "tiempos_s": {}, "error": "viejo"}, tmp=tmp_path, salida=tmp_path, log=lambda *_: None, blender=NS(resumen={}),
           comfy=NS(url="u", free_memory=lambda: hecho.append("libre")), cerebro=NS(llamadas=[], lm=NS(restaurar=lambda m: hecho.append("lm"))))

    def corta(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr(escena, "Ctx", lambda *a: c)
    monkeypatch.setattr(escena, "construir_grafo", corta)
    monkeypatch.setattr(api_procesos, "limpiar_comfy", lambda *a: hecho.append("comfy"))
    with pytest.raises(KeyboardInterrupt):
        escena.procesar({"llm": {"proveedor": "ninguno"}}, "x", "nunca")
    i = comun.leer_json(tmp_path / "informe.json")
    assert hecho == ["comfy", "libre", "lm"] and i["estado"] == "interrumpido" and "error" not in i
