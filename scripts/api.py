"""API local de Escenas3D:  Iniciar-API.cmd   (o  .venv\\Scripts\\python.exe scripts\\api.py --puerto 8765)

Una capa por fuera del pipeline: recibe la foto o el texto, lo deja en 01_entrada, encola y llama a scripts/escena.py.
Solo escucha en 127.0.0.1. Contrato interactivo en http://127.0.0.1:8765/docs
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import os
import re
import shutil
import socket
import sys
import time
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, urlsplit

import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_cola import ETAPAS, Cola  # noqa: E402
from api_procesos import al_cerrar_ventana  # noqa: E402
from comun import Turno, cargar_config, slug  # noqa: E402

MAX_FOTOS, MAX_MB, MAX_PX = 8, 30, 60_000_000
FORMATOS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
RESERVADOS = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)", re.I)   # nombres que Windows no admite
CON_ARCHIVOS = ("terminado", "pausado", "error", "interrumpido")   # si no termino, los que haya
LOCALES = ("127.0.0.1", "localhost")


# ------------------------------------------------------------------ contrato
class Estado(str, Enum):
    """Situacion de un trabajo. De `pausado` se sale con /continuar; de `interrumpido` y `error`, con /reintentar."""
    en_cola = "en_cola"
    ejecutando = "ejecutando"
    pausado = "pausado"
    terminado = "terminado"
    error = "error"
    cancelado = "cancelado"
    interrumpido = "interrumpido"


class Revision(str, Enum):
    """`pausas` detiene la escena en maqueta, objetos y revisar hasta que se pida seguir."""
    nunca = "nunca"
    pausas = "pausas"


class ModoBlender(str, Enum):
    """Donde se monta la escena: la ventana abierta con el addon MCP o Blender sin interfaz."""
    auto = "auto"
    mcp = "mcp"
    headless = "headless"


class Opciones(BaseModel):
    """Como se ejecuta el trabajo, ya validado."""
    llm: str
    revision: Revision = Revision.nunca
    blender: ModoBlender = ModoBlender.auto
    texturas_foto: bool = True


class Trabajo(BaseModel):
    """Ficha de un trabajo: la respuesta de casi todos los endpoints."""
    id: str
    nombre: str = Field(description="Carpeta en 01_entrada y en salida")
    estado: Estado
    opciones: Opciones
    posicion: int | None = Field(None, description="Puesto en la cola; 1 es el siguiente")
    etapa: str | None = Field(None, description="Etapa en marcha: " + ", ".join(ETAPAS))
    etapas_hechas: dict[str, float] = Field({}, description="Segundos de cada etapa acabada")
    motivo: str | None = Field(None, description="Por que espera, o en que etapa se paro")
    avisos: bool = Field(False, description="Termino, pero algun objeto no se pudo generar")
    puntuacion: float | None = Field(None, description="Nota de la revision automatica, de 0 a 10")
    error: str | None = None
    creado: dt.datetime
    inicio: dt.datetime | None = None
    fin: dt.datetime | None = None
    segundos: float | None = Field(None, description="Tiempo en marcha (o total, si acabo)")
    enlaces: dict[str, str]


class Archivo(BaseModel):
    """Un archivo del resultado y la direccion para descargarlo."""
    ruta: str
    bytes: int
    url: str


class Resultado(BaseModel):
    """Todo lo que entrega una escena."""
    id: str
    nombre: str
    estado: Estado
    carpeta: str = Field(description="Ruta en este PC, por si prefieres abrirla sin descargar")
    archivos: list[Archivo]


class Salud(BaseModel):
    """Que servicios responden ahora mismo en este PC."""
    ok: bool = Field(description="Hay lo imprescindible para empezar una escena")
    comfyui: bool = Field(description="Si es falso no pasa nada: el pipeline lo arranca")
    lmstudio: bool = Field(description="Hace falta para llm=lmstudio")
    blender: bool = Field(description="Blender esta instalado")
    blender_abierto: bool = Field(description="El addon MCP responde: la escena se montara en esa ventana")
    ocupado: bool = Field(description="Hay una escena en marcha, por la API o fuera de ella")
    en_cola: int
    disco_libre_gb: float


class Mensaje(BaseModel):
    """Cuerpo de los errores, y de las respuestas que solo confirman."""
    detail: str


def _errores(**x) -> dict:
    """Documenta los codigos de error de un endpoint en Swagger: _errores(e404="No existe")."""
    return {int(k[1:]): {"model": Mensaje, "description": v} for k, v in x.items()}


# ------------------------------------------------------------------ ayudas
def _hora(t: float | None) -> dt.datetime | None:
    """Segundos de reloj -> fecha con zona horaria."""
    return dt.datetime.fromtimestamp(t).astimezone() if t else None


def _responde(host: str, puerto: int) -> bool:
    """Hay algo escuchando en ese puerto."""
    try:
        with socket.create_connection((host, puerto), .5):
            return True
    except OSError:
        return False


def _http(url: str) -> bool:
    """La direccion contesta bien en menos de 2 segundos."""
    try:
        return requests.get(url, timeout=2).ok
    except requests.RequestException:
        return False


def leer_foto(f: UploadFile) -> tuple[bytes, str]:
    """Contenido y extension segun lo que es de verdad, no segun su nombre."""
    b = f.file.read(MAX_MB * 2 ** 20 + 1)
    if len(b) > MAX_MB * 2 ** 20:
        raise HTTPException(413, f"{f.filename}: pasa de {MAX_MB} MB")
    try:
        im = Image.open(io.BytesIO(b), formats=list(FORMATOS))
        if im.width * im.height > MAX_PX:
            raise HTTPException(413, f"{f.filename}: pasa de {MAX_PX // 10 ** 6} megapixeles")
        if min(im.size) < 64:
            raise HTTPException(422, f"{f.filename}: es demasiado pequena")
        im.load()
        return b, FORMATOS[im.format]
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(422, f"{f.filename}: no es una imagen PNG, JPG o WEBP valida") from None


def validar_llm(llm: str | None, permitir_pago: bool, cfg: dict) -> str:
    """Proveedor que se usara. Rechaza los que no existen, los de pago sin permiso expreso y los que no tienen su clave."""
    provs = cfg["llm"]["proveedores"]
    llm = (llm or cfg["llm"]["proveedor"]).strip().lower()
    if llm == "ninguno":
        return llm
    if llm not in provs:
        raise HTTPException(422, f"llm '{llm}' no existe. Opciones: ninguno, {', '.join(provs)}")
    clave = provs[llm].get("clave_env")
    if clave and not permitir_pago:
        raise HTTPException(422, f"'{llm}' es de pago. Si lo quieres, envia permitir_pago=true")
    if clave and not os.environ.get(clave):
        raise HTTPException(422, f"'{llm}' necesita la variable de entorno {clave} antes de arrancar la API")
    return llm


def archivos_de(salida: Path) -> dict[str, Path]:
    """Lo que se entrega: la raiz de la escena y objetos/. El estado interno (trabajo/) y las copias de Blender, no."""
    if not salida.is_dir():
        return {}
    r = [p for p in salida.iterdir() if p.is_file()] + [p for p in (salida / "objetos").rglob("*") if p.is_file() and "original" not in p.parts]
    return {p.relative_to(salida).as_posix(): p for p in sorted(r) if not p.suffix.lower().startswith(".blend1")}


# ------------------------------------------------------------------ servicio
def crear_app(cola: Cola | None = None, cfg: dict | None = None) -> FastAPI:
    """Construye la aplicacion FastAPI. `cola` y `cfg` se pueden pasar hechos, que es lo que hacen los tests."""
    cola, cfg = cola or Cola(), cfg or cargar_config()

    @asynccontextmanager
    async def vida(_):
        unico = Turno(cola.dir / "servidor.lock")       # dos servidores lanzarian la misma cola dos veces
        if not unico.tomar():
            raise RuntimeError("ya hay otra API de Escenas3D en marcha")
        cola.arrancar()
        try:
            yield
        finally:
            cola.parar()
            unico.soltar()

    app = FastAPI(title="Escenas3D", version="1.0", lifespan=vida,
                  description="Una foto o un texto de un lugar -> escena 3D con objetos separados, para Blender y Unreal. "
                              "Los trabajos van de uno en uno y tardan de 7 a 35 minutos: envia, guarda el id y consulta.")

    @app.middleware("http")
    async def solo_local(req: Request, sigue):
        """Una pagina web abierta en el navegador no puede mandar trabajos a este PC."""
        o = req.headers.get("origin")
        if o and urlsplit(o).hostname not in LOCALES:
            return JSONResponse({"detail": "origen no permitido"}, 403)
        return await sigue(req)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[*LOCALES])

    def buscar(id: str) -> dict:
        """El trabajo con ese id, o error 404."""
        t = cola.ver(id)
        if not t:
            raise HTTPException(404, f"no existe el trabajo '{id}'")
        return t

    def ficha(t: dict) -> Trabajo:
        """Fila de la base de datos + informe del pipeline -> respuesta publica."""
        i = cola.informe(t) if t["estado"] != "en_cola" else {}
        u = f"/escenas/{t['id']}"
        enlaces = {"estado": u, "registro": f"{u}/registro"}
        if t["estado"] in CON_ARCHIVOS:
            enlaces["resultado"] = f"{u}/resultado"
        if t["estado"] == "pausado":
            enlaces["continuar"] = f"{u}/continuar"
        if t["estado"] in ("interrumpido", "error"):
            enlaces["reintentar"] = f"{u}/reintentar"
        fin = t["fin"] or dt.datetime.now().timestamp()
        return Trabajo(id=t["id"], nombre=t["nombre"], estado=t["estado"], opciones=t["opciones"], motivo=t["motivo"], error=t["error"],
                       posicion=cola.posicion(t) if t["estado"] == "en_cola" else None,
                       etapa=cola.etapa(t) if t["estado"] == "ejecutando" else None,
                       etapas_hechas=i.get("tiempos_s") or {}, avisos=i.get("estado") == "con_avisos",
                       puntuacion=i.get("puntuacion") if t["estado"] == "terminado" else None,
                       creado=_hora(t["creado"]), inicio=_hora(t["inicio"]), fin=_hora(t["fin"]),
                       segundos=round(fin - t["inicio"], 1) if t["inicio"] else None, enlaces=enlaces)

    @app.post("/escenas", status_code=202, response_model=Trabajo, tags=["escenas"], summary="Enviar una foto o un texto",
              responses=_errores(e409="El nombre ya esta en uso", e413="Foto demasiado grande", e422="El contrato no se cumple"))
    def crear(
        fotos: Annotated[list[UploadFile] | None, File(description=f"De 1 a {MAX_FOTOS} fotos del mismo lugar (PNG, JPG, WEBP). Manda la primera")] = None,
        texto: Annotated[str | None, Form(max_length=4000, description="Descripcion del lugar, en vez de fotos")] = None,
        nombre: Annotated[str | None, Form(max_length=60, description="Opcional. Se pasa a minusculas, sin acentos ni espacios")] = None,
        notas: Annotated[str | None, Form(max_length=4000, description="Opcional. Indicaciones de estilo o escala para el LLM")] = None,
        llm: Annotated[str | None, Form(description="lmstudio, ninguno u otro proveedor de config.yaml. Por defecto, el de config.yaml")] = None,
        permitir_pago: Annotated[bool, Form(description="Obligatorio para los proveedores de pago")] = False,
        revision: Annotated[Revision, Form(description="pausas: se detiene en maqueta, objetos y revisar hasta que llames a /continuar")] = Revision.nunca,
        blender: Annotated[ModoBlender, Form(description="auto: en tu Blender abierto si se puede; headless: siempre sin ventana")] = ModoBlender.auto,
        texturas_foto: Annotated[bool, Form(description="true: agua, grava, tierra y montanas/objetos lejanos usan los pixeles de la propia foto "
                                                         "(mas fiel desde su camara, plano desde otros angulos). false: materiales CC0 y relieve 3D")] = True,
    ):
        """Guarda la entrada, la pone en la cola y responde enseguida con el id. La escena se genera despues."""
        fotos, texto, notas = fotos or [], (texto or "").strip(), (notas or "").strip()
        if bool(fotos) == bool(texto):
            raise HTTPException(422, "envia fotos o texto: uno de los dos, y solo uno (para indicaciones junto a una foto usa 'notas')")
        if len(fotos) > MAX_FOTOS:
            raise HTTPException(422, f"como mucho {MAX_FOTOS} fotos")
        op = Opciones(llm=validar_llm(llm, permitir_pago, cfg), revision=revision, blender=blender, texturas_foto=texturas_foto)
        guardar = {}
        for k, f in enumerate(fotos):
            b, ext = leer_foto(f)
            guardar[("referencia" if k == 0 else f"vista_{k + 1}") + ext] = b
        if texto:
            guardar["descripcion.txt"] = texto.encode("utf-8")
        if notas:
            guardar["notas.txt"] = notas.encode("utf-8")
        if nombre and not re.search(r"[a-z0-9]", slug(nombre) if slug(nombre) != "objeto" else nombre, re.I):
            raise HTTPException(422, "el nombre necesita alguna letra o numero")
        base = slug(nombre) if nombre else f"escena_{dt.datetime.now():%Y%m%d_%H%M%S}"
        if RESERVADOS.fullmatch(base):
            raise HTTPException(422, f"Windows no admite el nombre '{base}'")
        # crear la carpeta es lo que reserva el nombre: nunca se escribe sobre una escena que ya existe
        for n in [base] if nombre else [base, *(f"{base}_{i}" for i in range(2, 100))]:
            d = cola.entrada / n
            if (cola.salida / n).exists():
                continue
            try:
                d.mkdir(parents=True)
                break
            except FileExistsError:
                continue
        else:
            raise HTTPException(409, f"ya existe una escena llamada '{base}'; elige otro nombre")
        try:
            for a, b in guardar.items():
                (d / a).write_bytes(b)
            t = cola.encolar(d.name, op.model_dump(mode="json"), list(guardar))
        except Exception:
            shutil.rmtree(d, ignore_errors=True)        # la acabamos de crear nosotros
            raise
        return ficha(t)

    @app.get("/escenas", response_model=list[Trabajo], tags=["escenas"], summary="Ultimos trabajos")
    def lista(limite: int = 50):
        """Del mas nuevo al mas antiguo."""
        return [ficha(t) for t in cola.lista(max(1, min(limite, 500)))]

    @app.get("/escenas/{id}", response_model=Trabajo, tags=["escenas"], summary="Estado de un trabajo", responses=_errores(e404="No existe"))
    def estado(id: str):
        """Estado, etapa en marcha, tiempos y nota. Es lo que hay que consultar mientras se espera."""
        return ficha(buscar(id))

    @app.delete("/escenas/{id}", response_model=Trabajo, tags=["escenas"], summary="Cancelar un trabajo que sigue en cola",
                responses=_errores(e404="No existe", e409="Ya empezo o ya acabo"))
    def cancelar(id: str):
        """Lo que ya esta en marcha no se cancela aqui: para cortarlo, /apagar."""
        if not cola.cancelar(buscar(id)["id"]):
            raise HTTPException(409, f"solo se cancela lo que esta en cola; este trabajo esta '{buscar(id)['estado']}'")
        return ficha(buscar(id))

    @app.post("/escenas/{id}/continuar", status_code=202, response_model=Trabajo, tags=["escenas"], summary="Seguir tras una pausa (revision=pausas)",
              responses=_errores(e404="No existe", e409="No esta en pausa"))
    def continuar(id: str):
        """La escena vuelve a la cola y sigue en la etapa siguiente a la pausa."""
        if not cola.continuar(buscar(id)["id"]):
            raise HTTPException(409, f"el trabajo no esta en pausa; esta '{buscar(id)['estado']}'")
        return ficha(buscar(id))

    @app.post("/escenas/{id}/reintentar", status_code=202, response_model=Trabajo, tags=["escenas"],
              summary="Seguir un trabajo interrumpido o con error, desde su ultima etapa completa",
              responses=_errores(e404="No existe", e409="No esta interrumpido ni con error"))
    def reintentar(id: str):
        """Repite solo lo que faltaba; los modelos ya generados se aprovechan."""
        if not cola.reintentar(buscar(id)["id"]):
            raise HTTPException(409, f"solo se reintenta lo interrumpido o con error; este trabajo esta '{buscar(id)['estado']}'")
        return ficha(buscar(id))

    @app.get("/escenas/{id}/registro", tags=["escenas"], summary="Registro completo del pipeline", response_class=FileResponse,
             responses=_errores(e404="No existe, o aun no ha empezado"))
    def registro(id: str):
        """Todo lo que el pipeline ha escrito por pantalla."""
        f = cola.registro(buscar(id))
        if not f.exists():
            raise HTTPException(404, "todavia no ha empezado")
        return FileResponse(f, media_type="text/plain; charset=utf-8")

    def entregables(id: str) -> tuple[dict, dict[str, Path]]:
        """(trabajo, archivos descargables), o error 409 si todavia no hay nada que entregar."""
        t = buscar(id)
        if t["estado"] not in CON_ARCHIVOS:
            raise HTTPException(409, f"todavia no hay resultado: el trabajo esta '{t['estado']}'")
        return t, archivos_de(cola.salida / t["nombre"])

    @app.get("/escenas/{id}/resultado", response_model=Resultado, tags=["resultado"], summary="Archivos de la escena",
             responses=_errores(e404="No existe", e409="Aun no ha terminado"))
    def resultado(id: str):
        """Lista de archivos con su tamano y su direccion de descarga."""
        t, fs = entregables(id)
        return Resultado(id=id, nombre=t["nombre"], estado=t["estado"], carpeta=str(cola.salida / t["nombre"]),
                         archivos=[Archivo(ruta=r, bytes=p.stat().st_size, url=f"/escenas/{id}/resultado/{quote(r)}") for r, p in fs.items()])

    @app.get("/escenas/{id}/resultado/{ruta:path}", tags=["resultado"], summary="Descargar un archivo", response_class=FileResponse,
             responses=_errores(e404="No existe", e409="Aun no ha terminado"))
    def descargar(id: str, ruta: str):
        """Un archivo de la lista de /resultado."""
        p = entregables(id)[1].get(ruta)                # solo lo que esta en la lista: no hay rutas que escapar
        if not p:
            raise HTTPException(404, f"'{ruta}' no esta en el resultado")
        return FileResponse(p, filename=p.name)

    @app.get("/salud", response_model=Salud, tags=["servicio"], summary="Que esta disponible en este PC")
    def salud():
        """Servicios disponibles, si hay una escena en marcha y espacio en disco."""
        bl = cfg["blender"]
        ts = cola.lista(500)
        exe = Path(bl["exe"] or "-").is_file()           # cadena vacia = no se encontro
        libre = shutil.disk_usage(cola.salida).free / 2 ** 30
        return Salud(ok=exe and libre > 5, comfyui=_http(cfg["comfyui"]["url"] + "/system_stats"),
                     lmstudio=_http(cfg["llm"]["proveedores"]["lmstudio"]["base_url"] + "/models"), blender=exe,
                     blender_abierto=_responde(bl.get("mcp_host", "127.0.0.1"), int(bl.get("mcp_puerto", 9876))),
                     ocupado=any(t["estado"] == "ejecutando" for t in ts) or not cola.libre(),
                     en_cola=sum(t["estado"] == "en_cola" for t in ts), disco_libre_gb=round(libre, 1))

    @app.post("/apagar", status_code=202, response_model=Mensaje, tags=["servicio"], summary="Apagar la API (corta la escena en marcha)",
              responses=_errores(e501="Este servidor no se puede apagar por HTTP"))
    def apagar():
        """Cierra la API de forma ordenada. La escena en marcha se corta entera; la cola se conserva para la proxima vez."""
        if not getattr(app.state, "apagar", None):
            raise HTTPException(501, "este servidor no se puede apagar por HTTP")
        app.state.apagar()
        return Mensaje(detail="apagando; si habia una escena en marcha queda como 'interrumpido'")

    app.state.cola = cola
    return app


def detener(puerto: int) -> int:
    """Apaga la API abierta en ese puerto, tras comprobar que es esta. Devuelve 0 si ya no esta abierta."""
    url = f"http://127.0.0.1:{puerto}"
    if not _responde("127.0.0.1", puerto):
        print(f"No hay ninguna API abierta en el puerto {puerto}.")
        return 0
    try:                                                # en ese puerto podria haber otro programa
        if requests.get(url + "/openapi.json", timeout=5).json()["info"]["title"] != "Escenas3D":
            raise ValueError
        requests.post(url + "/apagar", timeout=10).raise_for_status()
    except (requests.RequestException, ValueError, KeyError, TypeError):
        print(f"Lo que hay en el puerto {puerto} no es esta API, o no responde. No lo toco.")
        return 1
    fin = time.time() + 30
    while time.time() < fin:
        if not _responde("127.0.0.1", puerto):
            print("API apagada.")
            return 0
        time.sleep(.3)
    print("La API no se ha cerrado en 30 s. Cierra su ventana.")
    return 1


def main() -> int:
    """Linea de comandos: arranca el servidor, o lo detiene con --detener."""
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puerto", type=int, default=int(os.environ.get("ESCENAS3D_API_PUERTO", 8765)))
    ap.add_argument("--detener", action="store_true", help="apaga la API que este abierta en ese puerto")
    a = ap.parse_args()
    if a.detener:
        return detener(a.puerto)
    if _responde("127.0.0.1", a.puerto):
        print(f"El puerto {a.puerto} ya esta en uso. Puede que la API ya este abierta: mira http://127.0.0.1:{a.puerto}/docs\n"
              "Si es otro programa, usa  Iniciar-API.cmd --puerto 8770")
        return 1
    print(f"Escenas3D API en http://127.0.0.1:{a.puerto}  |  contrato y pruebas: http://127.0.0.1:{a.puerto}/docs  \n"
          "Para apagarla: Ctrl+C, cerrar esta ventana o Detener-API.cmd. Una escena a medias se corta y queda como interrumpida.")
    app = crear_app()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.puerto, log_level="warning", timeout_graceful_shutdown=3))
    app.state.apagar = lambda: setattr(srv, "should_exit", True)
    al_cerrar_ventana(app.state.cola.parar)
    try:
        srv.run()
    except KeyboardInterrupt:
        pass
    print("API apagada.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
