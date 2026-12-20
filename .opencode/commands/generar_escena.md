---
description: Reconstruye un escenario 3D completo (objetos separados, listo para Unreal) desde una foto o un texto
---
Genera un escenario con el flujo de este proyecto. No reimplementes nada: solo prepara la entrada y lanza el script.

Peticion del usuario: $ARGUMENTS

1. Elige un nombre corto en minusculas, sin espacios ni acentos. Si ya existe `01_entrada/<nombre>` o `salida/<nombre>`, usa otro.
2. Crea `01_entrada/<nombre>/`. Si la peticion trae la ruta de una imagen, copiala ahi como `referencia` con su misma extension.
   Si es una descripcion, guardala en `descripcion.txt`. Si la peticion esta vacia, pregunta que quiere y para.
3. Lanza la escena en una ventana aparte, una sola vez, con este comando exacto desde la carpeta del proyecto, y NO esperes a que acabe:
   `powershell -NoProfile -Command "Start-Process .\Escena.cmd -ArgumentList '--escena <nombre>'"`
4. Comprueba, una sola vez y a los 15 segundos, que existe `logs/escena_<nombre>_*.log`. Si no, di que no ha arrancado.
5. Termina aqui tu turno, sin consultar el avance: el flujo descarga tu modelo de LM Studio para usar la memoria. Responde en espanol que
   la escena esta en marcha en otra ventana, que tarda de 7 a 35 minutos y que al acabar escriba `/ver_escena <nombre>`.

Si algo falla, ensena el error y para. No cierres ningun programa ni proceso.
