```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	preparar(preparar)
	analizar(analizar)
	medir(medir)
	maqueta(maqueta)
	objetos(objetos)
	materiales(materiales)
	ensamblar(ensamblar)
	revisar(revisar)
	exportar(exportar)
	__end__([<p>__end__</p>]):::last
	__start__ --> preparar;
	analizar --> medir;
	ensamblar --> revisar;
	maqueta -. &nbsp;fin&nbsp; .-> __end__;
	maqueta -.-> objetos;
	materiales --> ensamblar;
	medir --> maqueta;
	objetos -. &nbsp;fin&nbsp; .-> __end__;
	objetos -.-> materiales;
	preparar --> analizar;
	revisar -. &nbsp;fin&nbsp; .-> __end__;
	revisar -.-> ensamblar;
	revisar -.-> exportar;
	exportar --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
