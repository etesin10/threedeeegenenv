```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	prepare(prepare)
	analyze(analyze)
	measure(measure)
	blockout(blockout)
	objects(objects)
	materials(materials)
	assemble(assemble)
	review(review)
	export(export)
	__end__([<p>__end__</p>]):::last
	__start__ --> prepare;
	analyze --> measure;
	assemble --> review;
	blockout -. &nbsp;end&nbsp; .-> __end__;
	blockout -.-> objects;
	materials --> assemble;
	measure --> blockout;
	objects -. &nbsp;end&nbsp; .-> __end__;
	objects -.-> materials;
	prepare --> analyze;
	review -. &nbsp;end&nbsp; .-> __end__;
	review -.-> assemble;
	review -.-> export;
	export --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
