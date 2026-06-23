# Preprint draft

Scaffold for the hackathon report (scientific-paper style). Section bodies are
`\todo{...}` placeholders; substantive task/baseline prose is added after
discussion + approval (conversation.md item 6).

- `main.tex` — arXiv-style, self-contained preamble (no external `.sty`).
- `references.bib` — grows with `notes/baselines.md`.

## Build

No LaTeX toolchain locally. Options:
- Overleaf: upload `main.tex` + `references.bib` (+ figures).
- LUMI / any TeX Live: `latexmk -pdf main.tex` (figures pulled from `../figures/`).

`.latexmkrc` sends intermediates (`.aux`, `.log`, `.bbl`, `.toc`, ...) to
`build/`; the final `main.pdf` stays in `paper/`. `build/` is gitignored.
