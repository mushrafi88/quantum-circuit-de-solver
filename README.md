# quantum-circuit-de-solver

**Quantum-Circuit-Based Solution of Ordinary and Partial Differential Equations**
Mushrafi Munim Sushmit — course project, Physics 610: Quantum Optics and Quantum
Information Science, University of Tennessee, Knoxville, Fall 2026.

Code and saved results (`qoqpinn/`, `scripts/`, `results/`); the draft's LaTeX
source, figures, tables and diagrams are in `draft_paper/` .

```bash
pip install -e .
python scripts/optics_odes.py plot    # Figs. 3-5, Table 3 (drop "plot" to retrain)
python scripts/literature.py plot     # Figs. 6-8
python scripts/studies.py plot        # heat figure and the Studies section; compare -> comparison table
python tests/test_core.py
```

Rerun the training (overwrites `results/`; then rerun the `plot` commands above):

```bash
python scripts/optics_odes.py         # MS and the other architectures on the seven ODEs
python scripts/literature.py          # literature ODEs and heat-equation runs
python scripts/studies.py depth       # also: encoding, gates, noise, gradvar, heat, msplus
python scripts/studies.py noise_curves rabi   # one ODE per call: damped_rabi, photon_decay, ...
pip install -e ".[notebook]" && jupyter lab notebooks/studies.ipynb   # studies, figures inline
cd draft_paper && latexmk -pdf main.tex   # paper; diagrams: cd draft_paper/diagrams && pdflatex <name>.tex
```
