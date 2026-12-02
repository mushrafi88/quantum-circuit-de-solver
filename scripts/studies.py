"""Studies for the final submission (n = 4 qubits, L = 3 layers, 3 seeds unless stated).

    python scripts/studies.py encoding   # 1  encodings from the literature
    python scripts/studies.py gates      # 2  entangler, rotation gate, encoding frequencies
    python scripts/studies.py noise      # 3  training under gate noise, evaluated with and without it
    python scripts/studies.py gradvar    # 4a gradient variance vs qubits / depth (barren plateau)
    python scripts/studies.py depth      # 4b accuracy and stall step vs depth
    python scripts/studies.py heat       # 5  heat equation, deeper circuits and longer training
    python scripts/studies.py compare    # 6  errors in each source paper's metric (after heat)
    python scripts/studies.py plot       # figures from results/study_*.csv

-> results/study_*.csv, results/study_heat.npz, draft_paper/figures/, draft_paper/tables/
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pennylane as qml

from qoqpinn.plotstyle import INK, MUTED, RESULTS, SERIES, plt, save
from qoqpinn.problems import PROBLEMS
from qoqpinn.variants import Noisy, Variant, n_params

jax.config.update("jax_enable_x64", True)
SEEDS = (0, 1, 2)
TARGETS = ("rabi", "photon_decay", "damped_rabi", "nls_soliton")
MS = (1, -1, 1, -1)

# label -> (variant, rescale input to [-pi/2, pi/2])
ENCODINGS = {
    "angle (project)":       (Variant("angle", MS), False),
    "angle, rescaled":       (Variant("angle", MS), True),
    "re-uploading":          (Variant("reupload", MS), True),
    "exponential":           (Variant("angle", (1, 2, 4, 8)), True),
    "Chebyshev":             (Variant("cheb", (1, 1, 1, 1)), True),
    "Chebyshev tower":       (Variant("cheb", (1, 2, 3, 4)), True),
}
SLIDE_ENCODINGS = ("angle (project)", "angle, rescaled", "re-uploading", "Chebyshev")  # talk
GATES = {  # one change at a time from the project's MS circuit
    "MS (XX, Rot, +-1)":     Variant(),
    "entangler CNOT":        Variant(ent="cnot"),
    "entangler CZ":          Variant(ent="cz"),
    "no entangler":          Variant(ent="none"),
    "rotations RY only":     Variant(rot="ry"),
    "rotations RX only":     Variant(rot="rx"),
    "frequencies 1,1,1,1":   Variant(coeffs=(1, 1, 1, 1)),
    "frequencies 1,2,3,4":   Variant(coeffs=(1, 2, 3, 4)),
}


def _run(rows, out, store=None, **cfg):
    from qoqpinn.solver import solve
    arch, rescale, label = cfg.pop("arch"), cfg.pop("rescale", False), cfg.pop("label")
    for name in cfg.pop("targets", TARGETS):
        for seed in SEEDS:
            r = solve(name, arch=arch, seed=seed, rescale=rescale, **cfg)
            rows.append(dict(problem=name, model=label, seed=seed, rel_l2=r["rel_l2"],
                             final_loss=r["loss"][-1], **{k: v for k, v in cfg.items()}))
            print(f"{label:22s} {name:14s} s{seed}  rel-L2 {r['rel_l2']:.2e}", flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / out, index=False)
            if store is not None:
                store[f"{name}__t"], store[f"{name}__exact"] = r["t"], r["exact"]
                store[f"{name}__{label}__{seed}__u"] = r["u"]
                np.savez(RESULTS / out.replace(".csv", ".npz"), **store)


def encoding():
    rows, store = [], {}
    for label, (v, rescale) in ENCODINGS.items():
        _run(rows, "study_encoding.csv", store, arch=v, rescale=rescale, label=label)


def gates():
    rows = []
    for label, v in GATES.items():
        n0 = len(rows)
        _run(rows, "study_gates.csv", arch=v, label=label)
        for r in rows[n0:]:
            r["n_params"] = n_params(v, 4, 3)
        pd.DataFrame(rows).to_csv(RESULTS / "study_gates.csv", index=False)


def noise(p2s=(0.0, 1e-3, 1e-2)):
    """Train on the noisy simulator; evaluate every trained model at every noise level."""
    from qoqpinn.circuits import make_model
    from qoqpinn.solver import read_out, solve
    rows = []
    for name in ("rabi", "damped_rabi", "nls_soliton"):
        p = PROBLEMS[name]
        evals = {q: jax.jit(jax.vmap(make_model(Noisy(q), 4, 3) if q else make_model("ms", 4, 3),
                                     in_axes=(0, None))) for q in p2s}
        for p_train in p2s:
            for seed in SEEDS:
                r = solve(name, arch=Noisy(p_train) if p_train else "ms", seed=seed, iterations=2000)
                t = jnp.asarray(r["t"])
                for p_eval, f in evals.items():
                    u = read_out(np.asarray(f(t, jnp.asarray(r["weights"]))), p["band"])
                    rel = float(np.linalg.norm(u - r["exact"]) / np.linalg.norm(r["exact"]))
                    rows.append(dict(problem=name, p_train=p_train, p_eval=p_eval, seed=seed, rel_l2=rel))
                print(f"{name:12s} train p2={p_train:g} s{seed}  " +
                      "  ".join(f"eval {r_['p_eval']:g}: {r_['rel_l2']:.2e}" for r_ in rows[-len(p2s):]), flush=True)
                pd.DataFrame(rows).to_csv(RESULTS / "study_noise.csv", index=False)


def noise_curves(name="rabi", p2s=(0.0, 1e-3, 1e-2), seed=0):
    """Predicted curves for the noise figure: circuits trained at p2 = 0 and 1e-2,
    each run at every noise level.  -> results/study_noise_curves[_<name>].npz"""
    from qoqpinn.circuits import make_model
    from qoqpinn.solver import read_out, solve
    p = PROBLEMS[name]
    evals = {q: jax.jit(jax.vmap(make_model(Noisy(q), 4, 3) if q else make_model("ms", 4, 3),
                                 in_axes=(0, None))) for q in p2s}
    store = {}
    for p_train in (0.0, 1e-2):
        r = solve(name, arch=Noisy(p_train) if p_train else "ms", seed=seed, iterations=2000)
        store["t"], store["exact"] = r["t"], r["exact"]
        for p_eval, f in evals.items():
            u = read_out(np.asarray(f(jnp.asarray(r["t"]), jnp.asarray(r["weights"]))), p["band"])
            store[f"train{p_train:g}__eval{p_eval:g}"] = u
            print(f"train {p_train:g} eval {p_eval:g}: rel-L2 "
                  f"{np.linalg.norm(u - r['exact']) / np.linalg.norm(r['exact']):.2e}", flush=True)
    np.savez(RESULTS / ("study_noise_curves.npz" if name == "rabi" else f"study_noise_curves_{name}.npz"), **store)


def gradvar(n_draws=200):
    """Var of d<O>/d theta_1 over random weights (McClean et al. 2018; Cerezo et al. 2021).
    O = Z_0 (local, as used for training) or Z_0 Z_1 ... Z_{n-1} (global)."""
    rows = []
    for n in range(2, 11):
        for L, depth in ((3, "L = 3"), (2 * n, "L = 2n")):
            for obs in ("local", "global"):
                dev = qml.device("default.qubit", wires=n)

                @qml.qnode(dev, interface="jax")
                def f(w, n=n, L=L, obs=obs):
                    for q in range(n):
                        qml.RY((-1) ** q * 0.5, wires=q)
                    for l in range(L):
                        for q in range(n):
                            qml.Rot(*w[l, 3 * q:3 * q + 3], wires=q)
                        for e in range(n - 1):
                            qml.IsingXX(w[l, 3 * n + e], wires=[e, e + 1])
                    op = qml.PauliZ(0)
                    if obs == "global":
                        for q in range(1, n):
                            op = op @ qml.PauliZ(q)
                    return qml.expval(op)

                g = jax.jit(jax.vmap(jax.grad(f)))
                for init, (lo, hi) in (("uniform [0, 2pi)", (0, 2 * np.pi)), ("small [-0.1, 0.1]", (-0.1, 0.1))):
                    w = np.random.default_rng(n).uniform(lo, hi, (n_draws, L, 4 * n - 1))
                    d = np.asarray(g(jnp.asarray(w)))[:, 0, 1]      # RY angle of the first Rot on qubit 0
                    rows.append(dict(n=n, depth=depth, L=L, obs=obs, init=init, var=float(d.var())))
                    print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "study_gradvar.csv", index=False)


def depth():
    from qoqpinn.solver import solve
    rows, store = [], {}
    for L in (1, 2, 3, 4, 6, 8):
        for name in ("damped_rabi", "nls_soliton"):
            for seed in SEEDS:
                r = solve(name, arch="ms", n_layers=L, seed=seed, iterations=4000)
                loss = np.minimum.accumulate(r["loss"])
                # stall step: last step at which the best loss improved by >= 1 % over the previous 200 steps
                gain = loss[:-200] / loss[200:] - 1
                stall = int(np.nonzero(gain >= 0.01)[0].max() + 200) if (gain >= 0.01).any() else 0
                rows.append(dict(problem=name, L=L, seed=seed, rel_l2=r["rel_l2"], final_loss=r["loss"][-1],
                                 n_params=L * (4 * 4 - 1), stall_step=stall))
                store[f"{name}__L{L}__{seed}__loss"] = r["loss"]
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(RESULTS / "study_depth.csv", index=False)
                np.savez(RESULTS / "study_depth.npz", **store)


def heat():
    from qoqpinn.pde import solve_pde
    rows, store = [], {}
    for L, it in ((3, 2000), (5, 6000)):          # baseline vs deeper + longer (best of heat_sweep)
        for seed in SEEDS:
            r = solve_pde("heat", n_layers=L, iterations=it, seed=seed, condition_weight=10.0)
            e = r["u"] - r["ref"]
            rows.append(dict(L=L, iterations=it, seed=seed, rel_l2=r["rel_l2"], rmse=float(np.sqrt(np.mean(e ** 2))),
                             mae=float(np.mean(np.abs(e))), linf=float(np.abs(e).max()), final_loss=r["loss"][-1]))
            for k in ("u", "ref", "x", "t", "loss"):
                store[f"L{L}_it{it}__{seed}__{k}"] = r[k]
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / "study_heat.csv", index=False)
            np.savez(RESULTS / "study_heat.npz", **store)


# ── MS+: the winning choice of every part combined ─────────────────────────────
MSPLUS = {  # label -> (variant, rescale)
    "MS": (Variant(), False),
    "MS+ (re-upload)": (Variant("reupload", MS), True),
    "MS+ (re-upload, exponential)": (Variant("reupload", (1, 2, 4, 8)), True),
}
OPTICS = ("rabi", "damped_rabi", "photon_decay", "two_photon_absorption", "hermite_gauss",
          "kerr_oscillator", "nls_soliton")


def msplus(which="all"):
    """Combined circuit vs MS.  Optics ODEs as in the main benchmark (raw input for MS,
    condition weight 1); literature ODEs as in scripts/literature.py (rescaled, weight 10).
    Problems not used in the one-part studies are held out (held_out = True)."""
    from qoqpinn.problems import LITERATURE
    from qoqpinn.solver import solve
    out = RESULTS / f"study_msplus_{which}.csv"
    rows, store = [], {}
    sets = {"optics": [(n, PROBLEMS[n], 1.0) for n in OPTICS],
            "literature": [(n, p, 10.0) for n, p in LITERATURE.items()]}
    for set_name, probs in sets.items():
        if which not in ("all", set_name):
            continue
        for label, (v, rescale) in MSPLUS.items():
            for name, prob, wc in probs:
                for seed in SEEDS:
                    r = solve(prob, arch=v, seed=seed, rescale=rescale or set_name == "literature",
                              condition_weight=wc)
                    rows.append(dict(set=set_name, problem=name, held_out=name not in TARGETS, model=label,
                                     seed=seed, rel_l2=r["rel_l2"], final_loss=r["loss"][-1]))
                    store[f"{name}__t"] = r["t"]
                    store[f"{name}__{label}__{seed}__u"] = r["u"]
                    store[f"{name}__{label}__{seed}__w"] = r["weights"]
                    print(f"{label:30s} {name:22s} s{seed}  rel-L2 {r['rel_l2']:.2e}", flush=True)
                    pd.DataFrame(rows).to_csv(out, index=False)
                    np.savez(out.with_suffix(".npz"), **store)


# ── figures ──────────────────────────────────────────────────────────────────

LABELS = {n: PROBLEMS[n]["label"] for n in TARGETS}


SPECTRA = {  # label -> (coeffs, uploads, chebyshev)
    "angle (project)": ((1, -1, 1, -1), 1, False),
    "re-uploading": ((1, -1, 1, -1), 3, False),
    "exponential": ((1, 2, 4, 8), 1, False),
    "frequencies 1,2,3,4": ((1, 2, 3, 4), 1, False),
    "Chebyshev": ((1, 1, 1, 1), 1, True),
    "Chebyshev tower": ((1, 2, 3, 4), 1, True),
}


def spectrum(coeffs, uploads=1, cheb=False):
    """Frequencies f can contain (Schuld et al. 2021): R_Y(c x) has generator eigenvalues
    +-c/2, so f is a sum of e^{i w x} with w = sum_w c_w m_w, |m_w| <= uploads.
    For R_Y(2 c arccos x) the same holds in arccos x, with frequencies 2 sum c_w m_w."""
    om = {0}
    for c in coeffs:
        om = {o + c * m for o in om for m in range(-uploads, uploads + 1)}
    return sorted({abs(2 * o if cheb else o) for o in om})


def _fmt(v):
    m, e = f"{v:.0e}".split("e")
    return f"{m}e{int(e)}"


def _heatmap(ax, df, order, groups=()):
    """Rows: variants, columns: problems.  Number = median relative L2 error;
    colour = log10(error / error of the first row), blue better, red worse."""
    import matplotlib.colors as mc
    m = df.groupby(["model", "problem"]).rel_l2.median().unstack().loc[order, list(TARGETS)]
    r = np.log10(m.values / m.values[0])
    im = ax.imshow(np.clip(r, -4, 4), cmap="RdBu_r", norm=mc.Normalize(-4, 4), aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, _fmt(m.values[i, j]), ha="center", va="center", fontsize=7.5,
                    color="white" if abs(r[i, j]) > 2.5 else INK,
                    fontweight="bold" if i == 0 else None)
    ax.set_xticks(range(len(TARGETS)), [LABELS[n].replace(" oscillation", "").replace("cavity ", "")
                                         for n in TARGETS], fontsize=8)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for y in groups:
        ax.axhline(y, color="white", lw=3)
    return im


def _ratio_bar(fig, im, ax):
    cb = fig.colorbar(im, ax=ax, shrink=0.9, ticks=[-4, -2, 0, 2, 4])
    cb.ax.set_yticklabels([r"$10^4\times$ better", r"$100\times$", "same as\nfirst row", r"$100\times$", r"$10^4\times$ worse"],
                          fontsize=7)


def plot():
    if (RESULTS / "study_encoding.csv").exists():
        fig, ax = plt.subplots(figsize=(6.4, 2.9))
        im = _heatmap(ax, pd.read_csv(RESULTS / "study_encoding.csv"), list(ENCODINGS), groups=(0.5,))
        _ratio_bar(fig, im, ax)
        save(fig, "fig_study_encoding")
    if (RESULTS / "study_gates.csv").exists():
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        im = _heatmap(ax, pd.read_csv(RESULTS / "study_gates.csv"), list(GATES), groups=(0.5, 3.5, 5.5))
        _ratio_bar(fig, im, ax)
        save(fig, "fig_study_gates")
    ms_odes_figure()
    spectrum_figure()
    basis_figure()
    encoding_bars_figure()
    gates_bars_figure()
    param_shift_figure()
    variant_table()
    part_tables()
    if list(RESULTS.glob("study_msplus_*.csv")):
        msplus_figure()
    if (RESULTS / "study_encoding.npz").exists():
        curves_figure()
        curves_figure(labels=SLIDE_ENCODINGS, out="fig_study_curves_short")
        curves_figure("nls_soliton", SLIDE_ENCODINGS, "fig_study_curves_short_nls", "x", "u(x)")
    if (RESULTS / "study_noise.csv").exists():
        noise_figure()
    if (RESULTS / "study_noise_curves.npz").exists():
        noise_curves_figure()
        noise_curves_all_figure()
    if (RESULTS / "study_gradvar.csv").exists():
        gradvar_figure()
    if (RESULTS / "study_depth.csv").exists():
        depth_figure()
    heat_points_figure()
    if (RESULTS / "study_heat.csv").exists():
        heat_figure()


def _tex(v):
    m, e = f"{v:.0e}".split("e")
    return f"$10^{{{int(e)}}}$" if m == "1" else f"${m}\\times10^{{{int(e)}}}$"


def part_tables():
    """One small table per circuit part (slides): median error per problem;
    bold = at least 3x better than the baseline (first row)."""
    enc = pd.read_csv(RESULTS / "study_encoding.csv").groupby(["model", "problem"]).rel_l2.median()
    gat = pd.read_csv(RESULTS / "study_gates.csv").groupby(["model", "problem"]).rel_l2.median()
    B = "MS (XX, Rot, +-1)"
    parts = {
        "part1": ("frequencies", [
            (r"$R_Y(\pm x)$ \hfill baseline", gat, B, 5),
            (r"$R_Y(x)$, coefficients $1,1,1,1$", gat, "frequencies 1,1,1,1", 5),
            (r"$R_Y((w{+}1)x)$, coefficients $1,2,3,4$", gat, "frequencies 1,2,3,4", 11),
            (r"input rescaled to $[-\tfrac\pi2,\tfrac\pi2]$", enc, "angle, rescaled", 5),
            (r"re-uploading, every layer$^\ast$", enc, "re-uploading", 13),
            (r"exponential $R_Y(2^w x)^\ast$", enc, "exponential", 16),
            (r"Chebyshev $R_Y(2\arccos x)^\ast$", enc, "Chebyshev", 5),
            (r"Chebyshev tower$^\ast$", enc, "Chebyshev tower", 11)]),
        "part1_short": ("frequencies", [            # slides: the four encodings of the talk
            (r"angle $R_Y(\pm x)$, once \hfill baseline", gat, B, 5),
            (r"rescaled input $\tilde x$", enc, "angle, rescaled", 5),
            (r"re-uploading $R_Y(\pm\tilde x)$, every layer", enc, "re-uploading", 13),
            (r"Chebyshev $R_Y(2\arccos y)$", enc, "Chebyshev", 5)]),
        "part2": ("weights", [
            (r"Rot $=R_ZR_YR_Z$ \hfill baseline", gat, B, n_params(Variant(), 4, 3)),
            (r"$R_Y$ only", gat, "rotations RY only", n_params(Variant(rot="ry"), 4, 3)),
            (r"$R_X$ only", gat, "rotations RX only", n_params(Variant(rot="rx"), 4, 3))]),
        "part3": ("weights", [
            (r"$XX(\vartheta)$ \hfill baseline", gat, B, n_params(Variant(), 4, 3)),
            (r"CNOT", gat, "entangler CNOT", n_params(Variant(ent="cnot"), 4, 3)),
            (r"CZ", gat, "entangler CZ", n_params(Variant(ent="cz"), 4, 3)),
            (r"none", gat, "no entangler", n_params(Variant(ent="none"), 4, 3))]),
    }
    heads = [LABELS[n].replace(" oscillation", "").replace("cavity ", "").replace(" bright", "") for n in TARGETS]
    for key, (extra, rows) in parts.items():
        vals = np.array([[src[(m, t)] for t in TARGETS] for _, src, m, _ in rows])
        lines = []
        for (lab, _, _, k), v in zip(rows, vals):
            cells = [("{\\boldmath %s}" % _tex(x)) if x < vals[0, j] / 3 else _tex(x) for j, x in enumerate(v)]
            lines.append(" & ".join([lab, str(k)] + cells) + r" \\")
        lines.insert(1, r"\midrule")
        (RESULTS.parent / "draft_paper" / "tables" / f"{key}.tex").write_text(
            "\\begin{tabular}{@{}lr" + "c" * len(TARGETS) + "@{}}\n\\toprule\n"
            + " & ".join(["", extra] + heads) + r" \\" + "\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def ms_odes_figure():
    """The MS circuit on the seven optics ODEs: exact vs lowest-training-loss seed."""
    d, st = pd.read_csv(RESULTS / "optics_odes.csv"), np.load(RESULTS / "optics_odes.npz")
    fig, axes = plt.subplots(2, 4, figsize=(8.4, 3.9))
    for ax, name in zip(axes.flat, OPTICS):
        g = d[(d.problem == name) & (d.arch == "ms")]
        r = g.loc[g.final_loss.idxmin()]
        t = st[f"{name}__t"]
        ax.plot(t, PROBLEMS[name]["exact"](t), color=INK, lw=2.4, alpha=0.3, label="exact")
        ax.plot(t, st[f"{name}__ms__{int(r.seed)}__u"], color=SERIES[0], lw=1.3, ls="--", label="MS circuit")
        ax.set_title(f"{PROBLEMS[name]['label']}\nerror {_fmt(r.rel_l2)}", fontsize=7.5)
        ax.tick_params(labelsize=7)
    axes.flat[-1].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, loc="center", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_ms_odes")


def param_shift_figure(name="fig_param_shift"):
    """Finite difference vs parameter shift on f(phi) = <Z> after a rotation, a sinusoid in phi."""
    phi = np.linspace(-np.pi, 2 * np.pi, 400)
    f = lambda p: 0.15 + 0.7 * np.cos(p - 1.9)
    df = lambda p: -0.7 * np.sin(p - 1.9)
    p0, h = 0.75, 0.45
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax in axs:
        ax.plot(phi, f(phi), color="0.2", lw=1.2)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_ylim(-0.75, 1.15); ax.set_xlabel(r"gate angle $\phi$", fontsize=12)
    ax = axs[0]
    red = SERIES[1]
    ax.plot([p0, p0 + h], [f(p0), f(p0 + h)], "o-", color=red, ms=6, lw=2)
    for q, lab, ha in ((p0, r"$\phi$ ", "right"), (p0 + h, r" $\phi{+}h$", "left")):
        ax.plot([q, q], [-0.75, f(q)], ":", color="0.5", lw=0.8)
        ax.text(q, -0.72, lab, ha=ha, va="bottom", fontsize=12)
    ax = axs[1]
    grn = "#2e7d32"
    for q, lab, ha in ((p0 - np.pi / 2, r"$\phi-\pi/2$ ", "right"), (p0 + np.pi / 2, r" $\phi+\pi/2$", "left")):
        ax.plot([q, q], [-0.75, f(q)], ":", color="0.5", lw=0.8)
        ax.plot(q, f(q), "o", color=grn, ms=7)
        ax.text(q, -0.72, lab, ha=ha, va="bottom", fontsize=12)
    t = np.linspace(p0 - 0.9, p0 + 0.9, 2)
    ax.plot(t, f(p0) + df(p0) * (t - p0), color=grn, lw=2)
    ax.plot(p0, f(p0), "o", color="white", mec=grn, ms=6)
    ax.plot([p0, p0], [-0.75, f(p0)], ":", color="0.5", lw=0.8)
    ax.text(p0, -0.72, r"$\phi$", ha="center", va="bottom", fontsize=12)
    save(fig, name)


_PNAMES = {"rabi": "Rabi", "photon_decay": "photon decay", "damped_rabi": "damped Rabi", "nls_soliton": "NLS soliton"}


def _bars(ax, d, models, colors, legend_y=1.15):
    """Median error per model and problem (bars), seed range (whiskers), log scale."""
    w = 0.8 / len(models)
    for k, ((m, lab), c) in enumerate(zip(models.items(), colors)):
        g = d[d.model == m].groupby("problem").rel_l2
        med, lo, hi = (np.array([getattr(g, f)()[p] for p in TARGETS]) for f in ("median", "min", "max"))
        x = np.arange(len(TARGETS)) + (k - (len(models) - 1) / 2) * w
        ax.bar(x, med, w, color=c, label=lab, zorder=2)
        ax.errorbar(x, med, yerr=[med - lo, hi - med], fmt="none", ecolor="0.25", lw=0.8, capsize=2, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(range(len(TARGETS)), [_PNAMES[p] for p in TARGETS])
    ax.set_ylabel(r"relative $L^2$ error", fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(models), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, legend_y), frameon=False)


def encoding_bars_figure(name="fig_study_encoding_bars"):
    """Slides: the four encodings."""
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    _bars(ax, pd.read_csv(RESULTS / "study_encoding.csv"),
          {"angle (project)": "angle (baseline)", "angle, rescaled": "rescaled input",
           "re-uploading": "re-uploading", "Chebyshev": "Chebyshev"},
          ["0.6", SERIES[0], SERIES[2], SERIES[1]])
    save(fig, name)


def gates_bars_figure(name="fig_study_gates_bars"):
    """Slides: rotation gates (top) and entangler (bottom)."""
    d = pd.read_csv(RESULTS / "study_gates.csv")
    B = "MS (XX, Rot, +-1)"
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 4.6))
    _bars(a, d, {B: r"Rot $=R_ZR_YR_Z$ (baseline)", "rotations RY only": r"$R_Y$ only",
                 "rotations RX only": r"$R_X$ only"}, ["0.6", SERIES[0], SERIES[2]], 1.2)
    _bars(b, d, {B: r"$XX(\vartheta)$ (baseline)", "entangler CNOT": "CNOT", "entangler CZ": "CZ",
                 "no entangler": "none"}, ["0.6", SERIES[0], SERIES[2], SERIES[1]], 1.2)
    fig.tight_layout(h_pad=2.0)
    save(fig, name)


def basis_figure(name="fig_study_spectrum_short"):
    """Building blocks each encoding gives the circuit, on the rescaled input x~ in [-pi/2, pi/2]:
    the output is a weighted sum of these curves (and the matching sines)."""
    xt = np.linspace(-np.pi / 2, np.pi / 2, 400)
    y = 0.95 * xt / (np.pi / 2)
    panels = [
        ("encode once", spectrum(MS), lambda k: np.cos(k * xt), r"$\cos\omega\tilde x$"),
        ("re-uploading", spectrum(MS, 3), lambda k: np.cos(k * xt), r"$\cos\omega\tilde x$"),
        ("Chebyshev", spectrum((1, 1, 1, 1), 1, True), lambda k: np.cos(k * np.arccos(y)), r"$T_k(y)$"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.1), sharey=True)
    for ax, (title, ks, f, lab) in zip(axs, panels):
        for k in ks[:-1]:
            ax.plot(xt, f(k), color=SERIES[0], lw=0.6, alpha=0.35)
        ax.plot(xt, f(ks[-1]), color=SERIES[1], lw=1.4)
        sym = "k" if title == "Chebyshev" else r"\omega"
        ax.set_title(f"{title}: {len(ks)} curves\n{lab}, ${sym}={','.join(map(str, ks)) if len(ks) < 7 else f'0,1,...,{ks[-1]}'}$",
                     fontsize=7)
        ax.set_xlabel(r"$\tilde x$")
        ax.set_xticks([-np.pi / 2, 0, np.pi / 2], [r"$-\pi/2$", "0", r"$\pi/2$"])
        ax.grid(False)
    axs[0].set_ylabel("building block")
    save(fig, name)


def spectrum_figure(keys=None, name="fig_study_spectrum"):
    spec = {k: SPECTRA[k] for k in (keys or SPECTRA)}
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(spec) + 0.8))
    for i, (label, (c, up, cheb)) in enumerate(spec.items()):
        w = spectrum(c, up, cheb)
        ax.plot(w, [i] * len(w), "s" if cheb else "o", color=SERIES[1] if cheb else SERIES[0], ms=4)
        ax.text(max(w) + 0.5, i, f"{len(w)}", va="center", fontsize=7, color=MUTED)
    ax.set_yticks(range(len(spec)), list(spec), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r"frequencies available: $e^{i\omega x}$ (circles), $e^{i\omega\arccos x}$ (squares)"
                  if any(v[2] for v in spec.values()) else r"frequencies $\omega$ available in $e^{i\omega x}$")
    ax.grid(axis="y", visible=False)
    save(fig, name)


def variant_table():
    """Every variant: the part it changes (slot of Fig. study_slots), gates, parameters, spectrum."""
    def om(c, up=1, cheb=False):
        w = spectrum(c, up, cheb)
        return f"0--{max(w)}" + (r" in $\arccos x$" if cheb else "") + f" ({len(w)})"
    msv = Variant()
    rows = [
        ("baseline (MS)", "--", r"$R_Y(\pm x)$ once, Rot, $XX$ chain, $\langle Z_0\rangle$", n_params(msv, 4, 3), om(MS)),
        ("angle, rescaled", "1", r"input mapped to $[-\pi/2,\pi/2]$", 45, om(MS)),
        ("re-uploading", "1", r"$R_Y(\pm x)$ before every layer", 45, om(MS, 3)),
        ("exponential", "1", r"$R_Y(2^{w}x)$, $w=0..3$", 45, om((1, 2, 4, 8))),
        ("Chebyshev", "1", r"$R_Y(2\arccos x)$", 45, om((1, 1, 1, 1), 1, True)),
        ("Chebyshev tower", "1", r"$R_Y(2(w{+}1)\arccos x)$", 45, om((1, 2, 3, 4), 1, True)),
        ("frequencies 1,1,1,1", "1", r"$R_Y(x)$ on all qubits", 45, om((1, 1, 1, 1))),
        ("frequencies 1,2,3,4", "1", r"$R_Y((w{+}1)x)$", 45, om((1, 2, 3, 4))),
        ("rotations $R_Y$ / $R_X$ only", "2", r"one rotation per qubit instead of Rot", n_params(Variant(rot="ry"), 4, 3), om(MS)),
        ("entangler CNOT / CZ", "3", r"fixed CNOT or CZ chain", n_params(Variant(ent="cnot"), 4, 3), om(MS)),
        ("no entangler", "3", r"no two-qubit gates", n_params(Variant(ent="none"), 4, 3), om(MS)),
        ("noise $p_2$", "all", r"depolarizing $p_2$ (2q), $p_2/10$ (1q), read-out flip $p_2$", 45, om(MS)),
        ("global observable", "4", r"$\langle Z_0Z_1\cdots Z_{n-1}\rangle$ (gradient study)", 45, om(MS)),
    ]
    (RESULTS.parent / "draft_paper" / "tables" / "study_variants.tex").write_text(
        "\\begin{tabular}{lllrl}\n\\toprule\n"
        "variant & part & change & params & frequencies (count) \\\\\n\\midrule\n"
        + "\n".join(f"{a} & {b} & {c} & {d} & {e} \\\\" for a, b, c, d, e in rows)
        + "\n\\bottomrule\n\\end{tabular}\n")


def curves_figure(name="damped_rabi", labels=None, out="fig_study_curves", xlab="t", ylab="P(t)"):
    st, d = np.load(RESULTS / "study_encoding.npz"), pd.read_csv(RESULTS / "study_encoding.csv")
    t, ex = st[f"{name}__t"], st[f"{name}__exact"]
    labels = list(labels or ENCODINGS)
    fig, axes = plt.subplots(2, len(labels) // 2, figsize=(2.4 * len(labels) // 2, 3.8), sharex=True, sharey=True)
    for ax, label in zip(axes.flat, labels):
        g = d[(d.problem == name) & (d.model == label)]
        r = g.sort_values("final_loss").iloc[0]                    # lowest training loss
        ax.plot(t, ex, color=INK, lw=2.2, label="exact")
        ax.plot(t, st[f"{name}__{label}__{int(r.seed)}__u"], color=SERIES[1], lw=1.4, ls="--", label="circuit")
        ax.set_title(f"{label}\nerror {_fmt(r.rel_l2)}", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel(xlab)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylab)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, out)


def noise_figure():
    import matplotlib.colors as mc
    d = pd.read_csv(RESULTS / "study_noise.csv")
    probs = list(dict.fromkeys(d.problem))
    fig, axes = plt.subplots(1, len(probs), figsize=(7.4, 2.6))
    for ax, name in zip(axes, probs):
        g = d[d.problem == name].groupby(["p_train", "p_eval"]).rel_l2.median().unstack()
        im = ax.imshow(g.values, cmap="cividis_r", norm=mc.LogNorm(1e-9, 1))
        for i in range(3):
            for j in range(3):
                v = g.values[i, j]
                ax.text(j, i, _fmt(v), ha="center", va="center", fontsize=7.5,
                        color="white" if v > 1e-3 else INK, fontweight="bold" if i == j else None)
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=SERIES[1], lw=1.6))
        lab = [f"{v:g}" for v in g.columns]
        ax.set_xticks(range(3), lab); ax.set_yticks(range(3), lab)
        ax.set_xlabel("$p_2$ of the device")
        ax.set_title(PROBLEMS[name]["label"], fontsize=8)
        ax.grid(False); ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("$p_2$ during training")
    fig.tight_layout()
    save(fig, "fig_study_noise")


def noise_curves_figure():
    """Rabi curves: trained without noise / at p2 = 1e-2, each run with and without noise."""
    st = np.load(RESULTS / "study_noise_curves.npz")
    t, ex = st["t"], st["exact"]
    err = lambda u: np.linalg.norm(u - ex) / np.linalg.norm(ex)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, p_train, title in zip(axes, ("0", "0.01"), ("trained without noise", r"trained with noise $p_2=10^{-2}$")):
        ax.plot(t, ex, color=INK, lw=2.4, alpha=0.3, label="exact")
        for p_eval, c, ls, lab in (("0", SERIES[0], "-", "noise-free device"),
                                   ("0.01", SERIES[1], "--", r"noisy device, $p_2=10^{-2}$")):
            u = st[f"train{p_train}__eval{p_eval}"]
            ax.plot(t, u, color=c, ls=ls, lw=1.5, label=f"{lab} (error {_fmt(err(u))})")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("t")
        ax.set_ylim(-0.12, 1.75)
        ax.legend(fontsize=6.5, loc="upper center", ncol=1, frameon=False)
    axes[0].set_ylabel("Rabi $P(t)$")
    fig.tight_layout()
    save(fig, "fig_study_noise_curves")


def noise_curves_all_figure():
    """All seven optics ODEs on a noisy device (p2 = 1e-2): circuit trained without noise
    vs trained with the same noise."""
    fig, axes = plt.subplots(2, 4, figsize=(8.6, 4.4))
    for ax, name in zip(axes.flat, OPTICS):
        f = RESULTS / ("study_noise_curves.npz" if name == "rabi" else f"study_noise_curves_{name}.npz")
        if not f.exists():
            ax.set_visible(False)
            continue
        st = np.load(f)
        t, ex = st["t"], st["exact"]
        err = lambda u: np.linalg.norm(u - ex) / np.linalg.norm(ex)
        u0, u1 = st["train0__eval0.01"], st["train0.01__eval0.01"]
        ax.plot(t, ex, color=INK, lw=2.4, alpha=0.3, label="exact")
        ax.plot(t, u0, color=SERIES[1], lw=1.3, ls="--", label="trained without noise")
        ax.plot(t, u1, color=SERIES[0], lw=1.3, label="trained with noise")
        lo, hi = ex.min(), ex.max()
        pad = 0.25 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{PROBLEMS[name]['label']}\nerror {_fmt(err(u0))} $\\to$ {_fmt(err(u1))}", fontsize=7.5)
        ax.tick_params(labelsize=7)
    axes.flat[-1].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, loc="center", fontsize=8.5, title="device noise $p_2=10^{-2}$", title_fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_study_noise_all")


def gradvar_figure():
    gv = pd.read_csv(RESULTS / "study_gradvar.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, init, title in zip(axes, ("uniform [0, 2pi)", "small [-0.1, 0.1]"),
                               (r"random initial angles in $[0,2\pi)$", r"small initial angles in $[-0.1,0.1]$ (ours)")):
        for obs, c, lab in (("local", SERIES[0], r"local $Z_0$ (ours)"), ("global", SERIES[1], r"global $Z^{\otimes n}$")):
            for depth_, ls in (("L = 3", "-"), ("L = 2n", "--")):
                g = gv[(gv.init == init) & (gv.depth == depth_) & (gv.obs == obs)]
                ax.semilogy(g.n, g["var"], ls, marker="o", color=c, ms=3, label=f"{lab}, {depth_}")
        ax.set_xlabel("qubits $n$")
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel(r"Var $\partial\langle O\rangle/\partial\theta_1$")
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    save(fig, "fig_study_gradvar")


def depth_figure():
    dp = pd.read_csv(RESULTS / "study_depth.csv")
    st = np.load(RESULTS / "study_depth.npz") if (RESULTS / "study_depth.npz").exists() else None
    probs = ("damped_rabi", "nls_soliton")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for ax, name in zip(axes[:2], probs):
        for c, L in zip(plt.cm.viridis(np.linspace(0, 0.85, 4)), (1, 2, 3, 8)):
            g = dp[(dp.problem == name) & (dp.L == L)]
            s = int(g.sort_values("final_loss").seed.iloc[0])
            ax.semilogy(np.minimum.accumulate(st[f"{name}__L{L}__{s}__loss"]), color=c, lw=1.2, label=f"L = {L}")
            ax.axvline(g[g.seed == s].stall_step.iloc[0], color=c, lw=0.7, ls=":")
        ax.set_xlabel("training step")
        ax.set_title(PROBLEMS[name]["label"], fontsize=8)
    axes[0].set_ylabel("best loss so far")
    axes[0].legend(fontsize=7)
    ax = axes[2]
    for c, name in zip((SERIES[2], INK), probs):
        g = dp[dp.problem == name].groupby("L").rel_l2
        ax.fill_between(g.median().index, g.min(), g.max(), color=c, alpha=0.15, lw=0)
        ax.semilogy(g.median().index, g.median(), "o-", color=c, label=PROBLEMS[name]["label"])
    ax.set_xlabel("layers $L$")
    ax.set_xticks((1, 2, 3, 4, 6, 8))
    ax.set_ylabel("relative $L^2$ error")
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    save(fig, "fig_study_depth")


def heat_points_figure(nx=24, nt=12, n_init=40):
    """Where the heat-equation loss is evaluated (same grids as qoqpinn.pde.solve_pde)."""
    from qoqpinn.pde import PDES, heat_reference
    (x0, x1), (t0, t1) = PDES["heat"]["x"], PDES["heat"]["t"]
    gx, gt = np.meshgrid(np.linspace(x0, x1, nx + 2)[1:-1], np.linspace(t0, t1, nt + 1)[1:])
    tb = np.linspace(t0, t1, nt + 1)[1:]
    ex, et = np.meshgrid(np.linspace(x0, x1, 161), np.linspace(t0, t1, 81))
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.imshow(heat_reference(ex, et), origin="lower", extent=(x0, x1, t0, t1), aspect="auto",
              cmap="Greys", alpha=0.35)
    ax.plot(gx.ravel(), gt.ravel(), ".", color=SERIES[0], ms=3, label=f"interior: residual ({nx}$\\times${nt})")
    ax.plot(np.linspace(x0, x1, n_init), np.full(n_init, t0), "o", color=SERIES[1], ms=3.5,
            label=f"initial $T(x,0)$ ({n_init})")
    ax.plot(np.r_[np.full(nt, x0), np.full(nt, x1)], np.r_[tb, tb], "s", color=SERIES[2], ms=3.5,
            label=f"boundary $T(\\pm\\pi/2,t)=0$ ({2 * nt})")
    ax.set_xlim(x0 - 0.12, x1 + 0.12); ax.set_ylim(t0 - 0.025, t1 + 0.02)
    ax.set_xlabel("x"); ax.set_ylabel("t"); ax.grid(False)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.3), ncol=1)
    save(fig, "fig_heat_points")


def heat_figure():
    from matplotlib.gridspec import GridSpec
    d = pd.read_csv(RESULTS / "study_heat.csv")
    st = np.load(RESULTS / "study_heat.npz")
    best = d.groupby(["L", "iterations"]).rel_l2.median().idxmin()
    g = d[(d.L == best[0]) & (d.iterations == best[1])]
    s = int(g.sort_values("final_loss").seed.iloc[0])          # lowest training loss, no reference used
    key = f"L{best[0]}_it{best[1]}__{s}__"
    x, t, u, ref = (st[key + k] for k in ("x", "t", "u", "ref"))
    fig = plt.figure(figsize=(9.6, 5.6))
    gs = GridSpec(2, 3, figure=fig)
    ext = (x.min(), x.max(), t.min(), t.max())
    vmax = np.abs(ref).max()
    for j, (data, title) in enumerate(((ref, "reference"), (u, f"circuit, L = {best[0]}, {best[1]} steps"))):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(data, origin="lower", extent=ext, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"heat equation: {title}", fontsize=8)
        ax.set_xlabel("x"); ax.set_ylabel("t"); ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85)
    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(np.abs(u - ref), origin="lower", extent=ext, aspect="auto", cmap="Blues")
    ax.set_title("|error|", fontsize=8); ax.set_xlabel("x"); ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85)
    ax = fig.add_subplot(gs[1, :2])
    for c, r in zip(plt.cm.viridis(np.linspace(0, 0.85, 4)), np.linspace(0, t.shape[0] - 1, 4).round().astype(int)):
        ax.plot(x[r], ref[r], color=c, lw=1.8, label=f"t = {t[r, 0]:.2f}")
        ax.plot(x[r], u[r], color=c, lw=1.2, ls="--")
    ax.set_xlabel("x"); ax.set_ylabel("T"); ax.legend(fontsize=7)
    ax.set_title("slices: reference (solid), circuit (dashed)", fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    for c, (cfg, h) in zip(SERIES + [INK], d.groupby(["L", "iterations"])):
        k = f"L{cfg[0]}_it{cfg[1]}__{int(h.sort_values('final_loss').seed.iloc[0])}__loss"
        ax.semilogy(st[k], color=c, lw=1, label=f"L = {cfg[0]}, {cfg[1]} steps")
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend(fontsize=7)
    ax.set_title("training loss, lowest-loss seed", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_main_heat")


def _e(v):
    return f"{v:.1e}".replace("e-0", "e-")


def _spring_losses(qnn, w, p):
    """DE and BC loss of Hunout et al. (50 points on [0, 10]) for a rescaled-input model."""
    from qoqpinn.solver import read_out
    x0, x1 = p["region"]
    w = jnp.asarray(w)
    u = lambda x: read_out(qnn(np.pi * (x - x0) / (x1 - x0) - np.pi / 2, w), p["band"])
    up, upp = jax.grad(u), jax.grad(jax.grad(u))
    x50 = jnp.linspace(0.0, 10.0, 50)
    de = float(jnp.mean(jax.vmap(lambda x: upp(x) + up(x) + u(x))(x50) ** 2))
    return de, (float(u(0.0)) - 1.0) ** 2 + float(up(0.0)) ** 2


def compare():
    """Our errors in each source paper's own metric, next to the published value.
    'ours' is the lowest-training-loss seed (no reference used to choose it);
    the range over all three seeds is given as well.  ODE runs: results/literature_odes.*
    (best architecture by median rel-L2); heat: best configuration of study_heat.
    'MS+': lowest-training-loss run of either MS+ circuit (results/study_msplus_literature.*)."""
    from qoqpinn.circuits import make_model
    from qoqpinn.problems import LITERATURE
    od = pd.read_csv(RESULTS / "literature_odes.csv")
    st = np.load(RESULTS / "literature_odes.npz")
    label = {"ms": "MS", "hea": "HEA", "reupload": "Re-upload", "trotter": "Trotter"}
    mp_csv = RESULTS / "study_msplus_literature.csv"
    mp = pd.read_csv(mp_csv) if mp_csv.exists() else None
    mst = np.load(mp_csv.with_suffix(".npz")) if mp is not None else None
    rows = []

    def add(problem, method, metric, reported, vals, losses, model, plus="--"):
        best = vals[int(np.argmin(losses))]
        rows.append(dict(problem=problem, method=method, metric=metric, reported=reported,
                         ours=_e(best), range=f"{_e(min(vals))} -- {_e(max(vals))}", model=model,
                         msplus=plus if isinstance(plus, str) else _e(plus)))

    def plus_run(name):
        if mp is None:
            return None
        g = mp[(mp.problem == name) & (mp.model != "MS")]
        r = g.loc[g.final_loss.idxmin()]
        return r.model, int(r.seed)

    for name in ("panichi_poisson", "hunout_spring"):
        g = od[(od.problem == name) & (od.arch != "photonic")]
        arch = g.groupby("arch").rel_l2.median().idxmin()
        g = g[g.arch == arch].sort_values("seed")
        p = LITERATURE[name]
        pr = plus_run(name)
        if name == "panichi_poisson":
            t = st[f"{name}__t"]
            rmse = lambda u: float(np.sqrt(np.mean((u - p["exact"](t)) ** 2)))
            vals = [rmse(st[f"{name}__{arch}__{s}__u"]) for s in g.seed]
            plus = rmse(mst[f"{name}__{pr[0]}__{pr[1]}__u"]) if pr else "--"
            add("1D Poisson, Panichi et al.", "CV QPINN", "RMSE", "1.09e-4", vals, g.final_loss.values,
                label[arch], plus)
            continue
        qnn = make_model(arch, 4, 3)
        de, bc = zip(*[_spring_losses(qnn, st[f"{name}__{arch}__{s}__w"], p) for s in g.seed])
        pde_, pbc = (_spring_losses(make_model(MSPLUS[pr[0]][0], 4, 3), mst[f"{name}__{pr[0]}__{pr[1]}__w"], p)
                     if pr else ("--", "--"))
        add("mass-spring, Hunout et al.", "Lagrange-encoding VQA", "DE loss", "1.5e-3 -- 2.9e-3",
            list(de), g.final_loss.values, label[arch], pde_)
        add("mass-spring, Hunout et al.", "Lagrange-encoding VQA", "BC loss", "1.1e-4 -- 1.2e-3",
            list(bc), g.final_loss.values, label[arch], pbc)
    d = pd.read_csv(RESULTS / "study_heat.csv")
    L, it = d.groupby(["L", "iterations"]).rel_l2.median().idxmin()
    g = d[(d.L == L) & (d.iterations == it)]
    for col, metric, rep in (("rmse", "RMSE", "1.24e-2"), ("mae", "MAE", "9.63e-3"), ("linf", "$L_\\infty$", "3.93e-2")):
        add("heat, Panichi et al.", "CV QPINN", metric, rep, list(g[col]), g.final_loss.values,
            f"two-input MS, $L={L}$", "same")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "study_compare.csv", index=False)
    print(df.to_string(index=False))
    (RESULTS.parent / "draft_paper" / "tables" / "compare_published.tex").write_text(
        "\\begin{tabular}{llllllll}\n\\toprule\n"
        "problem & source method & metric & reported & ours & 3 seeds & our circuit & MS+ \\\\\n\\midrule\n"
        + "\n".join(" & ".join(r) + " \\\\" for r in df.astype(str).values.tolist())
        + "\n\\bottomrule\n\\end{tabular}\n")
    (RESULTS.parent / "draft_paper" / "tables" / "compare_published_slides.tex").write_text(   # without MS+
        "\\begin{tabular}{lllllll}\n\\toprule\n"
        "problem & source method & metric & reported & ours & 3 seeds & our circuit \\\\\n\\midrule\n"
        + "\n".join(" & ".join(r) + " \\\\" for r in df.drop(columns="msplus").astype(str).values.tolist())
        + "\n\\bottomrule\n\\end{tabular}\n")


def msplus_figure():
    """Median error per problem: MS vs the two MS+ circuits; held-out problems marked."""
    d = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob("study_msplus_*.csv"))
                   if f.stem != "study_msplus_all"])
    from qoqpinn.problems import LITERATURE
    names = [n for n in OPTICS + tuple(LITERATURE) if n in set(d.problem)]
    lab = {**{n: PROBLEMS[n]["label"] for n in OPTICS}, **{n: LITERATURE[n]["label"] for n in LITERATURE}}
    m = d.groupby(["problem", "model"]).rel_l2.median().unstack().loc[names, list(MSPLUS)]
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    x = np.arange(len(names))
    for k, (c, mod) in enumerate(zip([MUTED, SERIES[0], SERIES[1]], MSPLUS)):
        ax.bar(x + (k - 1) * 0.27, m[mod], 0.27, color=c, label=mod)
    ax.set_yscale("log")
    held = [n not in TARGETS for n in names]
    ax.set_xticks(x, [lab[n].replace(" oscillation", "").replace(" et al.", "") + ("$^\\ast$" if h else "")
                      for n, h in zip(names, held)], rotation=30, ha="right", fontsize=7)
    ax.axvline(len(OPTICS) - 0.5, color=MUTED, lw=0.8)
    ax.set_ylabel("median relative $L^2$ error")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "fig_study_msplus")
    return m


if __name__ == "__main__":
    {"encoding": encoding, "gates": gates, "noise": noise, "gradvar": gradvar, "depth": depth,
     "heat": heat, "plot": plot, "compare": compare,
     "msplus": msplus, "noise_curves": noise_curves}[sys.argv[1]](*sys.argv[2:])
