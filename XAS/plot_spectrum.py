#!/usr/bin/env python3
"""
Gaussian-broaden and plot CP2K XAS/XES ``.spectrum`` files.

CP2K writes one stick spectrum per excited atom and core state, named like

    <prefix>-xas_at<N>_st<M>.spectrum
    <prefix>-xes_at<N>_st<M>.spectrum

Each file has a one-line header followed by rows of:

    col 1  index of the KS (virtual) state
    col 2  energy (eV)
    col 3-5  intensity projected on x, y, z
    col 6  norm of the intensity   <- what we plot
    col 7  (XES only) occupation, ignored

Each stick is replaced by a Gaussian of the chosen FWHM and the Gaussians are
summed. Choosing atom "all" sums the broadened spectra of every atom, giving
the whole-system spectrum, and also draws each atom's contribution.

Anything not given on the command line is asked for interactively:

    python plot_spectrum.py                       # fully interactive
    python plot_spectrum.py MgO/XAS -t xas -a at1 # no prompts
    python plot_spectrum.py MgO/XAS -t xes -a all --fwhm 1.0

Output: <molecule>-<xas|xes>-<atX|all>-<stY>.png, written next to the input
files unless --outdir is given.
"""

import argparse
import glob
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")  # write PNGs without needing a display
import matplotlib.pyplot as plt

FNAME_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<kind>xas|xes)_at(?P<atom>\d+)_st(?P<state>\d+)\.spectrum$"
)


# --------------------------------------------------------------------------- #
# Discovery / parsing
# --------------------------------------------------------------------------- #
def find_spectra(directory):
    """Return {(kind, state): {atom: path}} and the common file prefix."""
    found = defaultdict(dict)
    prefixes = set()
    for path in sorted(glob.glob(os.path.join(directory, "*.spectrum"))):
        m = FNAME_RE.match(os.path.basename(path))
        if not m:
            continue
        prefixes.add(m["prefix"])
        found[(m["kind"], int(m["state"]))][int(m["atom"])] = path
    if not found:
        sys.exit(f"No *-xas_/xes_atN_stM.spectrum files found in {directory!r}")
    if len(prefixes) > 1:
        print(f"warning: several file prefixes found {sorted(prefixes)}; "
              "using the first for the molecule name")
    return found, sorted(prefixes)[0]


def molecule_name(prefix):
    """
    Turn the CP2K file prefix into a clean molecule name.

    CP2K keeps inline '!' comments in PROJECT/FILENAME, so a prefix like
    'MgO!TASK:changeXtoOorS' should just become 'MgO'.
    """
    name = prefix.split("!")[0]
    name = os.path.basename(name.rstrip("./")) or prefix
    return re.sub(r"[^\w.+-]", "", name) or "spectrum"


def read_spectrum(path):
    """Return (energies, intensities) from columns 2 and 6."""
    data = np.loadtxt(path, skiprows=1, ndmin=2)
    return data[:, 1], data[:, 5]


def element_labels(directory):
    """
    Best-effort: map atom index -> element symbol from the &COORD block of a
    CP2K .inp file in the same directory. Returns {} if nothing is found.
    """
    for inp in sorted(glob.glob(os.path.join(directory, "*.inp"))):
        labels, in_coord, idx = {}, False, 0
        with open(inp) as fh:
            for line in fh:
                s = line.split("!")[0].strip()
                if not s:
                    continue
                up = s.upper()
                if up.startswith("&COORD"):
                    in_coord = True
                    continue
                if in_coord and up.startswith("&END"):
                    break
                if in_coord:
                    tok = s.split()
                    if tok[0].upper() in ("UNIT", "SCALED"):
                        continue
                    idx += 1
                    labels[idx] = re.sub(r"\d+$", "", tok[0])
        if labels:
            return labels
    return {}


# --------------------------------------------------------------------------- #
# Broadening
# --------------------------------------------------------------------------- #
def gaussian_broaden(grid, energies, intensities, fwhm):
    """Sum of area-normalised Gaussians, one per stick, weighted by intensity."""
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    diff = grid[:, None] - energies[None, :]
    g = np.exp(-0.5 * (diff / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
    return g @ intensities


def energy_window(sticks, fwhm, pad_fwhm=6.0, rel_cutoff=1e-6):
    """Energy range covering all sticks with non-negligible intensity."""
    e_all = np.concatenate([e for e, _ in sticks])
    i_all = np.concatenate([i for _, i in sticks])
    keep = i_all > rel_cutoff * i_all.max() if i_all.max() > 0 else np.ones_like(i_all, bool)
    e = e_all[keep]
    return e.min() - pad_fwhm * fwhm, e.max() + pad_fwhm * fwhm


# --------------------------------------------------------------------------- #
# Interactive prompts
# --------------------------------------------------------------------------- #
def ask(question, choices, default=None):
    choices = [str(c) for c in choices]
    if len(choices) == 1:
        print(f"{question} -> {choices[0]} (only option)")
        return choices[0]
    hint = "/".join(choices)
    dflt = f" [{default}]" if default is not None else ""
    while True:
        ans = input(f"{question} ({hint}){dflt}: ").strip()
        if not ans and default is not None:
            return str(default)
        if ans in choices:
            return ans
        print(f"  please choose one of: {hint}")


def ask_float(question, default):
    while True:
        ans = input(f"{question} [{default}]: ").strip()
        if not ans:
            return default
        try:
            return float(ans)
        except ValueError:
            print("  please enter a number")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("directory", nargs="?", default=".",
                   help="directory containing the .spectrum files (default: .)")
    p.add_argument("-t", "--type", choices=["xas", "xes"], help="spectrum type")
    p.add_argument("-a", "--atom", help="atom to plot, e.g. at1, at2, or 'all'")
    p.add_argument("-s", "--state", help="core state, e.g. st1")
    p.add_argument("--fwhm", type=float, help="Gaussian FWHM in eV (default 0.5)")
    p.add_argument("--emin", type=float, help="lower energy bound (eV)")
    p.add_argument("--emax", type=float, help="upper energy bound (eV)")
    p.add_argument("--npts", type=int, default=4000, help="grid points (default 4000)")
    p.add_argument("--no-sticks", action="store_true", help="don't draw stick spectrum")
    p.add_argument("--outdir", help="where to write the PNG (default: input directory)")
    args = p.parse_args()

    spectra, prefix = find_spectra(args.directory)
    mol = molecule_name(prefix)
    elements = element_labels(args.directory)

    # --- spectrum type
    kinds = sorted({k for k, _ in spectra})
    kind = args.type or ask("Spectrum type", kinds, kinds[0])
    if kind not in kinds:
        sys.exit(f"No {kind} files found (available: {kinds})")

    # --- core state
    states = sorted({s for k, s in spectra if k == kind})
    if args.state:
        state = int(args.state.lower().lstrip("st"))
    else:
        state = int(ask("Core state", [f"st{s}" for s in states], f"st{states[0]}")[2:])
    if (kind, state) not in spectra:
        sys.exit(f"No {kind} files for st{state} (available: {[f'st{s}' for s in states]})")

    # --- atom(s)
    atoms_avail = sorted(spectra[(kind, state)])
    atom_choices = [f"at{a}" for a in atoms_avail] + (["all"] if len(atoms_avail) > 1 else [])
    atom_sel = args.atom or ask("Atom", atom_choices, "all" if "all" in atom_choices else atom_choices[0])
    if atom_sel not in atom_choices:
        sys.exit(f"Atom {atom_sel!r} not available (choose from {atom_choices})")
    atoms = atoms_avail if atom_sel == "all" else [int(atom_sel[2:])]

    # --- broadening width
    if args.fwhm is not None:
        fwhm = args.fwhm
    elif sys.stdin.isatty():
        fwhm = ask_float("Gaussian FWHM (eV)", 0.5)
    else:
        fwhm = 0.5

    # --- read & broaden
    sticks = {a: read_spectrum(spectra[(kind, state)][a]) for a in atoms}
    lo, hi = energy_window(list(sticks.values()), fwhm)
    lo = args.emin if args.emin is not None else lo
    hi = args.emax if args.emax is not None else hi
    grid = np.linspace(lo, hi, args.npts)

    broadened = {a: gaussian_broaden(grid, *sticks[a], fwhm) for a in atoms}
    total = np.sum(list(broadened.values()), axis=0)

    # --- plot
    def label(a):
        el = elements.get(a)
        return f"at{a} ({el})" if el else f"at{a}"

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    if len(atoms) > 1:
        for n, a in enumerate(atoms):
            ax.plot(grid, broadened[a], "--", lw=1, color=colors[(n + 1) % len(colors)],
                    label=label(a))
        ax.plot(grid, total, "-", lw=2, color=colors[0], label="total")
    else:
        ax.plot(grid, total, "-", lw=2, color=colors[0], label=label(atoms[0]))

    if not args.no_sticks and total.max() > 0:
        # sticks scaled so the tallest reaches the top of the broadened curve
        all_i = np.concatenate([sticks[a][1] for a in atoms])
        scale = total.max() / all_i.max() if all_i.max() > 0 else 1.0
        for n, a in enumerate(atoms):
            e, i = sticks[a]
            m = (e >= lo) & (e <= hi) & (i > 0)
            c = colors[(n + 1) % len(colors)] if len(atoms) > 1 else colors[0]
            ax.vlines(e[m], 0, i[m] * scale, color=c, alpha=0.35, lw=1)

    what = "Absorption (XAS)" if kind == "xas" else "Emission (XES)"
    ax.set_title(f"{mol} {what}, {atom_sel}, st{state}  (Gaussian FWHM = {fwhm:g} eV)")
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Intensity (arb. units)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    fig.tight_layout()

    outdir = args.outdir or args.directory
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"{mol}-{kind}-{atom_sel}-st{state}.png")
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
