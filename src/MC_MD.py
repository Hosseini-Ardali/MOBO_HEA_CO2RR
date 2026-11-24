import os
import itertools
import subprocess
import numpy as np
from ase.io import read

# ============================================================
# Run Monte Carlo / Molecular Dynamics (MC/MD) simulations
# using LAMMPS to generate relaxed HEA surface structures.
#
# The workflow:
#   1. Builds FCC alloy slab
#   2. Performs atom-swap Monte Carlo sampling
#   3. Runs MD relaxation
#   4. Saves MC and MD structures
# ============================================================

def run_mc_md(
    composition,
    elements,
    run_name="job0",
    work_folder="HEA_jobs",
    n_mc_cycles=80,
    md_steps=40000,
    lammps_exe="/usr/bin/lmp",
    mpirun_exe = "/opt/homebrew/bin/mpirun",
    n_cpu=4,
    temp=300,
    save_frames=False):
    os.makedirs(work_folder, exist_ok=True)

    masses = {"Ag": 107.87, "Au":196.97, "Cu":63.55, "Pt":195.08, "Pd":106.42}
    V_fcc = {
    'Cu': 11.446, 'Ag': 17.285,
    'Au': 18.145, 'Pt': 15.327,
    'Pd': 15.028}

    # Compute average per-atom volume for the alloy
    V_avg = 0.0
    for el, frac in zip(elements, composition):
        V_avg += frac * V_fcc[el]

    # Compute FCC lattice parameter: a = (4 * V_avg)^(1/3)
    a_alloy = round((4 * V_avg)**(1/3), 4)
    # Filter active elements 
    active = [(i, el, f) for i, (el, f) in enumerate(zip(elements, composition)) if f>0]
    active_elements = [a[1] for a in active]
    active_fracs = [a[2] for a in active]
    n_active = len(active_elements)

    # Type/ratio cumulative calculation 
    set_ratio_cmds = []
    remaining = 1.0
    for i in range(1, n_active):
        frac = active_fracs[i] / remaining
        set_ratio_cmds.append(f"set type 1 type/ratio {i+1} {frac:.4f} 12345")
        remaining -= active_fracs[i]

    # Swap pairs for manual MC 
    swap_pairs = list(itertools.combinations(range(1, n_active+1), 2))
    type1_str = " ".join(str(a) for a,b in swap_pairs)
    type2_str = " ".join(str(b) for a,b in swap_pairs)

    # File paths 
    comp_name = "".join([f"{el}{f:.2f}" for el,f in zip(active_elements, active_fracs)])
    mc_xyz_job = f"{comp_name}_MC_structure.xyz"
    md_xyz_job = f"{comp_name}_MD_structure.xyz"
    mc_xyz_fixed = "MC_structure.xyz"
    md_xyz_fixed = "MD_structure.xyz"
    input_file = f"{run_name}.in"


    # Write LAMMPS input 
    with open(os.path.join(work_folder, input_file), "w") as f:
    # with open(input_file, "w") as f:
        f.write(f"""
# ============================================================
# MC/MD for HEA: {' '.join(active_elements)}
# ============================================================

units           metal
atom_style      atomic
boundary        p p p
neighbor        0.2 bin
neigh_modify    every 1 delay 0 check yes
timestep        0.001

# -----------------------------
# LATTICE AND BOX
# -----------------------------
lattice fcc {a_alloy} orient x 1 1 -2 orient y -1 1 0 orient z 1 1 1
region box block 0 6.0 0 7.4 -0.5 15 #15*15*15
# region box block 0 4.9 0 5.9 -0.5 15
create_box {n_active} box
region create block -0.1 5.9 -0.1 7.3 -0.1 4.8 #15*15*15
# region create block -0.1 4.8 -0.1 5.8 -0.1 4.8
create_atoms 1 region create

# -----------------------------
# SET TYPE RATIOS
# -----------------------------

pair_style eam/alloy
pair_coeff * * CuAgAuNiPdPtAlPbFeMoTaWMgCoTiZr_Zhou04.eam.alloy {' '.join(active_elements)}

# -----------------------------
# GROUPS
# -----------------------------
region bulk block INF INF INF INF INF 2.1
group bulk region bulk
region surface block INF INF INF INF 2.1 INF
group surface region surface

""")

        # Type ratios
        # Initial structure
        for cmd in set_ratio_cmds:
            f.write(cmd + "\n")
        f.write("run 0\n")  # initialize system before dumping
        f.write(f"write_dump all custom {comp_name}_initial.xyz id type x y z modify sort id\n")
        f.write(f"write_dump all custom Initial_structure.xyz id type x y z modify sort id\n")

        # Masses
        f.write("\n# MASSES\n")
        for i, el in enumerate(active_elements):
            f.write(f"mass {i+1} {masses[el]}   # {el}\n")

        f.write("\nthermo 100\n")

        # Optional dump frames
        if save_frames:
            f.write(f"dump mc all custom 5000 {os.path.join(work_folder, run_name + '_mc_frames.xyz')} id type x y z\n")
            f.write("dump_modify mc sort id\n")

        # MC swap loop
        f.write(f"""
# -----------------------------
# MC SWAPS (manual)
# -----------------------------
variable i loop {n_mc_cycles}
label loopMC
variable t1 index {type1_str}
variable t2 index {type2_str}

label loop2
fix swp all atom/swap 1 100 123456 600 types ${{t1}} ${{t2}} region surface
run 1
unfix swp

fix freeze bulk setforce 0.0 0.0 0.0
minimize 1e-12 1e-12 5000 5000
unfix freeze

next t1
next t2
jump SELF loop2

next i
jump SELF loopMC

# Save MC
write_dump all custom {mc_xyz_job} id type x y z modify sort id
write_dump all custom {mc_xyz_fixed} id type x y z modify sort id

# -----------------------------
# MD
# -----------------------------
fix 1 all npt temp {temp} {temp} 0.1 iso 1 1 1
run {md_steps}
unfix 1

write_dump all custom {md_xyz_job} id type x y z
write_dump all custom {md_xyz_fixed} id type x y z
""")

    # --- Run LAMMPS ---
    
    subprocess.run(
    [mpirun_exe, "-np", str(n_cpu), lammps_exe, "-in", f"{run_name}.in"],
    cwd=work_folder,
    stdout=subprocess.DEVNULL,  # suppress normal output
    stderr=subprocess.DEVNULL   # suppress error messages
    )# wait until process finishes

    return mc_xyz_job, md_xyz_job, mc_xyz_fixed, md_xyz_fixed

# ============================================================
# Map LAMMPS atom types to chemical element symbols
# based on the active alloy composition.
# ============================================================
def map_types_dynamic(atoms, composition, elements):
    """
    Map LAMMPS atom types to actual elements based on active elements in composition.

    Parameters
    ----------
    atoms : ASE Atoms object
        Atoms read from LAMMPS XYZ.
    composition : list of floats
        Fraction of each element, can have zeros.
    elements : list of str
        Full list of elements, e.g., ["Ag","Au","Cu","Pt","Pd"]

    Returns
    -------
    atoms : ASE Atoms object
        With correct chemical symbols.
    """
    # Active elements (non-zero fraction)
    active_elements = [el for el, f in zip(elements, composition) if f > 0]

    # Build LAMMPS type → element dictionary
    type_to_element = {i+1: el for i, el in enumerate(active_elements)}

    # Map atom numbers to symbols
    symbols = [type_to_element[atom.number] for atom in atoms]
    atoms.set_chemical_symbols(symbols)
    return atoms