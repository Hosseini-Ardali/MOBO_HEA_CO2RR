import numpy as np
import time
from ase.io import read
from MC_MD import run_mc_md, map_types_dynamic
from Objectives import catalytic_objectives
from Adsorption import analyze_surface_layers, generate_adsorption_energy_grids


# ============================================================
# Catalyst evaluation workflow:
#   1. Run MC/MD structural relaxation
#   2. Extract surface slab structure
#   3. Generate adsorption configurations
#   4. Predict adsorption energies using GNN
#   5. Compute catalytic activity descriptors
# Returns:
#   Dictionary containing catalytic objectives.
# ============================================================

def run_mc_md_evaluate(composition, elements, work_folder, model, temp=600,n_mc_cycles=80, md_steps=400,
                        n_cpu=32, lammps_exe="/opt/homebrew/bin/lmp_mpi",
                        device="cpu"): 
    # --- 1) Run MC/MD ---
    # lammps_exe="/opt/homebrew/bin/lmp_mpi"
    t1=time.time()
    mc_job, md_job, mc_fixed, md_fixed = run_mc_md(
            composition,
            elements,
            run_name="job0",
            work_folder=work_folder,
            n_mc_cycles=n_mc_cycles,
            md_steps=md_steps,
            n_cpu=n_cpu, 
            temp=temp,
            lammps_exe=lammps_exe,
        )
    dt=time.time()-t1
    print("MC time",dt/60)
    # 2) READ STRUCTURES
    Init_file = f"{work_folder}/Initial_structure.xyz"
    atoms_initial = read(Init_file, index=-1)
    is_pure_metal = np.sum(np.isclose(composition, 1.0)) == 1
    if is_pure_metal:
        atoms_MC = atoms_initial.copy()
    else:
        mc_file   = f"{work_folder}/MC_structure.xyz"
        atoms_MC = read(mc_file, index=-1)

    atoms_initial = map_types_dynamic(atoms_initial, composition, elements)
    atoms_MC = map_types_dynamic(atoms_MC, composition, elements)

    # --- 3) Replace symbols in initial slab with MC results ---
    new_symbols = atoms_MC.get_chemical_symbols()
    updated_atoms_MC = atoms_initial.copy()
    updated_atoms_MC.set_chemical_symbols(new_symbols)

    # --- 4) Analyze layers and extract top slab ---
    layers, top_slab = analyze_surface_layers(
        atoms=updated_atoms_MC, 
        metal_elements=elements, 
        n_layers=15,
    )
    t1=time.time()
    # --- 5) Prepare adsorption grid and slabs ---
    grid_dict_gross, slabs_dict = generate_adsorption_energy_grids(
        updated_atoms_MC,
        model,
        layers,
        top_slab,
        adsorbates=['COOH', 'CO', 'H'],
        sites=['ontop_COOH', 'ontop', 'fcc'],
        size=(16,15),
        n_x_layers=16,
        H_ads_height=0.8,
        CO_height=3.2,
        COOH_height=1.8,
        device=device
    )
    dt=time.time()-t1
    print("Add adsorbate+ GNN time",dt/60)
    # --- 6) Compute objective ---
    obj_value = catalytic_objectives(grid_dict_gross)
    # print("Objective value:", obj_value)

    return obj_value

