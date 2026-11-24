import numpy as np
import matplotlib.pyplot as plt
import copy
from ase import  io
from ase.build import fcc111, add_adsorbate
from collections import Counter
from ase import Atoms
# import os
from torch_geometric.loader import DataLoader
from Graph_representation import get_graph
from GNN import predict

# ============================================================
# Analyze elemental segregation across slab layers and
# extract the top surface region for adsorption calculations
# ============================================================
def analyze_surface_layers(atoms, metal_elements, n_layers=15):
    # Filter HEA atoms (remove adsorbates)
    hea_atoms = [atom for atom in atoms if atom.symbol in metal_elements]
    positions = np.array([atom.position for atom in hea_atoms])
    symbols = np.array([atom.symbol for atom in hea_atoms])
    total_atoms = len(hea_atoms)
    
    # Sort atoms by z
    sorted_idx = np.argsort(positions[:, 2])

    # Divide atoms into layers
    atoms_per_layer = total_atoms // n_layers
    remaining = total_atoms % n_layers
    layers = []
    start = 0
    for i in range(n_layers):
        end = start + atoms_per_layer
        if i < remaining:
            end += 1
        layers.append(sorted_idx[start:end])
        start = end

    # Collect counts and fractions per element
    atoms_per_layer_list = []
    raw_counts = {el: [] for el in metal_elements}
    fractions = {el: [] for el in metal_elements}

    for layer_idx in layers:
        layer_symbols = symbols[layer_idx]
        comp = Counter(layer_symbols)
        total = len(layer_symbols)
        atoms_per_layer_list.append(total)
        for el in metal_elements:
            raw_counts[el].append(comp.get(el, 0))
            fractions[el].append(round(comp.get(el, 0) / total, 4))

    # Select top layers
    top_indices = np.concatenate([layers[-1], layers[-2], layers[-3], layers[-4]])

    # Build top slab
    top_positions = [atoms[i].position for i in top_indices]
    top_symbols = [atoms[i].symbol for i in top_indices]

    top_slab = Atoms(
        symbols=top_symbols,
        positions=top_positions,
        cell=atoms.cell,
        pbc=[True, True, False])

    return layers, top_slab

# ============================================================
# Generate adsorption configurations, build graph features,
# and predict adsorption energy grids using the GNN model
# ============================================================
def generate_adsorption_energy_grids(
    atoms_MC,
    model,
    layers,
    top4_slab,
    adsorbates=['COOH', 'CO', 'H'],
    sites=['ontop_COOH', 'ontop', 'fcc'],
    size=(10,12),
    n_x_layers=10,
    H_ads_height=0.7,
    CO_height=3.1,
    COOH_height=1.8,
    device=None):
    
    lat_params = {
        'Ag': 4.212,'Au': 4.215,'Co': 3.569,'Cu': 3.689,'Ga': 4.286,
        'Ni': 3.569,'Pd': 3.983,'Pt': 3.992,'Zn': 3.989}

    # Check unique elements
    unique_elements = set(top4_slab.get_chemical_symbols())
    is_pure_metal = len(unique_elements) == 1
    metal= unique_elements.pop()
    # Topmost layer
    top_layer_indices =  layers[-1]
    top_positions = np.array([atoms_MC[i].position for i in top_layer_indices])

    # x-slicing
    x_min, x_max = top_positions[:,0].min(), top_positions[:,0].max()
    x_edges = np.linspace(x_min, x_max, n_x_layers+1)
    x_layer_indices = [[] for _ in range(n_x_layers)]
    for i, pos in enumerate(top_positions):
        bin_idx = np.searchsorted(x_edges, pos[0], side='right') - 1
        bin_idx = min(max(bin_idx, 0), n_x_layers-1)
        x_layer_indices[bin_idx].append(top_layer_indices[i])

    # Sort each x-layer by y
    for layer in range(n_x_layers):
        if len(x_layer_indices[layer]) > 0:
            y_positions = np.array([atoms_MC[i].position[1] for i in x_layer_indices[layer]])
            sort_order = np.argsort(y_positions)
            x_layer_indices[layer] = [x_layer_indices[layer][i] for i in sort_order]

    slabs_dict = {ad: [] for ad in adsorbates}
    grid_dict_gross = {}


    surface_indices = [i for i, atom in enumerate(layers[-1])]
    COOH = io.read("COOH.traj")
    CO = io.read("CO.traj")
    n_x_layers = len(x_layer_indices)
    n_y_atoms = len(x_layer_indices[0]) 
    ads_atoms = ['C','O','H']  

    for ads_i, adsorbate in enumerate(adsorbates):
        grid_dict_gross[(adsorbate, sites[ads_i])] = np.zeros(size)
        feat_list = []
        graph = []

        if adsorbate == 'H':
            for i in range(n_x_layers):
                current_layer = x_layer_indices[i]
                prev_layer = x_layer_indices[i-1]  
                index0=x_layer_indices[0][0]
                index1=x_layer_indices[-1][0]
                    
                for j in range(n_y_atoms):
                    if is_pure_metal:
                        slab2 = fcc111(metal, size=(2, 2, 3), vacuum=10, a=lat_params[metal])
                        add_adsorbate(slab2, 'H', height=H_ads_height, position='fcc')
                        slabs_dict['H'].append(slab2)
                    else:
                        if atoms_MC[index0].position[1] - atoms_MC[index1].position[1] < 0:
                            if i%2==0:
                                atom1_idx = current_layer[j]
                                atom2_idx = current_layer[(j+1) % n_y_atoms]
                                atom3_idx = prev_layer[j]
                            elif i%2==1:
                                atom1_idx = current_layer[j]
                                atom2_idx = current_layer[(j+1) % n_y_atoms]
                                atom3_idx = prev_layer[(j+1) % n_y_atoms]
                            pos1 = copy.deepcopy(atoms_MC[atom1_idx].position)
                            pos2 = copy.deepcopy(atoms_MC[atom2_idx].position)
                            pos3 = copy.deepcopy(atoms_MC[atom3_idx].position)
                            if i==0:
                                index_x = x_layer_indices[1][(j) % n_y_atoms]
                                x_dist = atoms_MC[index_x].position[0] - atoms_MC[atom1_idx].position[0]
                                pos3[0] = pos1[0] - x_dist
                                
                            if j==n_y_atoms-1 and i%2==0:
                                index_y = x_layer_indices[i][j-1]
                                y_dist = atoms_MC[atom1_idx].position[1]- atoms_MC[index_y].position[1] 
                                pos2[1] = pos1[1] + y_dist
                            if j==n_y_atoms-1 and i%2==1:
                                index_y = x_layer_indices[i][j-1]
                                y_dist = atoms_MC[atom1_idx].position[1]- atoms_MC[index_y].position[1] 
                                pos2[1] = pos1[1] + y_dist
                                index_y2 = x_layer_indices[i-1][j]
                                pos3[1] = atoms_MC[index_y2].position[1] + y_dist
                        else:
                            if i%2==0:
                                atom1_idx = current_layer[j]
                                atom2_idx = current_layer[(j-1) % n_y_atoms]
                                atom3_idx = prev_layer[j]
                            elif i%2==1:
                                atom1_idx = current_layer[j]
                                atom2_idx = current_layer[(j+1) % n_y_atoms]
                                atom3_idx = prev_layer[j]
                            
                            pos1 = copy.deepcopy(atoms_MC[atom1_idx].position)
                            pos2 = copy.deepcopy(atoms_MC[atom2_idx].position)
                            pos3 = copy.deepcopy(atoms_MC[atom3_idx].position)
                            
                            if i==0:
                                index_x = x_layer_indices[1][(j) % n_y_atoms]
                                x_dist = atoms_MC[index_x].position[0] - atoms_MC[atom1_idx].position[0]
                                pos3[0] = pos1[0] - x_dist
                                                               
                            if j==0 and i%2==0:
                                index_y = x_layer_indices[i][1]
                                y_dist = atoms_MC[atom1_idx].position[1]-atoms_MC[index_y].position[1]
                                pos2[1] = pos1[1] + y_dist
                            if j==n_y_atoms-1 and i%2==1:
                                index_y = x_layer_indices[i][j-1]
                                y_dist = atoms_MC[atom1_idx].position[1]- atoms_MC[index_y].position[1] 
                                pos2[1] = pos1[1] + y_dist
                        hollow_pos = (pos1 + pos2 + pos3) / 3
                        slab2 = top4_slab.copy()
                        add_adsorbate(slab2, 'H', height=H_ads_height, position=hollow_pos[:2])
                        slabs_dict['H'].append(slab2)
                    atoms_g = slab2.copy()
                    g, _ = get_graph(atoms_g, ads_atoms)
                    graph.append(g)

            feat_list = copy.deepcopy([g[0] for g in graph])
        elif adsorbate == 'CO':
            for j, idx in enumerate(surface_indices):
                if is_pure_metal:
                    slab2 = fcc111(metal, size=(2, 2, 3), vacuum=10, a=lat_params[metal])
                    add_adsorbate(slab2, CO, height=CO_height, position='ontop')
                    slabs_dict['CO'].append(slab2)
                else:
                    slab2 = top4_slab.copy()
                    surface_pos = slab2[idx].position
                    add_adsorbate(slab2, CO, height=CO_height, position=(surface_pos[0], surface_pos[1]))
                    slabs_dict['CO'].append(slab2)

                atoms_g = slab2.copy()
                g, _ = get_graph(atoms_g, ads_atoms)
                graph.append(g)


            feat_list = copy.deepcopy([g[0] for g in graph])
        elif adsorbate == 'COOH':
            for j, idx in enumerate(surface_indices):
                slab2 = top4_slab.copy()
                surface_pos = slab2[idx].position
                add_adsorbate(slab2, COOH, height=COOH_height, position=(surface_pos[0], surface_pos[1]))
                slabs_dict['COOH'].append(slab2)

                atoms_g = slab2.copy()
                g, _ = get_graph(atoms_g, ads_atoms)
                graph.append(g)


            feat_list = copy.deepcopy([g[0] for g in graph])
        # Make DataLoader and predict
        pred_loader = DataLoader(feat_list, batch_size=len(feat_list))
        pred = predict(model, pred_loader, len(feat_list), device=device)
        pred = np.array(pred).T
        grid_dict_gross[(adsorbate, sites[ads_i])] = np.reshape(pred, size)

    return grid_dict_gross, slabs_dict
