import os
import random
import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from botorch.models import SingleTaskGP, ModelListGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
from botorch.utils.transforms import normalize
from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning
from botorch.acquisition.multi_objective.monte_carlo import qExpectedHypervolumeImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.multi_objective.hypervolume import Hypervolume
from GNN import GNN_model
from Evaluation import run_mc_md_evaluate

# ============================================================
# Multi-objective Bayesian Optimization (MOBO) framework
# for high-entropy alloy catalyst discovery.
#
# This module implements qEHVI-based Bayesian optimization
# using Gaussian Process surrogate models and Acquisition Optimization.
# Features:
#   - qEHVI acquisition function
#   - Multi-objective optimization
#   - MC/MD + GNN catalyst evaluation
# The workflow is designed for autonomous discovery of
# HEA catalysts for CO2 reduction applications.
# ============================================================
#MOBO Class
class MOBO_qEHVI:
    def __init__(self,
                 elements,
                 device="cpu",
                 dtype=torch.float32,
                 batch_size=2,
                 N_INIT=10,
                 N_ITER=300,
                 temp=300,
                 n_mc_cycles=100,
                 md_steps=40000,
                 n_cpu=32,
                 lammps_exe="/opt/homebrew/bin/lmp_mpi",
                 checkpoint_file="mobo_checkpoint_qEHVI.pt",
                 results_file="mobo_results_qEHVI.csv",
                 work_folder="HEA_jobs",
                 EPS_START=0.20,
                 EPS_END=0.05,
                 EPS_DECAY=None,
                 ):

        # Basic settings
        self.elements = elements
        self.n_var = len(elements)
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.N_INIT = N_INIT
        self.N_ITER = N_ITER
        self.temp = temp
        self.n_mc_cycles = n_mc_cycles
        self.md_steps = md_steps
        self.n_cpu = n_cpu
        self.lammps_exe = lammps_exe
        self.checkpoint_file = checkpoint_file
        self.results_file = results_file
        self.work_folder = work_folder
        self.EPS_START = EPS_START
        self.EPS_END = EPS_END

        if EPS_DECAY is None:
            EPS_DECAY = N_ITER

        self.EPS_DECAY = EPS_DECAY
        self.gnn_model = GNN_model(device, dtype)
        # Bounds
        self.bounds = torch.stack([
            torch.zeros(self.n_var, dtype=dtype, device=device),
            torch.ones(self.n_var, dtype=dtype, device=device)
        ])
    # ε-greedy
    def epsilon_by_iteration(self, it):
        return self.EPS_END + (self.EPS_START - self.EPS_END) * max(0, (self.EPS_DECAY - it) / self.EPS_DECAY)
    # Random compositions
    def sample_random_compositions(self, batch_size):
        X_rand = np.random.dirichlet(np.ones(self.n_var), size=batch_size)
        return torch.tensor(X_rand, dtype=self.dtype, device=self.device)

    # Objective evaluation
    def evaluate_objectives(self, comp):
        obj_value = run_mc_md_evaluate(
            comp, self.elements, self.work_folder, model=self.gnn_model,
            n_mc_cycles=self.n_mc_cycles, md_steps=self.md_steps, n_cpu=self.n_cpu,
            lammps_exe=self.lammps_exe, device=self.device,)
        return np.array([
            obj_value["R_COOH"], obj_value["R_CO"], obj_value["R_HER"],
            obj_value["G_COOH"], obj_value["G_CO"], obj_value["G_HER"]], dtype=np.float32)

    def evaluate_HEA(self, X):
        Y_obj = []
        Y_full = []
        for x in X:
            comp = x.detach().cpu().numpy()
            out = self.evaluate_objectives(comp)
            r1, r2, r3 = out[0], out[1], out[2]
            Y_obj.append([r1, r2, r3])
            Y_full.append(out)
        return (torch.tensor(Y_obj, dtype=self.dtype, device=self.device),
            torch.tensor(Y_full, dtype=self.dtype, device=self.device))
    
    # Initial data
    def generate_initial_data(self):
        X_pure = np.eye(self.n_var)
        X_init = np.random.dirichlet(np.ones(self.n_var),size=self.N_INIT)
        X_init = np.vstack([X_pure, X_init])
        X_tensor = torch.tensor(X_init,dtype=self.dtype, device=self.device)
        Y_obj, Y_full = self.evaluate_HEA(X_tensor)
        return X_tensor, Y_obj, Y_full

    # Normalize objectives
    def normalize_objectives(self, Y_obj):
        Y_mean = Y_obj.mean(dim=0)
        Y_std = Y_obj.std(dim=0).clamp_min(1e-6)
        Y_norm = (Y_obj - Y_mean) / Y_std
        return Y_norm, Y_mean, Y_std
    # GP model
    def initialize_model(self, X, Y_obj_norm):
        X_norm = normalize(X, self.bounds)
        models = [SingleTaskGP(X_norm, Y_obj_norm[..., i:i+1],
                            outcome_transform=Standardize(m=1))
                            for i in range(Y_obj_norm.shape[-1])]
        model = ModelListGP(*models)
        mll = SumMarginalLogLikelihood(model.likelihood, model)
        return mll, model

    # qEHVI acquisition
    def get_qehvi_acq(self, model, Y_train, ref_point):
        partitioning = NondominatedPartitioning(ref_point=ref_point,Y=Y_train[:, :3])
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]))
        acq = qExpectedHypervolumeImprovement(
            model=model,
            ref_point=ref_point.tolist(),
            partitioning=partitioning,
            sampler=sampler,
            objective=IdentityMCMultiOutputObjective(outcomes=[0,1,2]))
        return acq
    # Acquisition optimization
    def optimize_acq_softmax_diverse(self,acq_func,n_restarts=10,steps=200,lr=0.05,min_distance=0.03):
        all_candidates = []
        all_values = []
        for restart in range(n_restarts):
            Z = torch.randn(self.batch_size, self.n_var, requires_grad=True, device=self.device)
            optimizer = Adam([Z], lr=lr)
            for step in range(steps):
                optimizer.zero_grad()
                X = torch.softmax(Z, dim=-1)
                loss = -acq_func(X).sum()
                loss.backward()
                optimizer.step()
            X_final = torch.softmax(Z, dim=-1).detach()
            acq_values = acq_func(X_final).detach()
            all_candidates.append(X_final)
            all_values.append(acq_values)
        all_candidates = torch.cat(all_candidates, dim=0)
        all_values = torch.cat(all_values, dim=0)
        sorted_idx = torch.argsort(all_values, descending=True)
        all_candidates = all_candidates[sorted_idx]
        all_values = all_values[sorted_idx]
        selected = []
        selected_values = []
        for i in range(all_candidates.shape[0]):
            candidate = all_candidates[i]
            candidate_val = all_values[i]
            if len(selected) == 0:
                selected.append(candidate)
                selected_values.append(candidate_val)
            else:
                dists = torch.norm(candidate - torch.stack(selected),dim=1)
                if (dists >= min_distance).all():
                    selected.append(candidate)
            if len(selected) >= self.batch_size:
                break
        return torch.stack(selected)

    # Main BO loop
    def run(self):
        hypervolumes = []
        if os.path.exists(self.checkpoint_file):
            print("Loading checkpoint")
            checkpoint = torch.load(self.checkpoint_file, weights_only=False)
            X_train = checkpoint["X"]
            Y_obj_train = checkpoint["Y_obj"]
            Y_full_train = checkpoint["Y_full_train"]
            hypervolumes = checkpoint["hypervolumes"]
            start_iter = checkpoint["iteration"]

        else:
            print("Starting new optimization")
            X_train, Y_obj_train, Y_full_train = \
                self.generate_initial_data()
            start_iter = 0
        Y_obj_norm, Y_mean, Y_std = \
            self.normalize_objectives(Y_obj_train)
        mll, model = self.initialize_model(X_train,Y_obj_norm)
        for it in range(start_iter, self.N_ITER):
            print(f"\n===== Iteration {it+1} =====")
            fit_gpytorch_mll(mll)
            ref_point_real = torch.tensor([0.0, 0.0, 0.0],device=self.device)
            ref_point_norm = (ref_point_real - Y_mean) / Y_std
            acq_func = self.get_qehvi_acq(model, Y_obj_norm, ref_point_norm )
            eps = self.epsilon_by_iteration(it)
            use_random = random.random() < eps
            if use_random:
                print(f"Random exploration step ε={eps:.3f}")
                X_new = self.sample_random_compositions( self.batch_size)
            else:
                X_new = self.optimize_acq_softmax_diverse(acq_func)
            Y_obj_new, Y_full_new = self.evaluate_HEA(X_new)
            X_train = torch.cat([X_train, X_new], dim=0)
            Y_obj_train = torch.cat([Y_obj_train, Y_obj_new], dim=0)
            Y_full_train = torch.cat([Y_full_train, Y_full_new],dim=0)
            Y_obj_norm, Y_mean, Y_std = self.normalize_objectives(Y_obj_train)
            mll, model = self.initialize_model(X_train,Y_obj_norm)
            pareto_mask = is_non_dominated(Y_obj_train)
            pareto_Y = Y_obj_train[pareto_mask]
            hv_metric = Hypervolume(ref_point=ref_point_real )
            hv_val = hv_metric.compute(pareto_Y)
            hypervolumes.append(hv_val)
            checkpoint = {
                "X": X_train,
                "Y_obj": Y_obj_train,
                "Y_full_train": Y_full_train,
                "iteration": it+1,
                "hypervolumes": hypervolumes}
            torch.save(checkpoint, self.checkpoint_file)

        # Save results
        df = pd.DataFrame(torch.cat([X_train, Y_full_train],dim=1).cpu().numpy(),
            columns=[
                *[f"x{i+1}" for i in range(self.n_var)],
                "R_COOH", "R_CO", "R_HER", "G_COOH", "G_CO","G_HER"])
        df.to_csv(self.results_file, index=False)
        print(f"Results saved to {self.results_file}")
        return X_train, Y_obj_train, Y_full_train