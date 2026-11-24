import os
import random
import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from botorch.models import SingleTaskGP, ModelListGP
from botorch.models.transforms import Standardize
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
from botorch.utils.transforms import normalize
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions import NondominatedPartitioning
from botorch.acquisition.multi_objective.monte_carlo import qExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.multi_objective.hypervolume import Hypervolume
from GNN import GNN_model
from Evaluation import run_mc_md_evaluate
from Objectives import composition_price

# ============================================================
# MOBO_PRICE:
# Multi-objective Bayesian optimization for HEA catalysts
#
# Objectives:
#   1. Maximize COOH activity
#   2. Maximize CO activity
#   3. Minimize catalyst price
#
# Constraint:
#   HER activity threshold
# ============================================================

class MOBO_PRICE:
    # Initialize optimizer
    def __init__(
        self,
        elements,
        device="cpu",
        dtype=torch.float32,
        batch_size=2,
        N_INIT=10,
        N_ITER=300,
        HER_threshold=0.65,
        temp=300,
        n_mc_cycles=100,
        md_steps=40000,
        n_cpu=32,
        lammps_exe="/opt/homebrew/bin/lmp_mpi",
        checkpoint_file="mobo_checkpoint_qEHVI_price.pt",
        results_file="mobo_results_qEHVI_price.csv",
        work_folder="HEA_jobs_price",):

        self.elements = elements
        self.n_var = len(elements)
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.N_INIT = N_INIT
        self.N_ITER = N_ITER
        self.HER_threshold = HER_threshold
        self.temp = temp
        self.n_mc_cycles = n_mc_cycles
        self.md_steps = md_steps
        self.n_cpu = n_cpu
        self.lammps_exe = lammps_exe
        self.checkpoint_file = checkpoint_file
        self.results_file = results_file
        self.work_folder = work_folder
        self.gnn_model = GNN_model(device, dtype)
        self.bounds = torch.stack([
            torch.zeros(self.n_var, dtype=dtype, device=device),
            torch.ones(self.n_var, dtype=dtype, device=device)])
    # ========================================================
    # Evaluate objectives
    # ========================================================
    def evaluate_objectives(self, comp):
        obj_value = run_mc_md_evaluate(comp, self.elements, self.work_folder,
            model=self.gnn_model, temp=self.temp, n_mc_cycles=self.n_mc_cycles,
            md_steps=self.md_steps, n_cpu=self.n_cpu, lammps_exe=self.lammps_exe,
            device=self.device,)
        r1 = obj_value["R_COOH"]
        r2 = obj_value["R_CO"]
        r3 = obj_value["R_HER"]
        price = composition_price( comp, self.elements)
        f4 = obj_value["G_COOH"]
        f5 = obj_value["G_CO"]
        f6 = obj_value["G_HER"]
        return np.array([r1, r2, -price, r3,
            f4, f5, f6 ], dtype=np.float32)

    # ========================================================
    # Evaluate HEA batch
    # ========================================================
    def evaluate_HEA(self, X):
        Y_obj = []
        Y_constr = []
        Y_full = []
        for x in X:
            comp = x.detach().cpu().numpy()
            out = self.evaluate_objectives(comp)
            r1, r2, neg_price = out[0], out[1], out[2]
            r3 = out[3]
            f4, f5, f6 = out[4], out[5], out[6]
            Y_obj.append([r1, r2, neg_price])
            Y_constr.append([self.HER_threshold - r3])
            Y_full.append([r1, r2, -neg_price, r3,
                            f4, f5, f6])
        return (
            torch.tensor(Y_obj, dtype=self.dtype, device=self.device),
            torch.tensor(Y_constr, dtype=self.dtype, device=self.device),
            torch.tensor(Y_full, dtype=self.dtype, device=self.device),)

    # ========================================================
    # Generate initial dataset
    # ========================================================
    def generate_initial_data(self):
        X_pure = np.eye(self.n_var)
        X_init = np.random.dirichlet(np.ones(self.n_var), size=self.N_INIT)
        X_init = np.vstack([X_pure, X_init])
        X_tensor = torch.tensor(X_init, dtype=self.dtype, device=self.device)
        Y_obj, Y_constr, Y_full = \
            self.evaluate_HEA(X_tensor)
        return (X_tensor, Y_obj, Y_constr, Y_full)

    # ========================================================
    # Initialize GP model
    # ========================================================
    def initialize_model(self, X, Y_obj, Y_constr):
        X_norm = normalize(X, self.bounds)
        Y = torch.cat([Y_obj, Y_constr], dim=-1)
        models = [
            SingleTaskGP(X_norm, Y[..., i:i+1],
            outcome_transform=Standardize(m=1))
            for i in range(Y.shape[-1])]
        model = ModelListGP(*models)
        mll = SumMarginalLogLikelihood(model.likelihood,model)
        return mll, model
    # ========================================================
    # qEHVI acquisition function
    # ========================================================
    def get_qehvi_acq(self, model, Y_train, ref_point):
        Y_obj_only = Y_train[:, :3]
        partitioning = NondominatedPartitioning(ref_point=ref_point, Y=Y_obj_only)
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]))
        acq = qExpectedHypervolumeImprovement(
            model=model,
            ref_point=ref_point.tolist(),
            partitioning=partitioning,
            sampler=sampler,
            objective=IdentityMCMultiOutputObjective(outcomes=[0, 1, 2]),
            constraints=[lambda Z: Z[..., 3]],)
        return acq
    # ========================================================
    # Optimize acquisition function
    # ========================================================
    def optimize_acq_softmax_diverse(self, acq_func, n_restarts=10,
                                    steps=200, lr=0.05, min_distance=0.03):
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
                dists = torch.norm(candidate - torch.stack(selected), dim=1)
                if (dists >= min_distance).all():
                    selected.append(candidate)
                    selected_values.append(candidate_val)
            if len(selected) >= self.batch_size:
                break
        selected = torch.stack(selected)
        selected_values = torch.tensor(selected_values, device=self.device)
        # return torch.stack(selected)
        return selected

    # ========================================================
    # Main optimization loop
    # ========================================================
    def run(self):
        hypervolumes = []
        if os.path.exists(self.checkpoint_file):
            print("Loading checkpoint")
            checkpoint = torch.load(self.checkpoint_file, weights_only=False)
            X_train = checkpoint["X"]
            Y_obj_train = checkpoint["Y_obj"]
            Y_constr_train = checkpoint["Y_constr"]
            Y_full_train = checkpoint["Y_full_train"]
            hypervolumes = checkpoint.get("hypervolumes", [])
            start_iter = checkpoint["iteration"]
            mll, model = self.initialize_model(X_train, Y_obj_train, Y_constr_train)
        else:
            print("Starting new optimization")
            (X_train, Y_obj_train, Y_constr_train,
                Y_full_train) = self.generate_initial_data()
            mll, model = self.initialize_model(X_train, Y_obj_train, Y_constr_train)
            start_iter = 0
        for it in range(start_iter, self.N_ITER):
            print(f"\n===== Iteration {it+1} =====")
            fit_gpytorch_mll(mll)
            feasible_mask = (Y_constr_train <= 0).all(dim=-1)
            if feasible_mask.any():
                worst = Y_obj_train[feasible_mask].min(dim=0).values
                ref_point = worst - torch.tensor([0.1, 0.1, 0.1],device=self.device)
            else:
                ref_point = torch.tensor([0.0, 0.0, -1.0], device=self.device)
            Y_train_concat = torch.cat([Y_obj_train, Y_constr_train], dim=-1)
            acq_func = self.get_qehvi_acq(model, Y_train_concat, ref_point)
            X_new = self.optimize_acq_softmax_diverse(acq_func)
            (Y_obj_new, Y_constr_new, Y_full_new) = self.evaluate_HEA(X_new)
            X_train = torch.cat([X_train, X_new], dim=0)
            Y_obj_train = torch.cat([Y_obj_train, Y_obj_new], dim=0)
            Y_constr_train = torch.cat([Y_constr_train, Y_constr_new], dim=0)
            Y_full_train = torch.cat([Y_full_train, Y_full_new], dim=0)
            mll, model = self.initialize_model(X_train, Y_obj_train, Y_constr_train)
            feasible_mask = (Y_constr_train <= 0).all(dim=-1)
            feas_obj = Y_obj_train[feasible_mask]
            if feas_obj.shape[0] > 0:
                pareto_mask = is_non_dominated(feas_obj)
                pareto_Y = feas_obj[pareto_mask]
                hv_metric = Hypervolume(ref_point=ref_point)
                hv_val = hv_metric.compute(pareto_Y)
            else:
                hv_val = 0.0
            hypervolumes.append(hv_val)
            checkpoint = {
                "X": X_train,
                "Y_obj": Y_obj_train,
                "Y_constr": Y_constr_train,
                "Y_full_train": Y_full_train,
                "iteration": it + 1,
                "hypervolumes": hypervolumes,}
            torch.save(
                checkpoint,
                self.checkpoint_file)
        df = pd.DataFrame(torch.cat([X_train,Y_full_train], dim=1).cpu().numpy(),
            columns=[*[f"x{i+1}"
                    for i in range(self.n_var)],
                "R_COOH", "R_CO", "Price", "R_HER", "G_COOH", "G_CO", "G_HER",],)
        df.to_csv(self.results_file, index=False)
        print(f"Results saved to {self.results_file}")
        return (X_train, Y_obj_train, Y_constr_train, Y_full_train, hypervolumes)