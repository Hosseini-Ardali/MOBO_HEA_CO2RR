from MOBO import MOBO_qEHVI

optimizer = MOBO_qEHVI(
    elements=['Ag','Au','Cu','Pd','Pt'],
    device="cpu",
    n_cpu=32,
    batch_size=2,
    N_INIT=10,
    N_ITER=300,
    work_folder="MOBO_HEA_jobs")

X_final, Y_obj_final, Y_full_final = optimizer.run()


