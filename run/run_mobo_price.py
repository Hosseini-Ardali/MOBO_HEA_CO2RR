from MOBO_Price import MOBO_PRICE

optimizer = MOBO_PRICE(
    elements=['Ag','Au','Cu','Pd','Pt'],
    device="cpu",
    n_cpu=32,
    batch_size=2,
    N_INIT=10,
    N_ITER=300,
    work_folder="MOBO_HEA_price_job")

X_final, Y_obj_final, Y_constr_final, Y_full_final, hypervolumes = optimizer.run()


