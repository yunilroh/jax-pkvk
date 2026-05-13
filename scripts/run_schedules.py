"""
Fig. 3, S2, S3
"""
import os
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Simulator import Simulator_wo_ART


log_detect_limit = jnp.log10(50.0)
end_time = 365.0 
adm_amt = 1800000.

adm_int_N = 5
adm_num_N = 7

int_str = ['{:02d}'.format(7*(x+1)) for x in jnp.arange(adm_int_N)]
num_str = ['{:02d}'.format(x+2) for x in jnp.arange(adm_num_N)]


def run_cond(sim2:Simulator_wo_ART, schedule_list:list, cond:str='cond1'):
    pred = {}
    auc_list = []
    peak_list = []
    rbd_list = []

    pred_1 = {}
    auc_1_list = []
    peak_1_list = []
    rbd_1_list = []


    par_pop = sim2.par_pop

    for i in range(adm_int_N): # 인터벌 길이 (5)
        for j in range(adm_num_N): # 투여횟수 (7)
            schedule = schedule_list[i][j]

            if cond=='cond1':
                solver = sim2.get_ode_solver(schedule)
            else:
                solver = sim2.get_alt_solver(schedule)

            sol = solver(par_pop[0], adm_amt) 
            sol1 = solver(par_pop[1], adm_amt) 
            # (sol[0], sol[1], sol[2]) sol[k]: # (N_time_pts_per_trt,)

            pred_time = jnp.append(jnp.array((0.0,)), schedule[0][:,1:].reshape(-1))

            recon = 10**sol[2]
            recon = jnp.where(jnp.isnan(recon),0,recon)
            auc = jax.scipy.integrate.trapezoid(recon, pred_time)
            auc_list.append(auc)

            hh = jnp.argmax(sol[2])
            if hh == 0:
                hh = -1
            peak_list.append(pred_time[hh])
            
            if jnp.sum(sol[2] > log_detect_limit) > 0:
                rbd = jnp.min(pred_time.at[sol[2] > log_detect_limit].get())
            else:
                rbd = pred_time[-1]
            rbd_list.append(rbd)

            
            recon1 = 10**sol1[2]
            recon1 = jnp.where(jnp.isnan(recon1),0,recon1)
            auc1 = jax.scipy.integrate.trapezoid(recon1, pred_time)
            auc_1_list.append(auc1)

            hh = jnp.argmax(sol1[2])
            if hh == 0:
                hh = -1
            peak_1_list.append(pred_time[hh])

            if jnp.sum(sol1[2] > log_detect_limit) > 0:
                rbd1 = jnp.min(pred_time.at[sol1[2] > log_detect_limit].get())
            else:
                rbd1 = pred_time[-1]
            rbd_1_list.append(rbd1)

            pred_key = '{}_{}'.format(int_str[i], num_str[j])

            pred[pred_key] = {'time': pred_time,
                            'y1': sol[0],
                            'y2': sol[1],
                            'y3': sol[2]
                            }
            
            pred_1[pred_key] = {'time': pred_time,
                                'y1': sol1[0],
                                'y2': sol1[1],
                                'y3': sol1[2]
                                }
            
    schedule0 = schedule_list[2][1]
    pred_time0 = jnp.append(jnp.array((0.0,)), schedule0[0][:,1:].reshape(-1))
    solver0 = sim2.get_ode_solver(schedule0)
    sol0 = solver0(par_pop[0], adm_amt) 
    auc_ctrl = jax.scipy.integrate.trapezoid(10**sol0[2], pred_time0)

    auc_arr = jnp.asarray(auc_list).reshape(adm_int_N, adm_num_N)
    auc_ratio = (1.0 - auc_arr/auc_ctrl)*100.0
    peak_arr = jnp.asarray(peak_list).reshape(adm_int_N, adm_num_N)
    rbd_arr = jnp.asarray(rbd_list).reshape(adm_int_N, adm_num_N)

    auc_1_arr = jnp.asarray(auc_1_list).reshape(adm_int_N, adm_num_N)
    auc_1_ratio = (1.0 - auc_1_arr/auc_ctrl)*100.0
    peak_1_arr = jnp.asarray(peak_1_list).reshape(adm_int_N, adm_num_N)
    rbd_1_arr = jnp.asarray(rbd_1_list).reshape(adm_int_N, adm_num_N)

 
    # rebound sens
    sim2.plot_heatmap(rbd_arr, num_str, int_str, '#Dosing', 'Interval', 'Rebound Time (sensitive)', palette="PiYG", vmin=30, vmax=220, save_name=f'Fig_3_sen_{cond}')

    # rebound res
    sim2.plot_heatmap(rbd_1_arr, num_str, int_str, '#Dosing', 'Interval', 'Rebound Time (resistant)', palette="PiYG", vmin=30, vmax=220, save_name=f'Fig_3_res_{cond}')           

    # peak sens
    sim2.plot_heatmap(peak_arr, num_str, int_str, '#Dosing', 'Interval', 'Peak Time (sensitive)', palette="viridis", vmin=30, vmax=300, save_name=f'Fig_S2_sen_{cond}')

    # peak res
    sim2.plot_heatmap(peak_1_arr, num_str, int_str, '#Dosing', 'Interval', 'Peak Time (resistant)', palette="viridis", vmin=30, vmax=300, save_name=f'Fig_S2_res_{cond}')

    # auc sens
    sim2.plot_heatmap(auc_ratio, num_str, int_str, '#Dosing', 'Interval', 'AUC Ratio(sensitive)', palette="coolwarm", save_name=f'Fig_S3_sen_{cond}')

    # auc res
    sim2.plot_heatmap(auc_1_ratio, num_str, int_str, '#Dosing', 'Interval', 'AUC Ratio(resistant)', palette="coolwarm", save_name=f'Fig_S3_res_{cond}')


def main():
    os.makedirs('figs', exist_ok=True)

    sim2 = Simulator_wo_ART()

    ##### Cond1
    schedule_cond1 = []
    for tii in range(adm_int_N):
        schedule_cond1.append(sim2.get_adm_schedules(adm_num_N+1, 7.0*(tii+1), end_time, 0.05))

    ##### Cond2: less drug2
    schedule_cond2 = []
    for tii in range(adm_int_N):
        schedule_cond2.append(sim2.get_adm_schedules(adm_num_N+1, 7.0*(tii+1), end_time, 0.05))

    ##### Cond3: more drug1
    schedule_cond3 = []
    for tii in range(adm_int_N):
        schedule_cond3.append(sim2.get_alt_schedules(adm_num_N+1, 7.0*(tii+1), end_time, 0.05))

    print('Running Cond 1')
    run_cond(sim2, schedule_cond1, cond='cond1')
    print('Running Cond 2')
    run_cond(sim2, schedule_cond2, cond='cond2')
    print('Running Cond 3')
    run_cond(sim2, schedule_cond3, cond='cond3')



if __name__ == '__main__':
    main()