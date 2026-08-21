"""
Fig. 3, S3, S4
"""
import os
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from cmcrameri import cm as cmc

from Simulator import Simulator_wo_ART


rbd_thres = jnp.log10(50.0)
LOD = 20.0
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
            auc = jax.scipy.integrate.trapezoid(jnp.maximum(recon, LOD), pred_time)
            auc_list.append(auc)

            hh = jnp.argmax(sol[2])
            if hh == 0:
                hh = -1
            peak_list.append(pred_time[hh])
            
            if jnp.sum(sol[2] > rbd_thres) > 0:
                rbd = jnp.min(pred_time.at[sol[2] > rbd_thres].get())
            else:
                rbd = pred_time[-1]
            rbd_list.append(rbd)

            
            recon1 = 10**sol1[2]
            recon1 = jnp.where(jnp.isnan(recon1),0,recon1)
            auc1 = jax.scipy.integrate.trapezoid(jnp.maximum(recon1, LOD), pred_time)
            auc_1_list.append(auc1)

            hh = jnp.argmax(sol1[2])
            if hh == 0:
                hh = -1
            peak_1_list.append(pred_time[hh])

            if jnp.sum(sol1[2] > rbd_thres) > 0:
                rbd1 = jnp.min(pred_time.at[sol1[2] > rbd_thres].get())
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
    auc_ctrl = jax.scipy.integrate.trapezoid(jnp.maximum(10**sol0[2], LOD), pred_time0)

    auc_arr = jnp.asarray(auc_list).reshape(adm_int_N, adm_num_N)
    auc_ratio = (1.0 - auc_arr/auc_ctrl)*100.0
    peak_arr = jnp.asarray(peak_list).reshape(adm_int_N, adm_num_N)
    rbd_arr = jnp.asarray(rbd_list).reshape(adm_int_N, adm_num_N)

    auc_1_arr = jnp.asarray(auc_1_list).reshape(adm_int_N, adm_num_N)
    auc_1_ratio = (1.0 - auc_1_arr/auc_ctrl)*100.0
    peak_1_arr = jnp.asarray(peak_1_list).reshape(adm_int_N, adm_num_N)
    rbd_1_arr = jnp.asarray(rbd_1_list).reshape(adm_int_N, adm_num_N)

    return {
        "rebound":  {"sen": rbd_arr,  "res": rbd_1_arr},
        "peak":     {"sen": peak_arr, "res": peak_1_arr},
        "auc_ratio": {"sen": auc_ratio, "res": auc_1_ratio},
    }


def color_limits(results, metric, diverging):
   
    vals = jnp.concatenate([jnp.ravel(results[c][metric][g])
                            for c in results for g in ("sen", "res")])
    lo, hi = float(jnp.min(vals)), float(jnp.max(vals))
    if diverging:
        m = max(abs(lo), abs(hi))
        return (-m, m), (lo, hi)
    return (lo, hi), (lo, hi)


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

    results = {}
    print('Running Cond 1')
    results['cond1'] = run_cond(sim2, schedule_cond1, cond='cond1')
    print('Running Cond 2')
    results['cond2'] = run_cond(sim2, schedule_cond2, cond='cond2')
    print('Running Cond 3')
    results['cond3'] = run_cond(sim2, schedule_cond3, cond='cond3')

    metrics = {
            "rebound":   dict(fig="Fig_3",  cmap="plasma", diverging=False,
                            title="Rebound Time"),
            "peak":      dict(fig="Fig_S3", cmap="viridis", diverging=False,
                            title="Peak Time"),
            "auc_ratio": dict(fig="Fig_S4", cmap=cmc.vik, diverging=True,
                            title="AUC Ratio"),
        }
    group = {"sen": "sensitive", "res": "resistant"}

    print('Plotting')

    for metric, spec in metrics.items():
            (vmin, vmax), (lo, hi) = color_limits(results, metric, spec["diverging"])
            print(f"  {spec['fig']:6s} {metric:10s} data [{lo:7.1f}, {hi:7.1f}] "
                  f"-> color scale [{vmin:7.1f}, {vmax:7.1f}]   cmap = "
                  f"{getattr(spec['cmap'], 'name', spec['cmap'])}")
            for cond, res in results.items():
                for g, gname in group.items():
                    sim2.plot_heatmap(
                        res[metric][g], num_str, int_str, '#Dosing', 'Interval',
                        f"{spec['title']} ({gname})",
                        palette=spec["cmap"], vmin=vmin, vmax=vmax,
                        save_name=f"{spec['fig']}_{g}_{cond}")



if __name__ == '__main__':
    main()