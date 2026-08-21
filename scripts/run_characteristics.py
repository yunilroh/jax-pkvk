"""
Fig. 2A, 2B
"""
import os
import pandas as pd

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Simulator import Simulator_wo_ART

from plotting import plot_indiv_distributions, plot_bts, plot_km


if __name__ == '__main__':
    os.makedirs('figs', exist_ok=True)

    rbd_thres = jnp.log10(50.0)
    LOD = 20.0
    adm_amt = 1800000.

    sim2 = Simulator_wo_ART()

    ctrl_schedule = sim2.get_adm_schedules(8, 21.0, 365.0, 0.05)[1]

    solver_indiv = jax.vmap(sim2.get_ode_solver(ctrl_schedule), in_axes=(0,None))
    sol_indiv = solver_indiv(sim2.par_indiv, adm_amt) 

    pred_time = jnp.append(jnp.array((0.0,)), ctrl_schedule[0][:,1:].reshape(-1))

    auc_indiv = jnp.log10(jax.scipy.integrate.trapezoid(jnp.maximum(10**sol_indiv[2], LOD), pred_time))

    peak_indiv_list = []
    rbd_indiv_list = []
    for i in range(auc_indiv.shape[0]):
        hh = jnp.argmax(sol_indiv[2][i,:])
        peak_indiv_list.append(pred_time[hh])
        
        rbd = jnp.min(pred_time.at[sol_indiv[2][i,:] > rbd_thres].get())
        rbd_indiv_list.append(rbd)

    peak_indiv = jnp.asarray(peak_indiv_list)
    rbd_indiv = jnp.asarray(rbd_indiv_list)


    palette_s = dict(zip(['Ctrl', 'Opt'], ['#1f77b4', '#8c564b']))
    palette_r = dict(zip(['Ctrl', 'Opt'], ['#ff7f0e', '#9467bd']))
    palette = {'Sensitive': palette_s,
            'Resistant': palette_r}

    labels_e = ['Rebound', 'Peak', 'log10AUC']
    props_e = [dict(color=palette_s['Ctrl']), dict(color=palette_r['Ctrl'])]

    df_e = pd.DataFrame(jnp.vstack([rbd_indiv, peak_indiv, auc_indiv]).T, columns=labels_e)
    df_e['Event'] = 1
    df_e['Group'] = ['Sensitive']*7 + ['Resistant']*6
    df_e['Xaxis'] = jnp.hstack([jnp.zeros((7,)), jnp.ones((6,))])


    plot_bts(df_e, labels_e, props_e, sigma=0.07, loc_anno='outside', save_name='Fig_2A')
    plot_indiv_distributions(sim2.ids, rbd_indiv, auc_indiv, save_name='Fig_2B_1')
    plot_km(df_e, palette, save_name='Fig_2B_2')