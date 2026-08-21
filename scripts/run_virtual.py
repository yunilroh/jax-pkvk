"""
Fig. 5
"""
import os
import numpy as np
import pandas as pd

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Simulator import Simulator_wo_ART

from plotting import plot_kms_combine, plot_vir_trajs, plot_distributions


rbd_thres = jnp.log10(50.0)
LOD = 20.0
end_time = 1000.0

output_dt = 0.1 #1.0
output_n = jnp.floor(end_time/output_dt).astype(jnp.int64).item() + 1
output_time = jnp.linspace(0.0, end_time, output_n)

time_ind = jnp.arange(output_time.shape[0])
auc_ind = time_ind[output_time < jnp.min(jnp.array([end_time, 365.0])).item()]


def compute_metrics_scan(time, viral_load):

    valid_thing_indices = jnp.where(viral_load > rbd_thres, jnp.arange(viral_load.shape[0]), viral_load.shape[0])
    padded_time = jnp.concatenate([time, jnp.array(end_time)[None]])
    padded_valid_time = padded_time[valid_thing_indices]
    rbd = jnp.min(padded_valid_time)

    hh = jnp.argmax(viral_load)
    hh = jnp.where(hh==0, -1, hh)
    peak = time.at[hh].get()

    recon = 10**viral_load[auc_ind]
    recon = jnp.where(jnp.isnan(recon),0,recon)
    auc = jax.scipy.integrate.trapezoid(jnp.maximum(recon, LOD), time[auc_ind])

    return time, jnp.stack([rbd, peak, auc])


def metrics_to_df(metrics_s, metrics_r, labels):
    df_s = pd.DataFrame(metrics_s, columns=labels)
    df_s['log10AUC'] = jnp.log10(metrics_s[:,2])
    df_s['Group'] = 'Sensitive'
    df_r = pd.DataFrame(metrics_r, columns=labels)
    df_r['log10AUC'] = jnp.log10(metrics_r[:,2])
    df_r['Group'] = 'Resistant'

    df = pd.concat([df_s, df_r], ignore_index=True)
    event_rbd = jnp.where(df['Rebound'].values < end_time, 1, 0)
    event_rbd = np.asarray(event_rbd, dtype=int)

    df['Event'] = event_rbd

    return df


def traj_stats(arr, n_samples, alpha=0.05):
    
    alpha /= 2.0
    band_idx = np.floor(n_samples*alpha).astype(int)

    arr_med = np.median(arr, axis=0)
    arr_sorted = np.sort(arr, axis=0)
    arr_lower = arr_sorted[band_idx,:]
    arr_upper = arr_sorted[-band_idx-1,:]

    return arr_med, arr_lower, arr_upper


def main():
    os.makedirs('figs', exist_ok=True)

    sim2 = Simulator_wo_ART()
    n_samples = 4000
    seed = 1
    par_virtual_sen, par_virtual_res = sim2.get_par_virtual(n_samples=n_samples, seed=seed)

    adm_amt = 1800000.
    adm_int_N = 5
    adm_num_N = 7


    print('=' * 64)
    print('[1/3] Simulate ctrl and opt schedules in virtual cohort.')
    print('=' * 64)
    print('      Simulate ctrl schedule.')

    schedule_list = []

    for tii in range(adm_int_N):
        schedule_list.append(sim2.get_adm_schedules(adm_num_N+1, 7.0*(tii+1), end_time, 0.05))

    schedule = schedule_list[2][1]

    vir_solver = sim2.get_vir_solver(schedule, adm_amt)

    _, sol_s = jax.lax.scan(vir_solver, 0, par_virtual_sen)
    _, sol_r = jax.lax.scan(vir_solver, 0, par_virtual_res)


    print('      Simulate opt schedule.')
    schedule_list_a = []

    for tii in range(adm_int_N):
        schedule_list_a.append(sim2.get_alt_schedules(adm_num_N+1, 7.0*(tii+1), end_time, 0.05))

    schedule_a = schedule_list_a[-2][-1]

    vir_solver_a = sim2.get_vir_solver(schedule_a, adm_amt, alt=True)

    _, sol_s_a = jax.lax.scan(vir_solver_a, 0, par_virtual_sen)
    _, sol_r_a = jax.lax.scan(vir_solver_a, 0, par_virtual_res)


    print('=' * 64)
    print('[2/3] Compute metrics.')
    print('=' * 64)

    vs = sol_s[:,2,:]
    _, metrics_s = jax.lax.scan(compute_metrics_scan, output_time, vs)

    vr = sol_r[:,2,:]
    _, metrics_r = jax.lax.scan(compute_metrics_scan, output_time, vr)

    vs_a = sol_s_a[:,2,:]
    _, metrics_s_a = jax.lax.scan(compute_metrics_scan, output_time, vs_a)

    vr_a = sol_r_a[:,2,:]
    _, metrics_r_a = jax.lax.scan(compute_metrics_scan, output_time, vr_a)

    alpha = 0.5

    vs_stat = traj_stats(vs, n_samples, alpha=alpha)
    vr_stat = traj_stats(vr, n_samples, alpha=alpha)
    vs_stat_a = traj_stats(vs_a, n_samples, alpha=alpha)
    vr_stat_a = traj_stats(vr_a, n_samples, alpha=alpha)

    v_stats = [vs_stat, vr_stat, vs_stat_a, vr_stat_a]


    print('=' * 64)
    print('[3/3] Plot Fig 5.')
    print('=' * 64)

    labels = ['Rebound', 'Peak', 'AUC']

    df = metrics_to_df(metrics_s, metrics_r, labels)
    df_a = metrics_to_df(metrics_s_a, metrics_r_a, labels)
    df_all = pd.concat([df, df_a], ignore_index=True)
    df_all['Schedule'] = ['Ctrl']*len(df) + ['Opt']*len(df_a)

    color_list = ['#ff7f0e', '#9467bd']
    group_category = ['Ctrl', 'Opt']
    palette_r = dict(zip(group_category, color_list))

    color_list = ['#1f77b4', '#8c564b']
    group_category = ['Ctrl', 'Opt']
    palette_s = dict(zip(group_category, color_list))

    palette = {}
    palette['Sensitive'] = palette_s
    palette['Resistant'] = palette_r

    plot_vir_trajs(v_stats, rbd_thres, output_time, palette, xlim=[-10., 1000.], ylim=[-8., 8.], save_name='Fig_5A')

    plot_distributions(df_all.loc[df_all['Group']=='Sensitive'], ['Rebound', 'log10AUC'],
                    palette=palette_s, hue='Schedule', hue_order=['Opt', 'Ctrl'], save_name='Fig_5B_1')

    plot_distributions(df_all.loc[df_all['Group']=='Resistant'], ['Rebound', 'log10AUC'],
                    palette=palette_r, hue='Schedule', hue_order=['Opt', 'Ctrl'], save_name='Fig_5B_2')

    df_sr = [df_all.loc[df_all['Group']=='Sensitive'], df_all.loc[df_all['Group']=='Resistant']]
    group_sr =['Sensitive', 'Resistant']
    palette_sr = [palette_s, palette_r]

    plot_kms_combine(df_sr, groups=group_sr, palettes=palette_sr, save_name='Fig_5C')

    df_all.to_csv('df_sim.csv', index=False)


if __name__ == '__main__':
    main()