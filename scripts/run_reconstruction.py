"""
Fig. 1, 2C
"""
import os
import numpy as np
import matplotlib.pyplot as plt

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Simulator import Simulator

plt.rc('font', family='Helvetica', size= 15)


def plot_effects(sim:Simulator):
    schedule = sim.get_adm_schedules(8, 21.0, 220.0, 0.05)[-1]
    adm_amt = jnp.array((5400000.))
    solver = sim.get_ode_solver(schedule)
    sol = solver(sim.par_pop[0], adm_amt) 

    A_t = jnp.append(jnp.array((0.0,)), schedule[0][:,1:].reshape(-1))
    A_A = 10**(sol[0])
    A_B = 10**(sol[1])

    _, _, _, _, _, _, _, _, k1, k2, K, _, _, _ = sim.par_pop[0]
    A = (k1*A_A + k2*A_B)/(K + A_A + A_B)

    _, _, _, _, _, _, _, _, k1, k2, K, _, _, _ = sim.par_pop[1]
    A_1 = (k1*A_A + k2*A_B)/(K + A_A + A_B)

    fig = plt.figure(figsize=(12.8,4.8), dpi=300)

    ax = fig.add_subplot(1,2,1)
    ax.plot(A_t, jnp.log10(A_A), linewidth=2, color='red', label='3BNC117')
    ax.plot(A_t, jnp.log10(A_B), linewidth=2, color='blue', label='10-1074')

    ax.set_xlim(-10.0, 220.0)
    ax.set_xticks(np.array([0.0, 50.0, 100.0, 150.0, 200.0]),labels=['0', '50', '100', '150', '200'])
    ax.set_xlabel('Days of ATI')
    ax.set_title('Concentration')
    ax.legend()
    ax.spines[['right', 'top']].set_visible(False)

    ax = fig.add_subplot(1,2,2)
    ax.plot(A_t, A, linewidth=2, color='tab:blue',label='Sensitive')
    ax.plot(A_t, A_1, linewidth=2, color='tab:orange', label='Resistant')
    ax.set_xlim(-10.0, 220.0)
    ax.set_ylim(0.0, 50.0)
    ax.set_xticks(np.array([0.0, 50.0, 100.0, 150.0, 200.0]),labels=['0', '50', '100', '150', '200'])
    ax.set_xlabel('Days of ATI')
    ax.set_title('Effect')
    ax.legend()
    ax.spines[['right', 'top']].set_visible(False)

    plt.tight_layout()    
    plt.savefig('figs/Fig_2C.pdf', bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    os.makedirs('figs', exist_ok=True)

    sim = Simulator()
    schedule_list = sim.get_adm_schedules(3, 21.0, 220.0, 0.05)

    pred = {}
    adm_amt = 1800000.

    par_indiv = sim.par_indiv

    for schedule in schedule_list:
        solver = jax.vmap(sim.get_ode_solver(schedule), in_axes=(0, None))
        sol = solver(par_indiv, adm_amt) 
        # (sol[0], sol[1], sol[2]) sol[k]: # (13, N_time_pts_per_trt)

        pred_key = 'adm_{:02d}'.format(schedule[1])
        pred_time = jnp.append(jnp.array((0.0,)), schedule[0][:,1:].reshape(-1))

        pred[pred_key] = {'time': pred_time,
                        'y1': sol[0],
                        'y2': sol[1],
                        'y3': sol[2]
                        }
        
    sim.plot_simul(pred, save_name='Fig_1')

    plot_effects(sim=sim)
