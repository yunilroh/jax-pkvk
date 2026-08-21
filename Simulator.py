import functools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
import seaborn as sns

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.experimental.ode import odeint as jodeint


plt.rc('font', family='Helvetica', size= 15)
plt.rcParams.update({"text.latex.preamble": r'\usepackage{sfmath}'})

SENSITIVE = [9241, 9242, 9243, 9244, 9246, 9247, 9252]
RESISTANT = [9245, 9248, 9249, 9250, 9251, 9253]


class Simulator:

    def __init__(self):
        self.ids, self.obs = self.get_ids_obs()

        self.t_quit_indiv = np.array([161,119,168,161,147,196,168,44,63,98,35,63,45]).astype(np.float64)
        self.t_quit_pop = np.array((160., 160.))

        self.par_indiv = self.get_par_indiv()
        self.par_pop = self.get_par_pop()


    def get_ids_obs(self):

        df1 = pd.read_csv("./data/9.1_finish/ChartsData/IndividualFits/y1_observations.txt", sep=",", encoding = "utf-8", index_col=0)
        df2 = pd.read_csv("./data/9.1_finish/ChartsData/IndividualFits/y2_observations.txt", sep=",", encoding = "utf-8", index_col=0)
        df3 = pd.read_csv("./data/9.1_finish/ChartsData/IndividualFits/y3_observations.txt", sep=",", encoding = "utf-8", index_col=0)

        aa = df1.index.values
        ids = aa[np.sort(np.unique(aa, return_index=True)[1])]
        #ids = np.array([9241, 9242, 9243, 9244, 9246, 9247, 9252, 9245, 9251, 9248, 9249, 9250, 9253])

        obs = {}

        for id in ids:
            df1_id = df1[df1.index == id]
            df2_id = df2[df2.index == id]
            df3_id = df3[df3.index == id]

            obs[id] = {
                        'y1': {'time': df1_id.loc[:,'time'].values,
                              'value': df1_id.loc[:,'y1'].values
                              },
                        'y2': {'time': df2_id.loc[:,'time'].values,
                              'value': df2_id.loc[:,'y2'].values
                              },
                        'y3': {'time': df3_id.loc[:,'time'].values,
                              'value': df3_id.loc[:,'y3'].values
                              }
                        }
            
        return ids, obs
    
   
    def get_par_indiv(self):

        df_est = pd.read_csv("./data/9.1_finish/IndividualParameters/estimatedIndividualParameters.txt", sep=",", encoding = "utf-8")
        df_est = df_est.loc[:,df_est.columns.str.contains('_mode')]
        df_est = df_est.drop(['log10V0_mode'], axis=1)
        df_est = df_est.iloc[:,:-4]

        return jnp.hstack((df_est.values, self.t_quit_indiv[:,None]))

   
    def get_par_pop(self):
        
        df_est = pd.read_csv("./data/9.1_finish/populationParameters.txt", sep=",", encoding = "utf-8", index_col=0).T
        df_est = df_est.iloc[:,:16]
        df_est = df_est.drop('log10V0_pop', axis=1)

        df_cate = df_est.loc[:,df_est.columns.str.contains('_category_1')]
        df_pop = df_est.loc[:,df_est.columns.str.contains('_pop')]

        par_0 = df_pop.loc['value'].values
        par_1 = par_0.copy()

        par_1[df_pop.columns.str.contains('k1_pop')] *= np.exp(df_cate.loc['value'].values[0])
        par_1[df_pop.columns.str.contains('k2_pop')] *= np.exp(df_cate.loc['value'].values[1])

        par_pop = np.hstack([np.vstack([par_0[None,:], par_1[None,:]]), self.t_quit_pop[:,None]])

        return par_pop
    


    def get_adm_schedules(self, adm_num, interval, end_time, dt):
        # adm_num: int, interval: float

        adm_list = []
        adm_arr = jnp.array((0.,))

        for i in range(adm_num-1):
            adm_arr = jnp.append(adm_arr, (i+1)*interval)
            adm_list.append(adm_arr)

        schedule_list = []
        for arr in adm_list:
            arr = jnp.append(arr, end_time)

            N_time = jnp.max(jnp.floor((arr[1:] - arr[:-1])/dt)).astype(jnp.int64).item() + 1
        
            tspans = (lambda aaa, bbb: jnp.linspace(aaa, bbb, num=N_time))(arr[:-1], arr[1:]).T
            N_split = tspans.shape[0]
            
            schedule_list.append((tspans, N_split, N_time))

        return schedule_list



    def get_ode_solver(self, schedule):

        tspans, N_split, N_time = schedule
    
        ep = 0.9	
        f = 0.2	
        a = 0.04	
        ep2 = 0.95
        d_T = 0.01
        d_I = 1.0
        c = 10.0
        d_L = 0.004

    
        def dydt(y, t, par):

            k21, k12, c1, V1, k34, k43, c2, V2, k1, k2, K, log10beta, log10p, se = par
   
            Ac, Ad, Ac2, Ad2, T, I, L, V = y

            beta = jnp.where(t <= se, 10**(-log10beta), (1.0 - ep)*(10**(-log10beta)))
            p = jnp.where(t <= se, 10**log10p, (1.0 - ep2)*(10**log10p))

            dAc = k12*Ad - k21*Ac
            dAd = k21*Ac - (k12 + c1)*Ad
            dAc2 = k34*Ad2 - k43*Ac2
            dAd2 = k43*Ac2 - (k34 + c2)*Ad2

            CcA = Ad/V1
            CcB = Ad2/V2
            A = (k1*CcA + k2*CcB)/(K + CcA + CcB)

            dT = d_T*(1.0 - T) - beta*V*T
            dI = (1.0 - f)*beta*V*T - d_I*I + a*L
            dL = f*beta*V*T - (a + d_L)*L
            dV = p*I - (c + A)*V
    
            return jnp.stack([dAc, dAd, dAc2, dAd2, dT, dI, dL, dV])


        @jax.jit
        def ode_solver(par, amt):

            adm_amount = jnp.array((0.0, amt, 0.0, amt, 0.0, 0.0, 0.0, 0.0))

            IC = jnp.zeros((8,))
            IC = IC.at[4].set(1.0)
            IC = IC.at[1].set(amt)
            IC = IC.at[3].set(amt)
            IC = IC.at[7].set(0.1)
  
            def body_fun(i, state):

                sol_cur, IC_cur = state
            
                sol = jodeint(dydt, IC_cur, tspans[i], par)
                IC_next = sol.at[-1,:].get() + adm_amount
                sol_next = sol_cur.at[i].set(sol.at[1:,:].get())
                return (sol_next, IC_next)
        
        
            sol_reserved = jnp.zeros((N_split,N_time-1,8))
            init_val = (sol_reserved, IC)
            sols,_ = jax.lax.fori_loop(0, N_split, body_fun, init_val)

            sol = jnp.vstack([IC[None,:], sols.reshape(-1,8)])


            CcA = jnp.log10(sol.at[:,1].get()/par.at[3].get())
            CcB = jnp.log10(sol.at[:,3].get()/par.at[7].get())
            V = jnp.log10(sol.at[:,7].get())
            V = jnp.log10(jnp.maximum(sol.at[:,7].get(),20.0))
        
            return (CcA, CcB, V) #sol.at[:,0].get()
    
        return ode_solver



    def plot_simul(self, pred, save_name=None):

        if save_name is None:
            dpi = 100
        else:
            dpi = 600

        trt_tw_id = set(['9245', '9249', '9253'])
        trt_num = ['02', '03']
        aucs = []

        fig = plt.figure(figsize=(19,13.5), dpi=dpi)
        for ii, id in enumerate(self.ids):
            ax = fig.add_subplot(5,3,1+ii)
            obs_i = self.obs[id]

            if '{}'.format(id) in trt_tw_id:
                pred_i = pred['adm_{}'.format(trt_num[0])]
            else:
                pred_i = pred['adm_{}'.format(trt_num[1])]

            ax.set_xlim(-10.0, 220.0)
            ax.set_xticks(np.array([0.0, 50.0, 100.0, 150.0, 200.0]),labels=['0', '50', '100', '150', '200'])
    
            ax.set_ylim(-0.5, 7.0)
            ax.set_yticks(np.arange(7.0),labels=[r'$10^0$', r'$10^1$',r'$10^2$',r'$10^3$',r'$10^4$',r'$10^5$',r'$10^6$'], usetex=True, fontsize=15)

            ax.fill_between([self.t_quit_indiv[ii],ax.get_xlim()[1]], ax.get_ylim()[0], ax.get_ylim()[1], color='gray', alpha=0.2)
            ax.plot(obs_i['y1']['time'], 2.0*obs_i['y1']['value'], 'o', linewidth=2, color='red')
            ax.plot(obs_i['y2']['time'], 2.0*obs_i['y2']['value'], 'o', linewidth=2, color='blue')
            ax.plot(obs_i['y3']['time'], obs_i['y3']['value'], 'o', linewidth=2, color='black')

            ax.plot(pred_i['time'], 2.0*pred_i['y1'][ii,:], linewidth=2, color='red')
            ax.plot(pred_i['time'], 2.0*pred_i['y2'][ii,:], linewidth=2, color='blue')
            ax.plot(pred_i['time'], pred_i['y3'][ii,:], linewidth=2, color='black')

            auc_obs = jnp.log10(jax.scipy.integrate.trapezoid(obs_i['y3']['value'], obs_i['y3']['time']))
            auc_pred = jnp.log10(jax.scipy.integrate.trapezoid(pred_i['y3'][ii,:], pred_i['time']))
            delta_auc = auc_obs - auc_pred
            print(f"Patient #{id}\t"
                  f"auc obs: {auc_obs:.3f} | auc pred: {auc_pred:.3f} | delta: {delta_auc:.3f}")
            aucs.append([id, auc_obs, auc_pred, delta_auc])

            ax.annotate('{}'.format(id), xy=(190.0, 5.5))

            ax2 = ax.twinx()
            ax2.set_ylim(-0.5, 7.0)
            ax2.set_yticks(np.array((0., 2., 4., 6.)),labels=[r'$10^0$', r'$10^1$',r'$10^2$',r'$10^3$'], usetex=True, fontsize=15)

            if ii in [0, 3, 6, 9, 12]:
                ax.set_ylabel('Plasma HIV-1 RNA (copies/ml)', fontsize=11)

            if ii in [2, 5, 8, 11, 12]:
                ax2.set_ylabel('bNAB serum levels ($\mu$g/ml)', fontsize=11)

            if ii in [10, 11, 12]:
                ax.set_xlabel('Days of ATI')

        df = pd.DataFrame(aucs, columns=['patient', 'obs', 'pred', 'delta'])
        df['group'] = np.where(df['patient'].isin(SENSITIVE), 'Sensitive', 'Resistant')
        df.to_csv('auc.csv', index=False)

        ax = fig.add_subplot(5,3,2+ii)
        ax.scatter([], [], color='red', label='3BNC117')
        ax.scatter([],[], color='blue', label='10-1074')
        ax.scatter([],[], color='black', label='HIV-1')
        ax.spines[['right', 'top', 'bottom', 'left']].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc='upper left')

        plt.tight_layout()    
    
        if save_name is None:
            plt.show()
        else:
            plt.savefig('figs/{}.png'.format(save_name), bbox_inches='tight')
            plt.close()



########################################################################################


class Simulator_wo_ART:

    def __init__(self):
        self.ids, self.obs = self.get_ids_obs()

        self.par_indiv = self.get_par_indiv()
        self.par_pop = self.get_par_pop()


    def get_ids_obs(self):

        df1 = pd.read_csv("./data/9.1_finish/ChartsData/IndividualFits/y1_observations.txt", sep=",", encoding = "utf-8", index_col=0)
        df2 = pd.read_csv("./data/9.1_finish/ChartsData/IndividualFits/y2_observations.txt", sep=",", encoding = "utf-8", index_col=0)
        df3 = pd.read_csv("./data/9.1_finish/ChartsData/IndividualFits/y3_observations.txt", sep=",", encoding = "utf-8", index_col=0)

        aa = df1.index.values
        ids = aa[np.sort(np.unique(aa, return_index=True)[1])]
        #ids = np.array([9241, 9242, 9243, 9244, 9246, 9247, 9252, 9245, 9251, 9248, 9249, 9250, 9253])

        obs = {}

        for id in ids:
            df1_id = df1[df1.index == id]
            df2_id = df2[df2.index == id]
            df3_id = df3[df3.index == id]

            obs[id] = {
                        'y1': {'time': df1_id.loc[:,'time'].values,
                              'value': df1_id.loc[:,'y1'].values
                              },
                        'y2': {'time': df2_id.loc[:,'time'].values,
                              'value': df2_id.loc[:,'y2'].values
                              },
                        'y3': {'time': df3_id.loc[:,'time'].values,
                              'value': df3_id.loc[:,'y3'].values
                              }
                        }
            
        return ids, obs
    
   
    def get_par_indiv(self):

        df_est = pd.read_csv("./data/9.1_finish/IndividualParameters/estimatedIndividualParameters.txt", sep=",", encoding = "utf-8")
        df_est = df_est.loc[:,df_est.columns.str.contains('_mode')]
        df_est = df_est.drop(['log10V0_mode'], axis=1)
        df_est = df_est.iloc[:,:-4]

        return jnp.asarray(df_est.values)

   
    def get_par_pop(self):
        
        df_est = pd.read_csv("./data/9.1_finish/populationParameters.txt", sep=",", encoding = "utf-8", index_col=0).T
        df_est = df_est.iloc[:,:16]
        df_est = df_est.drop('log10V0_pop', axis=1)

        df_cate = df_est.loc[:,df_est.columns.str.contains('_category_1')]
        df_pop = df_est.loc[:,df_est.columns.str.contains('_pop')]

        par_0 = df_pop.loc['value'].values
        par_1 = par_0.copy()

        par_1[df_pop.columns.str.contains('k1_pop')] *= np.exp(df_cate.loc['value'].values[0])
        par_1[df_pop.columns.str.contains('k2_pop')] *= np.exp(df_cate.loc['value'].values[1])

        par_pop = jnp.vstack([par_0[None,:], par_1[None,:]])

        return par_pop
    

    def get_par_virtual(self, n_samples, seed):
        
        df_est = pd.read_csv("./data/9.1_finish/populationParameters.txt", sep=",", encoding = "utf-8", index_col=0).T

        df_omega = df_est.loc[:,df_est.columns.str.contains('omega_')]
        omega = df_omega.loc['value'].values

        def sample_random_effects(b, sample_rng):
            return b*jax.random.normal(key=sample_rng, shape=(n_samples,))
        
        sample_random_effects_v = jax.vmap(sample_random_effects)

        rng = jax.random.PRNGKey(seed)
        rng, *sample_rngs = jax.random.split(rng, num=len(omega)+1)
        samples_sen = sample_random_effects_v(omega, jnp.asarray(sample_rngs)).T
        samples_sen = jnp.insert(samples_sen, 10, 0.0, axis=1)

        rng, *sample_rngs = jax.random.split(rng, num=len(omega)+1)
        samples_res = sample_random_effects_v(omega, jnp.asarray(sample_rngs)).T
        samples_res = jnp.insert(samples_res, 10, 0.0, axis=1)

        par_virtual_sen = self.par_pop[0]*jnp.exp(samples_sen)
        par_virtual_res = self.par_pop[1]*jnp.exp(samples_res)

        NORMAL_IDX = jnp.array([11, 12]) # log10beta, log10p
        par_virtual_sen = par_virtual_sen.at[:, NORMAL_IDX].set(self.par_pop[0][NORMAL_IDX] + samples_sen[:, NORMAL_IDX]) 
        par_virtual_res = par_virtual_res.at[:, NORMAL_IDX].set(self.par_pop[1][NORMAL_IDX] + samples_res[:, NORMAL_IDX]) 

        return par_virtual_sen, par_virtual_res
    


    def get_adm_schedules(self, adm_num, interval, end_time, dt):
        # adm_num: int, interval: float

        adm_list = []
        adm_arr = jnp.array((0.,))

        for i in range(adm_num-1):
            adm_arr = jnp.append(adm_arr, (i+1)*interval)
            adm_list.append(adm_arr)

        schedule_list = []
        for arr in adm_list:
            arr = jnp.append(arr, end_time)

            N_time = jnp.max(jnp.floor((arr[1:] - arr[:-1])/dt)).astype(jnp.int64).item() + 1
        
            tspans = (lambda aaa, bbb: jnp.linspace(aaa, bbb, num=N_time))(arr[:-1], arr[1:]).T
            N_split = tspans.shape[0]
            
            schedule_list.append((tspans, N_split, N_time))

        return schedule_list



    def get_ode_solver(self, schedule):

        tspans, N_split, N_time = schedule
    
        f = 0.2	
        a = 0.04	
        d_T = 0.01
        d_I = 1.0
        c = 10.0
        d_L = 0.004

    
        def dydt(y, t, par):

            k21, k12, c1, V1, k34, k43, c2, V2, k1, k2, K, log10beta, log10p = par
   
            Ac, Ad, Ac2, Ad2, T, I, L, V = y

            beta = 10**(-log10beta)
            p = 10**log10p

            dAc = k12*Ad - k21*Ac
            dAd = k21*Ac - (k12 + c1)*Ad
            dAc2 = k34*Ad2 - k43*Ac2
            dAd2 = k43*Ac2 - (k34 + c2)*Ad2

            CcA = Ad/V1
            CcB = Ad2/V2
            A = (k1*CcA + k2*CcB)/(K + CcA + CcB)

            dT = d_T*(1.0 - T) - beta*V*T
            dI = (1.0 - f)*beta*V*T - d_I*I + a*L
            dL = f*beta*V*T - (a + d_L)*L
            dV = p*I - (c + A)*V
    
            return jnp.stack([dAc, dAd, dAc2, dAd2, dT, dI, dL, dV])


        @jax.jit
        def ode_solver(par, amt):

            adm_amount = jnp.array((0.0, amt, 0.0, amt, 0.0, 0.0, 0.0, 0.0))

            IC = jnp.zeros((8,))
            IC = IC.at[4].set(1.0)
            IC = IC.at[1].set(amt)
            IC = IC.at[3].set(amt)
            IC = IC.at[7].set(0.1)
  
            def body_fun(i, state):

                sol_cur, IC_cur = state
            
                sol = jodeint(dydt, IC_cur, tspans[i], par)
                IC_next = sol.at[-1,:].get() + adm_amount
                sol_next = sol_cur.at[i].set(sol.at[1:,:].get())
                return (sol_next, IC_next)
        
        
            sol_reserved = jnp.zeros((N_split,N_time-1,8))
            init_val = (sol_reserved, IC)
            sols,_ = jax.lax.fori_loop(0, N_split, body_fun, init_val)

            sol = jnp.vstack([IC[None,:], sols.reshape(-1,8)])


            CcA = jnp.log10(sol.at[:,1].get()/par.at[3].get())
            CcB = jnp.log10(sol.at[:,3].get()/par.at[7].get())
            V = jnp.log10(sol.at[:,7].get())
            #V = jnp.log10(jnp.maximum(sol.at[:,7].get(),20.0))
            V = jnp.log10(jnp.maximum(sol.at[:,7].get(),10**-7.0))
        
            return (CcA, CcB, V) #sol.at[:,0].get()
    
        return ode_solver
    

    def get_alt_schedules(self, adm_num, interval, end_time, dt):
        adm_num = 2*adm_num - 1
        interval = 0.5*interval

        adm_list = []
        adm_arr = jnp.array((0.,))

        for i in range(adm_num-1):
            adm_arr = jnp.append(adm_arr, (i+1)*interval)
            adm_list.append(adm_arr)

        schedule_list = []
        ii = 0
        for arr in adm_list:
            arr = jnp.append(arr, end_time)

            N_time = jnp.max(jnp.floor((arr[1:] - arr[:-1])/dt)).astype(jnp.int64).item() + 1
        
            tspans = (lambda aaa, bbb: jnp.linspace(aaa, bbb, num=N_time))(arr[:-1], arr[1:]).T
            N_split = tspans.shape[0]
            
            if ii%2==1:
                schedule_list.append((tspans, N_split, N_time))
            
            ii = ii + 1

        return schedule_list
        


    def get_alt_solver(self, schedule):

        tspans, N_split, N_time = schedule
    
        f = 0.2	
        a = 0.04	
        d_T = 0.01
        d_I = 1.0
        c = 10.0
        d_L = 0.004

    
        def dydt(y, t, par):

            k21, k12, c1, V1, k34, k43, c2, V2, k1, k2, K, log10beta, log10p = par
   
            Ac, Ad, Ac2, Ad2, T, I, L, V = y

            beta = 10**(-log10beta)
            p = 10**log10p

            dAc = k12*Ad - k21*Ac
            dAd = k21*Ac - (k12 + c1)*Ad
            dAc2 = k34*Ad2 - k43*Ac2
            dAd2 = k43*Ac2 - (k34 + c2)*Ad2

            CcA = Ad/V1
            CcB = Ad2/V2
            A = (k1*CcA + k2*CcB)/(K + CcA + CcB)

            dT = d_T*(1.0 - T) - beta*V*T
            dI = (1.0 - f)*beta*V*T - d_I*I + a*L
            dL = f*beta*V*T - (a + d_L)*L
            dV = p*I - (c + A)*V
    
            return jnp.stack([dAc, dAd, dAc2, dAd2, dT, dI, dL, dV])


        @jax.jit
        def ode_solver(par, amt):

            adm_amount = jnp.array((0.0, amt, 0.0, amt, 0.0, 0.0, 0.0, 0.0))
            adm_amount_1 = jnp.array((0.0, amt, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

            IC = jnp.zeros((8,))
            IC = IC.at[4].set(1.0)
            IC = IC.at[1].set(amt)
            IC = IC.at[3].set(amt)
            IC = IC.at[7].set(0.1)
  
            def body_fun(i, state):

                sol_cur, IC_cur = state
            
                sol = jodeint(dydt, IC_cur, tspans[i], par)
                IC_next = sol.at[-1,:].get() + jnp.where(i%2==1, adm_amount, adm_amount_1)
                sol_next = sol_cur.at[i].set(sol.at[1:,:].get())
                return (sol_next, IC_next)
        
        
            sol_reserved = jnp.zeros((N_split,N_time-1,8))
            init_val = (sol_reserved, IC)
            sols,_ = jax.lax.fori_loop(0, N_split, body_fun, init_val)

            sol = jnp.vstack([IC[None,:], sols.reshape(-1,8)])


            CcA = jnp.log10(sol.at[:,1].get()/par.at[3].get())
            CcB = jnp.log10(sol.at[:,3].get()/par.at[7].get())
            V = jnp.log10(sol.at[:,7].get())
            #V = jnp.log10(jnp.maximum(sol.at[:,7].get(),20.0))
            V = jnp.log10(jnp.maximum(sol.at[:,7].get(),10**-7.0))
        
            return (CcA, CcB, V) #sol.at[:,0].get()
    
        return ode_solver
    


    def get_vir_solver(self, schedule, amt, alt=None):

        tspans, N_split, N_time = schedule

        output_dt = 0.1 #1.0
        end_time = schedule[0][-1][-1]
        output_n = jnp.floor(end_time/output_dt).astype(jnp.int64).item() + 1
        output_time = jnp.linspace(0.0, end_time, output_n)

        pred_time = jnp.append(jnp.array((0.0,)), schedule[0][:,1:].reshape(-1))

        adm_amount = jnp.array((0.0, amt, 0.0, amt, 0.0, 0.0, 0.0, 0.0))
        adm_amount_1 = jnp.array((0.0, amt, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

        IC = jnp.zeros((8,))
        IC = IC.at[4].set(1.0)
        IC = IC.at[1].set(amt)
        IC = IC.at[3].set(amt)
        IC = IC.at[7].set(0.1)
        
        sol_reserved = jnp.zeros((N_split,N_time-1,8))
        init_val = (sol_reserved, IC)
    
        f = 0.2	
        a = 0.04	
        d_T = 0.01
        d_I = 1.0
        c = 10.0
        d_L = 0.004

    
        def dydt(y, t, par):

            k21, k12, c1, V1, k34, k43, c2, V2, k1, k2, K, log10beta, log10p = par
   
            Ac, Ad, Ac2, Ad2, T, I, L, V = y

            beta = 10**(-log10beta)
            p = 10**log10p

            dAc = k12*Ad - k21*Ac
            dAd = k21*Ac - (k12 + c1)*Ad
            dAc2 = k34*Ad2 - k43*Ac2
            dAd2 = k43*Ac2 - (k34 + c2)*Ad2

            CcA = Ad/V1
            CcB = Ad2/V2
            A = (k1*CcA + k2*CcB)/(K + CcA + CcB)

            dT = d_T*(1.0 - T) - beta*V*T
            dI = (1.0 - f)*beta*V*T - d_I*I + a*L
            dL = f*beta*V*T - (a + d_L)*L
            dV = p*I - (c + A)*V
    
            return jnp.stack([dAc, dAd, dAc2, dAd2, dT, dI, dL, dV])


        if alt is None:

            @jax.jit
            def ode_solver(carry, par):
  
                def body_fun(i, state):

                    sol_cur, IC_cur = state
            
                    sol = jodeint(dydt, IC_cur, tspans[i], par)
                    IC_next = sol.at[-1,:].get() + adm_amount
                    sol_next = sol_cur.at[i].set(sol.at[1:,:].get())
                    return (sol_next, IC_next)
        
                sols,_ = jax.lax.fori_loop(0, N_split, body_fun, init_val)

                sol = jnp.vstack([IC[None,:], sols.reshape(-1,8)])

                CcA = jnp.log10(sol.at[:,1].get()/par.at[3].get())
                CcB = jnp.log10(sol.at[:,3].get()/par.at[7].get())
                V = jnp.log10(jnp.maximum(sol.at[:,7].get(),10**-7.0))

                CcA = jnp.interp(output_time, pred_time, CcA)
                CcB = jnp.interp(output_time, pred_time, CcB)
                V = jnp.interp(output_time, pred_time, V)
        
                return carry, jnp.stack([CcA, CcB, V]) #sol.at[:,0].get()
        
        else:

            @jax.jit
            def ode_solver(carry, par):    
  
                def body_fun(i, state):

                    sol_cur, IC_cur = state
            
                    sol = jodeint(dydt, IC_cur, tspans[i], par)
                    IC_next = sol.at[-1,:].get() + jnp.where(i%2==1, adm_amount, adm_amount_1)
                    sol_next = sol_cur.at[i].set(sol.at[1:,:].get())
                    return (sol_next, IC_next)        
        
                sols,_ = jax.lax.fori_loop(0, N_split, body_fun, init_val)

                sol = jnp.vstack([IC[None,:], sols.reshape(-1,8)])

                CcA = jnp.log10(sol.at[:,1].get()/par.at[3].get())
                CcB = jnp.log10(sol.at[:,3].get()/par.at[7].get())
                V = jnp.log10(jnp.maximum(sol.at[:,7].get(),10**-7.0))
                V = jnp.where(jnp.isnan(V), -7.0, V) ##

                CcA = jnp.interp(output_time, pred_time, CcA)
                CcB = jnp.interp(output_time, pred_time, CcB)
                V = jnp.interp(output_time, pred_time, V)
        
                return carry, jnp.stack([CcA, CcB, V]) #sol.at[:,0].get()
    
        return ode_solver
    


    
    def plot_heatmap(self, data, xlabel, ylabel, xtitle, ytitle, title, 
                     palette="viridis", vmin=None, vmax=None, save_name=None):
    
        if save_name is None:
            dpi = 100
        else:
            dpi = 600
    
        df = pd.DataFrame(data=data, index=ylabel, columns=xlabel)
        # col => x

        fig = plt.figure(figsize=(6,5), dpi=dpi)
        ax = fig.add_subplot(1,1,1)


        #sns.color_palette("ch:s=-.2,r=.6", as_cmap=True)
        #sns.color_palette("vlag", as_cmap=True)
        #vmin=-20, vmax=85
        # ax = sns.heatmap(data=df[::-1], cmap=sns.color_palette(palette, as_cmap=True),
        #                  linewidths=0.4, linecolor='black',
        #                  xticklabels=xlabel,
        #                  yticklabels=ylabel[::-1],
        #                  vmin=vmin, vmax=vmax,
        #                  annot=True, fmt=".1f")
        
        cmap = palette if isinstance(palette, mcolors.Colormap) else plt.get_cmap(palette)

        ax = sns.heatmap(data=df[::-1], cmap=cmap,
                         linewidths=0.4, linecolor='black',
                         xticklabels=xlabel,
                         yticklabels=ylabel[::-1],
                         vmin=vmin, vmax=vmax,
                         annot=True, fmt=".1f")

        ax.set_xlabel(xtitle,fontsize=15)
        ax.set_ylabel(ytitle,fontsize=15)
        ax.set_title(title)

        plt.tight_layout()   
    
        if save_name is None:
            plt.show()
        else:
            plt.savefig('figs/{}.pdf'.format(save_name), bbox_inches='tight')
            plt.close()



########################################################################################
