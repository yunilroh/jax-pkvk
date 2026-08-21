import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
#from lifelines.plotting import add_at_risk_counts

from statannotations.Annotator import Annotator

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


random.seed(0)
np.random.seed(0)

plt.rc('font', family='Helvetica', size= 15)
plt.rcParams.update({"text.latex.preamble": r'\usepackage{sfmath}'})


"""
Individual Patients
"""

def set_props(bplot, props):

    for patch, prop in zip(bplot['boxes'], props):
        patch.set(facecolor=prop['color'], edgecolor=prop['color'], alpha=0.5, linewidth=1)

    for patch, prop in zip(bplot['medians'], props):
        patch.set(color=prop['color'], linewidth=2)

    for patch, prop in zip(bplot['fliers'], props):
        patch.set(markeredgecolor=prop['color'])

    for i in range(len(props)):
        bplot['whiskers'][2*i+0].set(color=props[i]['color'], linewidth=2)
        bplot['whiskers'][2*i+1].set(color=props[i]['color'], linewidth=2)

    for i in range(len(props)):
        bplot['caps'][2*i+0].set(color=props[i]['color'], linewidth=2)
        bplot['caps'][2*i+1].set(color=props[i]['color'], linewidth=2)



def plot_bt(ax, y_list, props, sigma):
    xs = []
    ys = []
    for i in range(len(y_list)):
        y_i = y_list[i]
        x_i = i + sigma*np.random.randn(len(y_i))
        xs.append(x_i)
        ys.append(y_i)


    for i in range(len(y_list)):
        ax.scatter(xs[i], ys[i],
                   color='grey', s=60, linewidth=0, alpha=0.7)
        
    #for i in range(len(xs[0])):
    #    ax.plot([xs[0][i],xs[1][i]],[ys[0][i],ys[1][i]], color='grey', alpha=0.1)
    #for i in range(len(xs[2])):
    #    ax.plot([xs[2][i],xs[3][i]],[ys[2][i],ys[3][i]], color='grey', alpha=0.1)
           
    bplot = ax.boxplot(y_list, widths=0.7, patch_artist=True,
                       labels=['Sensitive', 'Resistant'],
                       positions=np.arange(len(y_list)))
    
    set_props(bplot, props)



def plot_bts(df, labels, props, sigma=0.1, loc_anno='outside', save_name=None):


    idx_s = df['Group']=='Sensitive'
    df_s = df.loc[idx_s]
    df_r = df.loc[~idx_s]

    if save_name is None:
        dpi = 100
    else:
        dpi = 600


    fig = plt.figure(figsize=(18,4.8), dpi=dpi)
    
    
    for i, label in enumerate(labels):
        input_list = [df_s[label].values, df_r[label].values]

        ax = fig.add_subplot(1,len(labels),i+1)
        plot_bt(ax, input_list, props, sigma)
        ax.grid(False)
        ax.spines[['right', 'top']].set_visible(False)

        if loc_anno == 'outside':
            ax.set_ylabel(label)
        else:
            ax.set_title(label)
        
        pairs = [[(0., 'Sensitive'),(1., 'Resistant')]]

        annotator = Annotator(ax, pairs, data=df, x='Xaxis', y=label, hue='Group')
        annotator.configure(test = 'Mann-Whitney', loc=loc_anno).apply_and_annotate()

    #plt.tight_layout()
    if save_name is None:
        plt.show()
    else:
        plt.savefig('figs/{}.pdf'.format(save_name), bbox_inches='tight')
        plt.close()



def plot_indiv_distributions(ids, rbd_indiv, auc_indiv, save_name=None):

    if save_name is None:
        dpi = 100
    else:
        dpi = 600

    fig = plt.figure(dpi=dpi)
    ax = fig.add_subplot(1, 1, 1)

    #ax.set_ylim(jnp.min(auc_indiv).item(), jnp.max(auc_indiv).item())
    #ax.set_xlim(jnp.min(rbd_indiv).item(), jnp.max(rbd_indiv).item())

    ax.set_xlim(10., 220.)
    ax.set_ylim(7.2, 7.9)

    for i in range(ids.shape[0]):

        if i > 6:
            col_text = 'tab:orange'#resistant
        else:
            col_text = 'tab:blue'#sensitive

        ax.annotate('{}'.format(ids[i]), xy=(rbd_indiv[i].item(), auc_indiv[i].item()), fontsize=24, color=col_text)
        
    ax.scatter([], [], c='tab:blue', label='Sensitive')
    ax.scatter([], [], c='tab:orange', label='Resistant')

    ax.set_xlabel('Rebound')
    ax.set_ylabel('log10AUC')
    ax.legend()
    ax.spines[['right', 'top']].set_visible(False)

    plt.tight_layout()

    if save_name is None:
        plt.show()
    else:
        plt.savefig('figs/{}.pdf'.format(save_name), bbox_inches='tight')
        plt.close()



def plot_km(df, palette, save_name=None):

    idx_s = df['Group']=='Sensitive'

    kmf_s = KaplanMeierFitter()
    kmf_s.fit(df.loc[idx_s]['Rebound'], df.loc[idx_s]['Event'], label='Sensitive')

    kmf_r = KaplanMeierFitter()
    kmf_r.fit(df.loc[~idx_s]['Rebound'], df.loc[~idx_s]['Event'], label='Resistant')


    pval = logrank_test(df.loc[idx_s]['Rebound'], df.loc[~idx_s]['Rebound'],
                        df.loc[idx_s]['Event'], df.loc[~idx_s]['Event']).p_value
    

    if save_name is None:
        dpi = 100
    else:
        dpi = 600


    fig = plt.figure(dpi=dpi)

    ax = fig.add_subplot(1,1,1)

    kmf_s.plot_survival_function(ax=ax, color=palette['Sensitive']['Ctrl'])
    kmf_r.plot_survival_function(ax=ax, color=palette['Resistant']['Ctrl'])


    ax.annotate('pval = {:.3e}'.format(pval), xy=(80,0.08), fontsize=15)

    ax.set_xlabel('Days')
    ax.set_ylabel('Survival rate')
    ax.legend(loc='upper right')
    ax.spines[['right', 'top']].set_visible(False)
    
    #ax.set_xlim([-10.0, 1000.0])
    #add_at_risk_counts(kmf_s, kmf_r, ax=ax, fontsize=10)
    plt.tight_layout()

    if save_name is None:
        plt.show()
    else:
        plt.savefig('figs/{}.pdf'.format(save_name), bbox_inches='tight')
        plt.close()





"""
Virtual Cohorts
"""

def plot_kms_combine(dfs, groups, palettes, save_name=None, plotdim=12):

    if save_name is None:
        dpi = 100
    else:
        dpi = 600

    if plotdim==21:
        fig = plt.figure(figsize=(6.4,9.6), dpi=dpi)
        ax1 = fig.add_subplot(2,1,1)
        ax2 = fig.add_subplot(2,1,2)   
        ax1.set_ylabel('Survival rate')
        ax2.set_ylabel('Survival rate')
        ax2.set_xlabel('Days')
    else:
        fig = plt.figure(figsize=(11.2,4.8), dpi=dpi)
        ax1 = fig.add_subplot(1,2,1)
        ax2 = fig.add_subplot(1,2,2) 
        ax1.set_xlabel('Days')
        ax2.set_xlabel('Days')
        ax1.set_ylabel('Survival rate')

    axes = [ax1, ax2]

    for i in range(2):
        df = dfs[i]
        group = groups[i]
        palette = palettes[i]
    
        ax = axes[i]

        idx_s = df['Schedule']=='Ctrl'

        kmf_s = KaplanMeierFitter()
        kmf_s.fit(df.loc[idx_s]['Rebound'], df.loc[idx_s]['Event'], label='Ctrl')

        kmf_r = KaplanMeierFitter()
        kmf_r.fit(df.loc[~idx_s]['Rebound'], df.loc[~idx_s]['Event'], label='Opt')

        pval = logrank_test(df.loc[idx_s]['Rebound'], df.loc[~idx_s]['Rebound'],
                            df.loc[idx_s]['Event'], df.loc[~idx_s]['Event']).p_value   

        kmf_s.plot_survival_function(ax=ax, color=palette['Ctrl'])
        kmf_r.plot_survival_function(ax=ax, color=palette['Opt'])

        # ax.annotate('pval = {:.3e}'.format(pval), xy=(650,0.6), fontsize=15)
 
        ax.set_title(group)
        ax.set_xlim([-10.0, 1000.0])
        ax.spines[['right', 'top']].set_visible(False)

        if plotdim==21:
            ax.set_ylabel('Survival rate')
            if i==0:
                ax.set_xlabel('')
            else:
                ax.set_xlabel('Days')
        else:
            ax.set_xlabel('Days')
            if i==0:
                ax.set_ylabel('Survival rate')

        #add_at_risk_counts(kmf_s, kmf_r, ax=ax, fontsize=10)

    plt.tight_layout()

    if save_name is None:
        plt.show()
    else:
        plt.savefig('figs/{}.pdf'.format(save_name), bbox_inches='tight')
        plt.close()



def plot_vir_trajs(v_stats, rbd_thres, output_time, palette, xlim=[-10., 1000.], ylim=[-8., 8.], save_name=None, plotdim=12):

    vs_med, vs_lower, vs_upper = v_stats[0]
    vr_med, vr_lower, vr_upper = v_stats[1]
    vs_med_a, vs_lower_a, vs_upper_a = v_stats[2]
    vr_med_a, vr_lower_a, vr_upper_a = v_stats[3]

    rbd_s = jnp.min(jnp.where(vs_med > rbd_thres, output_time, output_time[-1]))
    rbd_r = jnp.min(jnp.where(vr_med > rbd_thres, output_time, output_time[-1]))
    rbd_s_a = jnp.min(jnp.where(vs_med_a > rbd_thres, output_time, output_time[-1]))
    rbd_r_a = jnp.min(jnp.where(vr_med_a > rbd_thres, output_time, output_time[-1]))


    if save_name is None:
        dpi = 100
    else:
        dpi = 600


    if plotdim==21:
        fig = plt.figure(figsize=(6.4,9.6), dpi=dpi)
        ax = fig.add_subplot(2,1,1)
        ax1 = fig.add_subplot(2,1,2)   
    else:
        fig = plt.figure(figsize=(11.2,4.8), dpi=dpi)
        ax = fig.add_subplot(1,2,1)
        ax1 = fig.add_subplot(1,2,2) 

    ax.fill_between(output_time, vs_lower, vs_upper, alpha=0.2, color=palette['Sensitive']['Ctrl'])
    ax.fill_between(output_time, vs_lower_a, vs_upper_a, alpha=0.2, color=palette['Sensitive']['Opt'])
        
    ax.plot(output_time, vs_med, linewidth=2, label='Ctrl', color=palette['Sensitive']['Ctrl'])
    ax.plot(output_time, vs_med_a, linewidth=4, label='Opt', color=palette['Sensitive']['Opt'])

    ax.plot(xlim, [rbd_thres, rbd_thres], ':', linewidth=2, color='tab:green')
    ax.plot([rbd_s, rbd_s], ylim, ':', linewidth=2, color='tab:green')
    ax.annotate('{:.1f}'.format(rbd_s), xy=(rbd_s, 0.09*ylim[1]), fontsize=15, weight='bold')
    ax.plot([rbd_s_a, rbd_s_a], ylim, ':', linewidth=2, color='tab:green')
    ax.annotate('{:.1f}'.format(rbd_s_a), xy=(rbd_s_a, 0.09*ylim[1]), fontsize=15, weight='bold')

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.legend(loc='lower right')
    ax.set_title('Sensitive')

    ax1.fill_between(output_time, vr_lower, vr_upper, alpha=0.2, color=palette['Resistant']['Ctrl'])
    ax1.fill_between(output_time, vr_lower_a, vr_upper_a, alpha=0.2, color=palette['Resistant']['Opt'])

    ax1.plot(output_time, vr_med, linewidth=2, label='Ctrl', color=palette['Resistant']['Ctrl'])
    ax1.plot(output_time, vr_med_a, linewidth=4, label='Opt', color=palette['Resistant']['Opt'])

    ax1.plot(xlim, [rbd_thres, rbd_thres], ':', linewidth=2, color='tab:green')
    ax1.plot([rbd_r, rbd_r], ylim, ':', linewidth=2, color='tab:green')
    ax1.annotate('{:.1f}'.format(rbd_r), xy=(rbd_r, 0.09*ylim[1]), fontsize=15, weight='bold')
    ax1.plot([rbd_r_a, rbd_r_a], ylim, ':', linewidth=2, color='tab:green')
    ax1.annotate('{:.1f}'.format(rbd_r_a), xy=(rbd_r_a, 0.09*ylim[1]), fontsize=15, weight='bold')

    ax1.set_xlim(xlim)
    ax1.set_ylim(ylim)

    ax1.legend(loc='lower right')
    ax1.set_title('Resistant')


    if plotdim==21:   
        ax.set_ylabel('Plasma HIV-1 RNA (log10 copies/ml)', fontsize=15)
        ax1.set_ylabel('Plasma HIV-1 RNA (log10 copies/ml)', fontsize=15)
        ax1.set_xlabel('Days')
    else:
        ax.set_xlabel('Days')
        ax.set_ylabel('Plasma HIV-1 RNA (log10 copies/ml)', fontsize=15)
        ax1.set_xlabel('Days')
    
    ax.spines[['right', 'top']].set_visible(False)
    ax1.spines[['right', 'top']].set_visible(False)

    plt.tight_layout()

    if save_name is None:
        plt.show()
    else:
        plt.savefig('figs/{}.pdf'.format(save_name), bbox_inches='tight')
        plt.close()



def plot_distributions(df, labels, palette, hue, hue_order, save_name=None):

    med_x_0 = df.loc[df[hue]==hue_order[0]].loc[:,labels[0]].median()
    med_y_0 = df.loc[df[hue]==hue_order[0]].loc[:,labels[1]].median()

    med_x_1 = df.loc[df[hue]==hue_order[1]].loc[:,labels[0]].median()
    med_y_1 = df.loc[df[hue]==hue_order[1]].loc[:,labels[1]].median()


    if save_name is None:
        dpi = 100
    else:
        dpi = 600


    # Start with a square Figure.
    fig = plt.figure(figsize=(6.4, 6.4), dpi=dpi)
    # Add a gridspec with two rows and two columns and a ratio of 1 to 4 between
    # the size of the marginal Axes and the main Axes in both directions.
    # Also adjust the subplot parameters for a square plot.
    gs = fig.add_gridspec(2, 2,  width_ratios=(4, 1), height_ratios=(1, 4),
                          left=0.1, right=0.9, bottom=0.1, top=0.9,
                          wspace=0.05, hspace=0.05)
    # Create the Axes.
    ax_21 = fig.add_subplot(gs[1, 0])
    ax_11 = fig.add_subplot(gs[0, 0], sharex=ax_21)
    ax_22 = fig.add_subplot(gs[1, 1], sharey=ax_21)
    
    # no labels
    ax_11.tick_params(axis="x", labelbottom=False)
    ax_22.tick_params(axis="y", labelleft=False)

    # Plot
    sns.kdeplot(data=df, x=labels[0], y=labels[1], clip=((0, None), (None, None)),
                hue=hue, hue_order=hue_order, fill=True, ax=ax_21, alpha=0.7, palette=palette)
    sns.kdeplot(data=df, x=labels[0], y=labels[1], clip=((0, None), (None, None)),
                hue=hue, hue_order=hue_order, fill=False, ax=ax_21, alpha=0.7, palette=palette, levels=1)
    ax_21.plot(med_x_0, med_y_0, '*', color=palette[hue_order[0]], markersize=15)
    ax_21.plot(med_x_1, med_y_1, '*', color=palette[hue_order[1]], markersize=15)
    ax_21.annotate('({:.1f}, {:.1f})'.format(med_x_0, med_y_0), xy=(1.1*med_x_0, 0.98*med_y_0), fontsize=15, color=palette[hue_order[0]])
    ax_21.annotate('({:.1f}, {:.1f})'.format(med_x_1, med_y_1), xy=(1.1*med_x_1, 1.01*med_y_1), fontsize=15, color=palette[hue_order[1]])
    ax_21.grid('on')

    sns.kdeplot(data=df, x=labels[0], clip=(0,None), hue=hue, alpha=0.3, fill=True, ax=ax_11, palette=palette, legend=False)#, line_kws={'edgecolor':None})
    ylim = ax_11.get_ylim()
    ax_11.plot([med_x_0, med_x_0], ylim, '--', color=palette[hue_order[0]])
    ax_11.plot([med_x_1, med_x_1], ylim, '--', color=palette[hue_order[1]])
    ax_11.annotate('{:.1f}'.format(med_x_0), xy=(med_x_0, 0.7*ylim[1]), fontsize=15, color=palette[hue_order[0]])
    ax_11.annotate('{:.1f}'.format(med_x_1), xy=(med_x_1, 0.7*ylim[1]), fontsize=15, color=palette[hue_order[1]])
    ax_11.set_ylim(ylim)
    ax_11.spines[['right', 'top']].set_visible(False)

    sns.kdeplot(data=df, y=labels[1], hue=hue, alpha=0.3, fill=True, ax=ax_22, palette=palette, legend=False)
    xlim = ax_22.get_xlim()
    ax_22.plot(xlim, [med_y_0, med_y_0], '--', color=palette[hue_order[0]])
    ax_22.plot(xlim, [med_y_1, med_y_1], '--', color=palette[hue_order[1]])
    ax_22.annotate('{:.1f}'.format(med_y_0), xy=(0.7*xlim[1], 0.95*med_y_0), fontsize=15, color=palette[hue_order[0]])
    ax_22.annotate('{:.1f}'.format(med_y_1), xy=(0.7*xlim[1], 1.01*med_y_1), fontsize=15, color=palette[hue_order[1]])
    ax_22.set_xlim(xlim)
    ax_22.spines[['right', 'top']].set_visible(False)

    ax_11.set_yticks(np.array([0., 0.004]), labels=['0.000', '0.004'])
    ax_22.set_xticks(np.array([0., 1.0]), labels=['0.0', '1.0'])

    ax_21.set_xlim(0.,760.)
    ax_21.set_ylim(2.8,8.6)

    if save_name is None:
        
        plt.show()
    else:
        plt.savefig('figs/{}.pdf'.format(save_name), bbox_inches='tight')
        plt.close()