#!/usr/bin/env python3
"""Render saved marginal MAE/CI values only. No estimator, raw data, or resampling."""
from pathlib import Path
import argparse,csv,hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[r for r in csv.DictReader(args.metrics.open()) if r['metric']=='PB_MAE']
    assert len(rows)==28
    idx={(r['experiment'],r['target'],r['estimator']):r for r in rows}
    assert len(idx)==28
    names=['constant_median','intercept_only_log','ridge_core','ridge_hr_only','elastic_net','rbf_svr','random_forest']
    labels=['Median constant','Log-intercept','Ridge: HR + steps','Ridge: HR only','Elastic Net','RBF-SVR','Random forest']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'axes.titleweight':'bold'})
    fig,axes=plt.subplots(2,2,figsize=(8.1,6.65),sharex='row',sharey=True)
    fig.subplots_adjust(left=.215,right=.98,top=.935,bottom=.145,wspace=.075,hspace=.40)
    panels=[('temporal','LH','A  Temporal: LH'),('independent','LH','B  Participant-independent: LH'),
            ('temporal','E3G','C  Temporal: E3G'),('independent','E3G','D  Participant-independent: E3G')]
    plotted=[]
    for axis,(experiment,target,title) in zip(axes.flat,panels):
        for j,name in enumerate(names):
            row=idx[experiment,target,name]
            assert row['test_participants']=='20' and row['test_days']=='1677' and row['CI_level']=='0.95'
            value,lo,hi=[float(row[field]) for field in ['value','CI_low','CI_high']]
            assert lo<=value<=hi
            marker='D' if name in names[:2] else ('s' if name=='ridge_core' else 'o')
            filled=name in names[:3]
            artist=axis.errorbar(value,j,xerr=[[value-lo],[hi-value]],fmt=marker,
                color='black',ecolor='black',mec='black',mfc='black' if filled else 'white',
                markersize=5.2,capsize=2.5,elinewidth=.85,markeredgewidth=.9,zorder=3)
            line=artist.lines[0]
            assert list(line.get_xdata())==[value] and list(line.get_ydata())==[j]
            segment=artist.lines[2][0].get_segments()[0]
            assert abs(segment[0][0]-lo)<1e-12 and abs(segment[1][0]-hi)<1e-12
            plotted.append({**row,'figure_panel':title,'marker':marker,
                'role':'training-derived constant' if name in names[:2] else ('original Ridge' if name=='ridge_core' else 'post hoc fitted specification')})
        axis.set_title(title,fontsize=10.5,loc='left',pad=8)
        axis.set_yticks(range(7),labels,fontsize=10)
        axis.set_ylim(6.6,-.6)
        axis.tick_params(axis='y',length=0,pad=7)
        axis.tick_params(axis='x',labelsize=10)
        axis.grid(axis='x',color='.85',linewidth=.6,zorder=0)
        axis.set_axisbelow(True)
        axis.set_xlim(0,6 if target=='LH' else 100)
        axis.set_xticks([0,2,4,6] if target=='LH' else [0,25,50,75,100])
        axis.set_xlabel('Participant-balanced MAE '+('(mIU/mL)' if target=='LH' else '(ng/mL)'),fontsize=10.5)
    legend=[Line2D([],[],color='black',marker='D',linestyle='None',markersize=5.5,label='Training-derived constants'),
            Line2D([],[],color='black',marker='s',linestyle='None',markersize=5.5,label='Original Ridge'),
            Line2D([],[],color='black',marker='o',mfc='white',linestyle='None',markersize=5.5,label='Post hoc models')]
    fig.legend(handles=legend,loc='lower center',ncol=3,frameon=False,fontsize=9.7,
               handletextpad=.5,columnspacing=1.25,bbox_to_anchor=(.57,.028))
    assert len(plotted)==28
    fig.savefig(args.output,metadata={'Title':'Round 2 participant-balanced MAE and marginal 95% intervals',
        'Subject':'Saved aggregate values only; marginal intervals are not paired model-difference intervals.'})
    plt.close(fig)
    value_path=args.output.with_name('figure3_values.csv')
    with value_path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(plotted[0]));writer.writeheader();writer.writerows(plotted)
    check=dict(status='PASS',plotted_points=28,source_metric='PB_MAE',CI_level=.95,
        source_sha256=hashlib.sha256(args.metrics.read_bytes()).hexdigest(),
        all_point_and_interval_coordinates_checked=True,uncertainty_recalculated=False,
        new_model_fits=0,participant_data_accessed=False,original_primary_intervals_changed=False)
    args.output.with_name('figure3_checks.json').write_text(json.dumps(check,indent=2)+'\n')
    print(json.dumps(check,indent=2))

if __name__=='__main__':main()
