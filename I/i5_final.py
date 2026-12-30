"""Verify both archived routes offline. Optional replay reads the local archives."""
import argparse
import csv
from math import isfinite
from statistics import mean

import i5
from i5 import R, check, eq, percentile, read

OUT = R / '05-final'
FIELDS = ['route','metric','p05','median','p95','positive','undefined']


def collect():
    i5.verify()
    mapping = {(r['condition'],r['rating_key']):(r['wav_number'],r['fold'])
               for r in read(R/'03/verified_map.csv')}
    features = read(R/'04a/features.csv')
    check(len(features)==243 and mapping=={(r['condition'],r['rating_key']):
          (r['wav_number'],r['fold']) for r in features})
    check(all(len(r)==14 and all(isfinite(float(v)) for k,v in r.items()
                               if k!='condition') for r in features))
    base = read(R/'04/directions.csv')
    table = []
    for route,folder in [('B',R/'04'),('A',R/'04a')]:
        d,s,q = [read(folder/(n+'.csv')) for n in ('directions','splits','summary')]
        check((len(d),len(s),len(q))==(200,100,9))
        check({r['metric'] for r in q}==set(s[0])-{'split'})
        for ref,r in zip(base,d):
            for k in ('split','ntrain','ntest','liking_base_mae','spread_base_mae'):
                eq(ref[k],r[k])
            for t in ('liking','spread'):
                eq(r[t+'_gain'],1-float(r[t+'_model_mae'])/float(r[t+'_base_mae']))
            eq(r['difference'],float(r['liking_gain'])-float(r['spread_gain']))
        for j,r in enumerate(s):
            check(int(r['split'])==j+1)
            for k in set(r)-{'split'}:
                eq(r[k],mean(float(x[k]) for x in d[2*j:2*j+2]))
        for r in q:
            v = [float(x[r['metric']]) for x in s]
            check(all(map(isfinite,v)))
            stats = [percentile(v,p) for p in (.05,.5,.95)]+[sum(x>0 for x in v),0]
            for k,n in zip(FIELDS[2:],stats):
                eq(r[k],n)
            table.append([route,r['metric'],*stats])
    return table


def plot(table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','Source Han Sans SC']
                 if f in font_manager.get_font_names()),'sans-serif')
    plt.rcParams.update({'font.family':font,'font.size':12,'text.color':'#16344c'})
    fig,ax = plt.subplots(figsize=(10,5.4))
    fig.subplots_adjust(left=.23,right=.95,top=.77,bottom=.23)
    fig.text(.045,.89,'两条路线都更善于预测平均喜好',fontsize=21,weight='bold')
    fig.text(.045,.81,'相对同条件基线的平均绝对误差降幅   /   243 条合成单音，41 位听众')
    ax.set(xlim=(0,68),ylim=(-.6,4.6),yticks=[4,3,1,0],
           yticklabels=['B   平均喜好','B   评分分歧','A   平均喜好','A   评分分歧'])
    ax.set_xticks(range(0,61,10),[f'{v}%' for v in range(0,61,10)])
    ax.tick_params(length=0,pad=10,colors='#16344c')
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#e3eaef')
    ax.axhline(2,color='#e3eaef')
    for route,k,low,mid,high,*_ in table:
        if not k.endswith('_gain'):
            continue
        y = (3 if route=='B' else 0) + int(k.startswith('liking'))
        color = '#00776b' if k.startswith('liking') else '#ae4b1c'
        ax.plot([100*low,100*high],[y,y],lw=7,color=color,solid_capstyle='round')
        ax.scatter(100*mid,y,s=125,color=color,edgecolor='white',linewidth=2,zorder=3)
        ax.text(100*high+1.6,y,f'{mid:.1%}',va='center',weight='bold',color=color)
    fig.text(.045,.10,'B 使用实验条件和音色坐标，A 使用实验条件和录音特征。两者使用相同的听众和音色划分。',fontsize=10)
    fig.text(.045,.045,'圆点为 100 次分组的中位数，线段为第 5 至 95 百分位。每次分组先平均两个预测方向。',fontsize=10)
    fig.savefig(OUT/'comparison.png',dpi=150)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--build',action='store_true')
    p.add_argument('--replay',action='store_true')
    args = p.parse_args()
    table = collect()
    target = OUT/'summary.csv'
    if args.build:
        OUT.mkdir(exist_ok=True)
        with target.open('w',encoding='utf8',newline='') as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(table)
        plot(table)
    saved = read(target)
    check(len(saved)==len(table))
    for record,row in zip(saved,table):
        check([record[k] for k in FIELDS[:2]]==row[:2])
        for key,value in zip(FIELDS[2:],row[2:]):
            eq(record[key],value)
    print('I5 final OK: 243 features, 400 directions, 200 paired baselines, 18 summary rows')
    if args.replay:
        import i4a_check
        i5.replay()
        i4a_check.check()
