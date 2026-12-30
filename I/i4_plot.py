"""Plot locked I4 comparisons in percentage points."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
p = Path(__file__).parent/'runs'/'04'
with (p/'summary.csv').open() as f:
    data = {r['metric']:[float(r[k])*100 for k in ['p05','median','p95']] for r in csv.DictReader(f)}
font = next((k for k in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','Source Han Sans SC']
             if k in font_manager.get_font_names()),'sans-serif')
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':12})
navy,green,grey = '#173852','#00796f','#546779'
fig,ax = plt.subplots(figsize=(10,4.6))
fig.subplots_adjust(left=.15,right=.96,bottom=.29,top=.72)
fig.text(.05,.88,'面对新音色，哪一项预测改善更多？',fontsize=20,weight='bold',color=navy)
fig.text(.05,.77,'仅用实验条件和音色坐标预测，比较对象为训练集中同条件的目标均值。',color=grey)
ax.set_xlim(0,50)
ax.set_ylim(-.55,1.55)
ax.grid(axis='x',color='#dbe7eb')
ax.spines[['left','top','right']].set_visible(False)
ax.tick_params(length=0)
ax.set_yticks([1,0],['平均喜好','评分分歧'])
for y,k,color in [(1,'liking_gain',green),(0,'spread_gain','#ab4b22')]:
    lo,m,hi = data[k]
    ax.plot([lo,hi],[y,y],lw=6,color=color,solid_capstyle='round')
    ax.scatter(m,y,s=115,color=navy,zorder=3)
    ax.text(m,y+.22,f'{m:.1f}%',ha='center',color=navy,weight='bold',fontsize=15)
ax.set_xlabel('平均绝对误差相对降幅（%）')
fig.text(.05,.115,'点为 100 次听众划分的中位数，线段为第 5 至 95 百分位。每次先交换训练和测试听众，再平均两个方向。',color=grey,fontsize=10)
fig.text(.05,.04,'SoundLanguageLab   /   I4   ·   81 个音色坐标   ·   243 个刺激   ·   41 位听众   ·   坐标九折留出',color=grey,fontsize=10)
fig.savefig(p/'comparison.png',dpi=130)
