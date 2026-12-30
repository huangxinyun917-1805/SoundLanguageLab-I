"""Render the I4A summary from archived results."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter

out = Path(__file__).parent/'runs/04a'
with (out/'summary.csv').open() as f:
    data = {r['metric']:[100*float(r[k]) for k in ('p05','median','p95')]
            for r in csv.DictReader(f)}
font = next((s for s in ('Microsoft YaHei','SimHei','Noto Sans CJK SC','Source Han Sans SC')
             if s in font_manager.get_font_names()),'sans-serif')
plt.rcParams.update({'font.family':font,'font.size':12,'text.color':'#19384d'})
fig,ax = plt.subplots(figsize=(10,4.6))
fig.subplots_adjust(left=.16,right=.94,top=.72,bottom=.28)
fig.text(.055,.88,'声音特征对平均喜好的预测帮助更大',weight='bold',fontsize=20)
fig.text(.055,.77,'相对同条件基线，平均绝对误差降低了多少？   ·   243 条合成单音，41 位听众')
ax.set(xlim=(0,65),ylim=(-.52,1.62),yticks=[1,0],yticklabels=['平均喜好','评分分歧'])
ax.xaxis.set_major_formatter(PercentFormatter(100,0))
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=9,colors='#19384d')
ax.grid(axis='x',color='#dee7eb')
for y,key,color in [(1,'liking_gain','#007769'),(0,'spread_gain','#b04718')]:
    lo,m,hi = data[key]
    ax.plot([lo,hi],[y,y],lw=7,color=color,solid_capstyle='round')
    ax.scatter(m,y,s=130,color=color,edgecolor='white',linewidth=2,zorder=3)
    ax.text(m,y+.22,f'{m:.1f}%',color=color,ha='center',weight='bold',fontsize=15)
fig.text(.055,.105,'点表示 100 次听众分组的中位数，线段表示第 5 至 95 百分位。每次分组均交换训练和测试角色。',fontsize=10)
fig.text(.055,.04,'SoundLanguageLab   /   I4 A     ·     条件与 10 个声学特征     ·     音色坐标九折留出',fontsize=10)
fig.savefig(out/'comparison.png',dpi=150)
