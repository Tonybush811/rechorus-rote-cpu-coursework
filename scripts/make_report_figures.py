"""Build report figures from the recorded coursework results."""

import csv
import re
import statistics
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FONT = 'C:/Windows/Fonts/simhei.ttf'
COLORS = {'RoTE': '#1768A1', 'SASRec': '#DF7934', 'GRU4Rec': '#5A9B75'}
MODELS = list(COLORS)
DATASETS = [('Grocery_RoTE_99Unique', 'Grocery'), ('ML_1MTOPK_RoTE', 'MovieLens-1M')]


def font(size):
    return ImageFont.truetype(FONT, size)


def canvas(w=1800, h=760):
    im = Image.new('RGB', (w, h), 'white')
    return im, ImageDraw.Draw(im)


def save(im, name):
    im.save(OUT / name, optimize=True)


def diagram():
    im, d = canvas(1800, 640)
    title, body = font(38), font(27)
    d.text((60, 35), 'RoTE 时间旋转注意力流程', font=title, fill='#172B3A')
    boxes = [(65, 180, 345, 360, '交互时间戳\nUnix 秒'),
             (405, 180, 720, 360, 'UTC 累计序号\n年 · 月 · 日'),
             (790, 105, 1150, 270, 'Q：三尺度旋转\n1.5 / 1.0 / 0.5'),
             (790, 330, 1150, 495, 'K：三尺度旋转\n1.5 / 1.0 / 0.5'),
             (1240, 180, 1700, 360, '融合 Q、K\n缩放点积注意力')]
    for x1,y1,x2,y2,label in boxes:
        d.rounded_rectangle((x1,y1,x2,y2), radius=22, fill='#EAF3F8', outline='#7193A7', width=3)
        d.multiline_text(((x1+x2)/2,(y1+y2)/2), label, font=body, fill='#172B3A', anchor='mm', align='center', spacing=12)
    for a,b,c,e in [(345,270,405,270),(720,270,790,190),(720,270,790,415),(1150,190,1240,250),(1150,415,1240,300)]:
        d.line((a,b,c,e), fill='#52768B', width=5)
        d.polygon([(c,e),(c-15,e-10),(c-15,e+10)], fill='#52768B')
    d.text((780, 530), '频率基数：年 10^6 · 月 10^4 · 日 10^2；V 不旋转', font=body, fill='#344B5A')
    save(im, '01_method.png')


def summary():
    with (ROOT/'results'/'summary.csv').open(encoding='utf-8', newline='') as f:
        return {(r['dataset'],r['model']):r for r in csv.DictReader(f)}


def bars(rows):
    im,d=canvas(1800,800)
    d.text((60,25),'测试集 HR@10：三种子均值 ± 样本标准差',font=font(38),fill='#172B3A')
    for j,(dataset,label) in enumerate(DATASETS):
        x0=90+j*890
        d.text((x0,100),label,font=font(31),fill='#172B3A')
        baseline=670
        d.line((x0,baseline,x0+750,baseline),fill='#526675',width=3)
        for k,m in enumerate(MODELS):
            r=rows[(dataset,m)]; v=float(r['HR@10_mean']); sd=float(r['HR@10_std'])
            x=x0+65+k*235; top=baseline-int(v*540)
            d.rectangle((x,top,x+125,baseline),fill=COLORS[m])
            d.line((x+62,top-int(sd*540),x+62,top+int(sd*540)),fill='#192F3D',width=3)
            d.text((x-4,top-52),f'{v:.4f} ± {sd:.4f}',font=font(20),fill='#172B3A')
            d.text((x,690),m,font=font(25),fill='#172B3A')
        d.text((x0,735),'纵轴：HR@10，零刻度起',font=font(22),fill='#526675')
    save(im,'03_hr10_bars.png')


def dots(rows):
    im,d=canvas(1800,760)
    d.text((60,25),'测试集 NDCG@10：三种子均值 ± 样本标准差',font=font(38),fill='#172B3A')
    for j,(dataset,label) in enumerate(DATASETS):
        x0=100+j*880
        d.text((x0,110),label,font=font(31),fill='#172B3A')
        d.line((x0+250,620,x0+760,620),fill='#526675',width=3)
        for tick in range(6):
            x=x0+250+tick*510/5
            d.line((x,615,x,630),fill='#526675',width=2)
            d.text((x-18,640),f'{tick/10:.1f}',font=font(20),fill='#526675')
        for k,m in enumerate(MODELS):
            r=rows[(dataset,m)]; v=float(r['NDCG@10_mean']); sd=float(r['NDCG@10_std'])
            y=245+k*115; x=x0+250+int(v*1020); half=max(3,int(sd*1020))
            d.text((x0,y-30),m,font=font(27),fill=COLORS[m])
            d.line((x-half,y,x+half,y),fill=COLORS[m],width=5)
            d.ellipse((x-10,y-10,x+10,y+10),fill=COLORS[m])
            d.text((x0,y+8),f'{v:.4f} ± {sd:.4f}',font=font(20),fill='#172B3A')
    save(im,'04_ndcg10_dots.png')


PATTERN=re.compile(r'Epoch\s+(\d+)\s+loss=.*?dev=\(HR@10:[0-9.]+,NDCG@10:([0-9.]+)\)')


def curves():
    im,d=canvas(1800,800)
    d.text((60,25),'验证集 NDCG@10：逐轮均值与样本标准差',font=font(38),fill='#172B3A')
    for j,(dataset,label) in enumerate(DATASETS):
        x0=105+j*885; left=x0+70; top=165; bottom=635; width=690
        d.text((x0,95),label,font=font(31),fill='#172B3A')
        d.line((left,bottom,left+width,bottom),fill='#526675',width=3)
        d.line((left,top,left,bottom),fill='#526675',width=3)
        for tick in range(1,9):
            x=left+(tick-1)*width/7
            d.text((x-10,bottom+16),str(tick),font=font(19),fill='#526675')
        for tick in range(0,7):
            value=tick/10
            y=bottom-value*700
            if y>=top:
                d.line((left-7,y,left+width,y),fill='#E3E9EC',width=2)
                d.text((left-55,y-13),f'{value:.1f}',font=font(18),fill='#526675')
        for model in MODELS:
            series=[]
            for seed in range(3):
                path=ROOT/'results'/'logs'/'full'/f'{dataset}__{model}__seed{seed}.txt'
                vals=[float(v) for _,v in PATTERN.findall(path.read_text(encoding='utf-8', errors='replace'))]
                if len(vals)!=8: raise ValueError(f'Expected 8 epochs in {path}')
                series.append(vals)
            points=[]
            for epoch in range(8):
                vals=[s[epoch] for s in series]; mean=statistics.mean(vals); sd=statistics.stdev(vals)
                x=left+epoch*width/7; y=bottom-mean*700
                span=sd*700
                d.line((x,y-span,x,y+span),fill=COLORS[model],width=2)
                points.append((x,y))
            d.line(points,fill=COLORS[model],width=5)
            for x,y in points: d.ellipse((x-6,y-6,x+6,y+6),fill=COLORS[model])
        d.text((left,bottom+52),'轮次 1–8',font=font(22),fill='#526675')
    for k,m in enumerate(MODELS):
        d.rectangle((390+k*340,735,420+k*340,755),fill=COLORS[m])
        d.text((430+k*340,727),m,font=font(23),fill='#172B3A')
    save(im,'05_validation_curves.png')


if __name__=='__main__':
    data=summary()
    diagram(); bars(data); dots(data); curves()
    print(OUT)
