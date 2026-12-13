"""Generate reproducible regression figures and the offline Week 10 guide."""
from pathlib import Path
import ast
import base64
import json
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mistune
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parent
MD=ROOT/'Week_10_Exam_Study_Guide.md'
ASSETS=ROOT/'Week_10_Figures'


def guide_functions():
    env={'np':np,'pd':pd}
    for code in re.findall(r'```python\n(.*?)```',MD.read_text(encoding='utf-8'),re.S):
        tree=ast.parse(code)
        nodes=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'<guide>','exec'),env)
    return env


def save(fig,name):
    fig.savefig(ASSETS/name,dpi=150,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def make_figures(env):
    ASSETS.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    x=np.array([1.,2.,3.]);y=np.array([2.,2.,5.]);params=env['fit_ols'](x[:,None],y)
    pred=env['predict_ols'](x[:,None],params)
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    grid=np.linspace(.6,3.5,100);ax.plot(grid,params[0]+grid*params[1][0],color='#176c70',label='OLS line: y=1.5x')
    ax.scatter(x,y,color='#7543a0',s=55,label='Actual');ax.scatter(x,pred,color='#c34f15',s=35,label='Predicted')
    for xi,yi,pi in zip(x,y,pred):ax.plot([xi,xi],[pi,yi],'--',color='#c34f15',lw=2)
    ax.set_xlabel('x');ax.set_ylabel('y');ax.set_title('Vertical residuals: [.5, −1, .5]; MSE=.5');ax.legend();ax.grid(alpha=.2)
    save(fig,'01_small_fit.png')

    values=np.array([1.,2.,4.,5.]);methods=[(values-values.mean())/np.ptp(values),(values-values.min())/np.ptp(values),(values-values.mean())/values.std()]
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for ax,result,title in zip(axes,methods,['Mean-centered range','Min–max','Z-score, ddof=0']):
        ax.scatter(values,result,s=65,color='#176c70');ax.axhline(0,color='#a8bac8',lw=.7)
        for xi,yi in zip(values,result):ax.annotate(f'{yi:.3f}',(xi,yi),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xlabel('Original value');ax.set_ylabel('Transformed value');ax.set_title(title);ax.grid(alpha=.15)
    save(fig,'02_scaling_methods.png')

    columns=['sepal_length','sepal_width','petal_length','petal_width','class']
    df=pd.read_csv(ROOT/'iris.data',names=columns)
    X=df[['petal_length']];target=df['petal_width']
    Xtrain,Xtest,ytrain,ytest=train_test_split(X,target,test_size=.3,random_state=42)
    model=LinearRegression().fit(Xtrain,ytrain);pred_test=model.predict(Xtest);error=ytest.to_numpy()-pred_test
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    axes[0].scatter(Xtrain['petal_length'],ytrain,color='#8099b0',s=18,alpha=.55,label='Train')
    axes[0].scatter(Xtest['petal_length'],ytest,color='#c34f15',s=30,label='Test')
    grid=np.linspace(df['petal_length'].min(),df['petal_length'].max(),120)
    axes[0].plot(grid,model.predict(pd.DataFrame({'petal_length':grid})),color='#176c70',label='Training-fit line')
    axes[0].set_xlabel('Petal length (cm)');axes[0].set_ylabel('Petal width (cm)');axes[0].legend();axes[0].set_title('Continuous target: width from length')
    axes[1].scatter(pred_test,error,color='#7543a0',s=30);axes[1].axhline(0,color='#176c70',lw=1)
    axes[1].set_xlabel('Predicted width (cm)');axes[1].set_ylabel('Actual − predicted (cm)')
    metrics=env['regression_metrics'](ytest.to_numpy(),pred_test)
    axes[1].set_title(f"Held-out residuals; RMSE={metrics['rmse']:.3f} cm")
    for ax in axes:ax.grid(alpha=.2)
    save(fig,'03_iris_regression.png')

    labels=np.array([1,1,1,0,0,0,0,1])
    scores=np.array([.9,.7,.4,.8,.5,.3,.1,.6])
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
    for ax,threshold in zip(axes,[.3,.5,.8]):
        discrete=(scores>=threshold).astype(int)
        counts=env['binary_counts'](labels,discrete)
        cm=confusion_matrix(labels,discrete,labels=[0,1])
        ax.imshow(cm,cmap='Blues',vmin=0,vmax=4)
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=20,color='white' if cm[i,j]>=3 else '#102c40')
        ax.set_xticks([0,1],['Pred 0','Pred 1']);ax.set_yticks([0,1],['Actual 0','Actual 1'])
        precision=counts['tp']/(counts['tp']+counts['fp']) if counts['tp']+counts['fp'] else 0
        recall=counts['tp']/(counts['tp']+counts['fn'])
        ax.set_title(f'Threshold {threshold:.1f}\nPrecision {precision:.2f}; recall {recall:.2f}')
    save(fig,'04_threshold_metrics.png')

    x=np.array([0.,1.,2.]);prices=np.array([100.,200.,400.])
    model=LinearRegression().fit(x[:,None],np.log(prices));grid=np.linspace(0,2.2,100)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].scatter(x,np.log(prices),color='#7543a0');axes[0].plot(grid,model.predict(grid[:,None]),color='#176c70')
    axes[0].set_xlabel('Feature x');axes[0].set_ylabel('log(price)');axes[0].set_title('A line in log-price space')
    axes[1].scatter(x,prices,color='#7543a0');axes[1].plot(grid,np.exp(model.predict(grid[:,None])),color='#176c70')
    axes[1].set_xlabel('Feature x');axes[1].set_ylabel('Price');axes[1].set_title('Exponentiate to return to price units')
    for ax in axes:ax.grid(alpha=.2)
    save(fig,'05_log_price.png')

    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    ax.bar(['Group a','Group b'],[-10,10],color=['#c34f15','#176c70'],label='Mean actual − predicted')
    ax.axhline(0,color='#354e65',label='No signed error');ax.set_ylabel('Mean error (price units)')
    ax.set_title('Overall mean error 0; group-error range 20');ax.legend();ax.grid(axis='y',alpha=.2)
    save(fig,'06_group_errors.png')

    numeric=df[columns[:-1]].to_numpy();scaled=(numeric-numeric.mean(axis=0))/np.ptp(numeric,axis=0)
    mapping={'Iris-versicolor':0,'Iris-setosa':1,'Iris-virginica':2};y=df['class'].map(mapping).to_numpy()
    params=env['fit_ols'](scaled,y);score=env['predict_ols'](scaled,params)
    codes=np.array([0,1,2]);pred=codes[np.argmin(np.abs(score[:,None]-codes),axis=1)]
    cm=confusion_matrix(y,pred,labels=[0,1,2])
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    axes[0].scatter(np.arange(len(y)),y,s=13,color='#8099b0',label='Arbitrary true code')
    axes[0].plot(np.arange(len(y)),score,color='#c34f15',lw=1,label='Continuous fitted score')
    axes[0].set_xlabel('Row index in local Iris data');axes[0].set_ylabel('Encoded score');axes[0].legend(fontsize=8)
    axes[0].set_title('Lecture reproduction: full-data training scores')
    axes[1].imshow(cm,cmap='Blues');names=['0: versicolor','1: setosa','2: virginica']
    axes[1].set_xticks(range(3),names,rotation=25,ha='right');axes[1].set_yticks(range(3),names)
    for i in range(3):
        for j in range(3):axes[1].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=14,color='white' if cm[i,j]>30 else '#102c40')
    axes[1].set_xlabel('Nearest-code predicted');axes[1].set_ylabel('Actual');axes[1].set_title('Demo-only rule; not held-out performance')
    save(fig,'07_encoded_label_demo.png')
    return {'labels':labels,'scores':scores}


def line_demo():
    return '''<figure class="learning-panel line-demo"><figcaption><strong>Move the line and watch squared error</strong>
<p>The three actual points are (1,2), (2,2), (3,5). Purple points are actual, teal is the candidate line, and orange gaps are residuals. The chart keeps a fixed scale.</p></figcaption>
<label>Slope m: <input data-param="slope" type="range" min="0" max="2" step="0.05" value="1.5" aria-label="Candidate line slope"></label>
<label>Intercept b: <input data-param="bias" type="range" min="-1" max="1" step="0.05" value="0" aria-label="Candidate line intercept"></label>
<button type="button" class="best-line">Use least-squares fit</button>
<svg viewBox="0 0 620 390" role="img" aria-label="Three data points and the adjustable regression line"></svg>
<output aria-live="polite"></output></figure>'''


def threshold_demo(data):
    payload={'scores':data['scores'].tolist(),'labels':data['labels'].tolist()}
    return '''<figure class="learning-panel threshold-demo"><figcaption><strong>Change a binary decision threshold</strong>
<p>This is a separate synthetic binary-score example, not the Iris regression model. Predict 1 when score ≥ threshold. A denominator of zero displays “undefined.”</p></figcaption>
<label>Threshold: <input type="range" min="0" max="1" step="0.05" value="0.5" aria-label="Binary classification threshold"></label>
<div class="threshold-table"></div><output aria-live="polite"></output><script type="application/json" class="threshold-data">'''+json.dumps(payload)+'</script></figure>'


def main():
    env=guide_functions();data=make_figures(env)
    source=MD.read_text(encoding='utf-8')
    earlier=(ROOT.parent/'Week 5'/'Week_5_Exam_Study_Guide.html').read_text(encoding='utf-8')
    css=re.search(r'<style>(.*?)</style>',earlier,re.S).group(1)
    toolbar=re.search(r'<script>(.*?)</script>',earlier,re.S).group(1)
    body=mistune.create_markdown(escape=False,plugins=['table'])(source)
    entries=[]
    def heading(match):
        title=match.group(1);slug=re.sub(r'[^a-z0-9]+','-',re.sub('<[^>]+>','',title).lower()).strip('-')
        entries.append((slug,title));return f'<h2 id="{slug}">{title}</h2>'
    body=re.sub(r'<h2>(.*?)</h2>',heading,body)
    body=re.sub(r'(<table>.*?</table>)',r'<div class="table-scroll">\1</div>',body,flags=re.S)
    def embedded(match):
        path=ROOT/match.group(1);assert path.is_file()
        return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode('ascii')+'"'
    body=re.sub(r'src="(Week_10_Figures/[^"]+)"',embedded,body)
    for anchor,content in [('<h2 id="5-solve-a-one-feature-example-by-hand">',line_demo()),
                           ('<h2 id="18-assignment-extension-ames-house-price-preprocessing">',threshold_demo(data))]:
        assert body.count(anchor)==1,anchor
        body=body.replace(anchor,content+'\n'+anchor)
    extra_css='''
main img { display:block; max-width:100%; height:auto; margin:22px auto; border:1px solid #dbe3eb; border-radius:8px; }
.learning-panel { border:1px solid #c8dce4; border-radius:12px; padding:20px; margin:25px 0; background:#fcfefe; }
.learning-panel figcaption strong { color:#153c51; font-size:1.08rem; }
.learning-panel figcaption p { font-size:.9em; color:#526276; }
.learning-panel label { display:block; margin:10px 0; }
.learning-panel input[type=range] { width:230px; max-width:100%; vertical-align:middle; }
.learning-panel svg { display:block; width:100%; max-height:430px; background:white; }
.learning-panel output { display:block; margin-top:14px; font-size:.95em; font-weight:550; }
.threshold-table { overflow-x:auto; }
.threshold-table table { min-width:420px; }
.threshold-table .correct { background:#e1f2e9; }
.threshold-table .incorrect { background:#ffe5d6; }
@media print { .learning-panel { break-inside:avoid; } .learning-panel input,.best-line { display:none; } main img { max-height:170mm; object-fit:contain; } }
'''
    script='''
document.querySelectorAll('.line-demo').forEach(demo=>{
 const slope=demo.querySelector('[data-param="slope"]'),bias=demo.querySelector('[data-param="bias"]'),svg=demo.querySelector('svg'),ns='http://www.w3.org/2000/svg';
 const x=[1,2,3],y=[2,2,5],point=(x,y)=>[55+x*135,330-(y+2)*35];
 const element=(tag,attrs)=>{const e=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([key,value])=>e.setAttribute(key,String(value)));return e;};
 const render=()=>{
  const m=Number(slope.value),b=Number(bias.value);let sse=0;svg.replaceChildren();
  svg.append(element('line',{x1:55,y1:330,x2:595,y2:330,stroke:'#8a9dae'}),element('line',{x1:55,y1:15,x2:55,y2:330,stroke:'#8a9dae'}));
  for(let tick=0;tick<=4;tick++){const [px,py]=point(tick,-2);const text=element('text',{x:px,y:py+20,'text-anchor':'middle','font-size':13});text.textContent=String(tick);svg.append(text);}
  for(let tick=-2;tick<=7;tick++){const [px,py]=point(0,tick);const text=element('text',{x:px-10,y:py+4,'text-anchor':'end','font-size':12});text.textContent=String(tick);svg.append(text);}
  const a=point(0,b),end=point(4,b+m*4);svg.append(element('line',{x1:a[0],y1:a[1],x2:end[0],y2:end[1],stroke:'#176c70','stroke-width':3}));
  x.forEach((xi,i)=>{const pred=b+m*xi,actual=point(xi,y[i]),fitted=point(xi,pred);sse+=(y[i]-pred)**2;
   svg.append(element('line',{x1:actual[0],y1:actual[1],x2:fitted[0],y2:fitted[1],stroke:'#c34f15','stroke-width':3,'stroke-dasharray':'6 4'}),element('circle',{cx:actual[0],cy:actual[1],r:6,fill:'#7543a0'}),element('circle',{cx:fitted[0],cy:fitted[1],r:4,fill:'#c34f15'}));});
  demo.querySelector('output').textContent=`y_hat = ${b.toFixed(2)} + ${m.toFixed(2)}x · SSE ${sse.toFixed(3)} · MSE ${(sse/3).toFixed(3)}. Least-squares minimum: m=1.5, b=0, MSE=.5.`;
 };
 slope.addEventListener('input',render);bias.addEventListener('input',render);
 demo.querySelector('.best-line').addEventListener('click',()=>{slope.value='1.5';bias.value='0';render();});render();
});
document.querySelectorAll('.threshold-demo').forEach(demo=>{
 const {scores,labels}=JSON.parse(demo.querySelector('.threshold-data').textContent),slider=demo.querySelector('input');
 const render=()=>{
  const threshold=Number(slider.value);let tp=0,fp=0,tn=0,fn=0;
  const table=document.createElement('table'),header=document.createElement('tr');
  ['Sample','Score','Actual','Predicted'].forEach(label=>{const th=document.createElement('th');th.textContent=label;header.append(th);});table.append(header);
  scores.forEach((score,i)=>{const pred=score>=threshold?1:0;if(pred===1&&labels[i]===1)tp++;else if(pred===1)fp++;else if(labels[i]===0)tn++;else fn++;
   const row=document.createElement('tr');row.className=pred===labels[i]?'correct':'incorrect';
   [i,score.toFixed(2),labels[i],pred].forEach(value=>{const cell=document.createElement('td');cell.textContent=String(value);row.append(cell);});table.append(row);});
  const precision=tp+fp? (tp/(tp+fp)).toFixed(3):'undefined',recall=tp+fn?(tp/(tp+fn)).toFixed(3):'undefined';
  demo.querySelector('.threshold-table').replaceChildren(table);
  demo.querySelector('output').textContent=`Threshold ${threshold.toFixed(2)} · TP ${tp}, FP ${fp}, TN ${tn}, FN ${fn} · Precision ${precision}, recall ${recall}, accuracy ${((tp+tn)/scores.length).toFixed(3)}.`;
 };slider.addEventListener('input',render);render();
});
'''
    nav=''.join(f'<li><a href="#{slug}">{title}</a></li>' for slug,title in entries)
    html=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Week 10 MTech exam notes: linear regression, least squares, corrected Iris code, metrics and house-price assignment.">
<title>Week 10 Exam Study Guide</title><style>{css}\n{extra_css}</style></head><body><div class="layout">
<nav aria-label="Contents"><strong>Week 10 contents</strong><ol>{nav}</ol></nav><main><div class="toolbar">
<button id="answers" type="button">Expand all answers</button><button id="print" type="button">Print / Save as PDF</button></div>{body}</main></div>
<script>{toolbar}\n{script}</script></body></html>'''
    assert len(entries)==25
    assert html.count('<details>')==html.count('</details>')==7
    assert 'src="Week_10_Figures/' not in html
    MD.with_suffix('.html').write_text(html,encoding='utf-8')
    print('Created:',MD.with_suffix('.html'))
    print('Figures: 7 standalone PNGs; all HTML images embedded. Interactive demonstrations: 2.')


if __name__=='__main__':main()
