"""Generate reproducible matplotlib figures and an offline Week 9 HTML guide."""
from pathlib import Path
import ast
import base64
from html import escape
import json
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import mistune
from sklearn.datasets import load_wine, load_sample_image

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'Week_9_Figures'
MD = ROOT / 'Week_9_Exam_Study_Guide.md'


def get_pca():
    for code in re.findall(r'```python\n(.*?)```',MD.read_text(encoding='utf-8'),re.S):
        tree=ast.parse(code)
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='pca']
        if functions:
            env={'np':np}
            exec(compile(ast.Module(body=functions,type_ignores=[]),'<notes>','exec'),env)
            return env['pca']
    raise RuntimeError('PCA definition not found')


def save(fig,name):
    fig.savefig(ASSETS/name,dpi=150,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def map_plot(ax,M,title,vectors=None):
    t=np.linspace(0,2*np.pi,250)
    circle=np.vstack([np.cos(t),np.sin(t)])
    mapped=M@circle
    ax.plot(circle[0],circle[1],'--',color='#a8b7c5',label='Original unit circle')
    ax.plot(mapped[0],mapped[1],color='#176c70',lw=2,label='Transformed circle')
    for i,v in enumerate(vectors or []):
        color=['#c34f15','#7543a0'][i%2]
        ax.annotate('',xy=v,xytext=(0,0),arrowprops={'arrowstyle':'->','color':color,'alpha':.35,'lw':2})
        ax.annotate('',xy=M@v,xytext=(0,0),arrowprops={'arrowstyle':'->','color':color,'lw':2})
    ax.axhline(0,color='#ccd5de',lw=.7);ax.axvline(0,color='#ccd5de',lw=.7)
    ax.set_aspect('equal');ax.set_title(title);ax.grid(alpha=.15)


def projection_plot(ax,X,u,title):
    Xc=X-X.mean(axis=0);u=np.array(u,float)/np.linalg.norm(u)
    scores=Xc@u;P=np.outer(scores,u)
    ax.scatter(Xc[:,0],Xc[:,1],s=13,alpha=.45,color='#58758f',label='Centered original')
    ax.scatter(P[:,0],P[:,1],s=12,alpha=.7,color='#c34f15',label='Projected points')
    ends=np.array([scores.min(),scores.max()])
    ax.plot(ends*u[0],ends*u[1],color='#176c70',lw=2)
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.set_title(title)
    ax.set_xlabel('Centered feature 0');ax.set_ylabel('Centered feature 1')


def make_figures(pca):
    ASSETS.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    A=np.array([[2.,1.],[1.,2.]]);B=2*np.eye(2)
    v=np.array([1.,0.]);w=np.ones(2)/np.sqrt(2)
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
    for ax,M,title in zip(axes,[np.eye(2),B,A],['Identity: unchanged','2I: radius doubles','A: ellipse']):
        map_plot(ax,M,title,[v,w]);ax.set_xlim(-3.4,3.4);ax.set_ylim(-3.4,3.4)
    axes[0].legend(fontsize=8,loc='lower left')
    save(fig,'01_transformations.png')

    toy=np.array([[1.,2.],[2.,4.],[3.,6.]])
    Z,W,variances=pca(toy)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    axes[0].scatter(toy[:,0],toy[:,1],color='#176c70');axes[0].set_title('Original samples')
    axes[0].set_xlabel('Feature 0');axes[0].set_ylabel('Feature 1')
    projection_plot(axes[1],toy,W[:,0],'Centered PC1 projection: exact')
    axes[2].scatter(Z[:,0],np.zeros(len(Z)),color='#c34f15');axes[2].set_xlabel('PC1 score')
    axes[2].set_yticks([]);axes[2].set_title('Reduced data: one score per sample')
    for ax in axes:ax.grid(alpha=.2)
    save(fig,'02_toy_pca.png')

    wine=load_wine(as_frame=True);df=wine.data
    X=df[['total_phenols','od280/od315_of_diluted_wines']].to_numpy()
    Ztwo,Wtwo,vartwo=pca(X)
    fig,axes=plt.subplots(1,3,figsize=(13,4.8),layout='constrained')
    for ax,u,title in zip(axes,[[1,0],[0,1],Wtwo[:,0]],['Keep x only','Keep y only','PC1: maximum projected variance']):
        projection_plot(ax,X,u,title)
    axes[0].legend(fontsize=8)
    save(fig,'03_wine_projections.png')

    raw=df.to_numpy();scaled=(raw-raw.mean(axis=0))/raw.std(axis=0,ddof=1)
    Zraw,Wraw,varraw=pca(raw);Zstd,Wstd,varstd=pca(scaled)
    rawratio=varraw/varraw.sum();stdratio=varstd/varstd.sum();pcs=np.arange(1,14)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    axes[0].bar(pcs,rawratio*100,color='#c34f15');axes[0].set_title('Raw features: PC1 ≈ 99.8%')
    axes[1].bar(pcs,stdratio*100,color='#176c70',label='Individual PC')
    axes[1].plot(pcs,np.cumsum(stdratio)*100,'o-',color='#7543a0',label='Cumulative')
    axes[1].set_title('Sample-standardized features')
    for ax in axes:ax.set_xlabel('PC number');ax.set_ylabel('Explained variance (%)');ax.set_ylim(0,105);ax.set_xticks(pcs);ax.grid(axis='y',alpha=.2)
    axes[1].legend(fontsize=9)
    save(fig,'04_wine_variance.png')

    fig,ax=plt.subplots(figsize=(7,5.4),layout='constrained')
    for label,color in zip(np.unique(wine.target),['#176c70','#c34f15','#7543a0']):
        points=Zstd[wine.target.to_numpy()==label]
        ax.scatter(points[:,0],points[:,1],s=24,alpha=.8,color=color,label=f'Cultivar {label}')
    ax.set_xlabel(f'PC1 ({stdratio[0]*100:.1f}%)');ax.set_ylabel(f'PC2 ({stdratio[1]*100:.1f}%)')
    ax.set_title('Wine: standardized 13 features → first two PCs');ax.legend();ax.grid(alpha=.2)
    save(fig,'05_wine_scores.png')

    fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True,layout='constrained')
    for i,ax in enumerate(axes):
        ax.barh(df.columns,Wstd[:,i],color=['#176c70' if x>=0 else '#c34f15' for x in Wstd[:,i]])
        ax.axvline(0,color='#687d8e',lw=.7);ax.set_title(f'PC{i+1} feature weights');ax.set_xlabel('Eigenvector weight');ax.grid(axis='x',alpha=.2)
    save(fig,'06_wine_loadings.png')

    shear=np.array([[1.,2.],[0.,1.]])
    U,s,Vt=np.linalg.svd(shear);vectors=[Vt[0],Vt[1]]
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
    for ax,M,title in zip(axes,[Vt,np.diag(s)@Vt,U@np.diag(s)@Vt],['1. Vᵀ: orthogonal change','2. ΣVᵀ: stretch','3. UΣVᵀ: final shear']):
        map_plot(ax,M,title,vectors);ax.set_xlim(-3,3);ax.set_ylim(-3,3)
    save(fig,'07_svd_steps.png')

    img=load_sample_image('china.jpg').mean(axis=2)
    Ui,si,Vti=np.linalg.svd(img,full_matrices=False)
    images={0:img}
    for k in [5,20,50]:images[k]=(Ui[:,:k]*si[:k])@Vti[:k,:]
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,(k,image) in zip(axes.ravel(),images.items()):
        ax.imshow(image,cmap='gray',vmin=0,vmax=255);ax.axis('off')
        ax.set_title('Original grayscale' if k==0 else f'Rank {k}; MSE {np.mean((img-image)**2):.2f}')
    save(fig,'08_image_approximations.png')
    from PIL import Image
    for k,image in images.items():
        Image.fromarray(np.clip(image,0,255).astype('uint8')).save(ASSETS/f'image_rank_{k}.png')
    ranks=np.array([1,5,10,20,30,50,75,100,150,200])
    mses=np.array([np.sum(si[k:]**2)/img.size for k in ranks])
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    axes[0].semilogy(np.arange(1,len(si)+1),si,color='#176c70')
    axes[0].set_xlabel('Singular-value index');axes[0].set_ylabel('Singular value (log scale)');axes[0].set_title('Grayscale-image singular values')
    axes[1].plot(ranks,mses,'o-',color='#c34f15');axes[1].set_xlabel('Retained rank k');axes[1].set_ylabel('Mean squared reconstruction error');axes[1].set_title('More retained pieces → lower error')
    for ax in axes:ax.grid(alpha=.2)
    save(fig,'09_image_spectrum_error.png')
    return {'X':X,'W':Wtwo,'ratios':stdratio,'img':img,'images':images,'s':si}


def data_uri(path):
    return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode('ascii')


def projection_demo(X,W):
    centered=X-X.mean(axis=0)
    angle=float(np.degrees(np.arctan2(W[1,0],W[0,0]))%180)
    payload={'X':centered.tolist(),'pcAngle':angle}
    # Initial SVG is populated by JavaScript; explanatory saved plot remains above it.
    content='''<figure class="interactive-panel projection-demo"><figcaption><strong>Try different projection directions</strong>
<p>Blue points are centered Wine samples. Orange points are their projections. The line angle changes the retained sample variance and total squared reconstruction error.</p></figcaption>
<label>Projection angle: <input type="range" min="0" max="180" step="0.1" value="0" aria-label="Projection angle in degrees"></label>
<div class="projection-buttons"><button type="button" data-angle="0">x-axis</button><button type="button" data-angle="90">y-axis</button><button type="button" data-angle="pc">PC1</button></div>
<svg viewBox="0 0 620 430" role="img" aria-label="Centered Wine points and projections onto the chosen line"></svg>
<output aria-live="polite"></output><script type="application/json" class="projection-data">'''+json.dumps(payload)+'</script></figure>'
    return content


def image_demo(data):
    choices={}
    m,n=data['img'].shape
    for k,image in data['images'].items():
        choices[str(k)]={'src':data_uri(ASSETS/f'image_rank_{k}.png'),
                         'mse':float(np.mean((data['img']-image)**2)),
                         'values':int(m*n if k==0 else k*(m+n+1))}
    content='''<figure class="interactive-panel image-demo"><figcaption><strong>Choose an image approximation rank</strong>
<p>Every image uses the same 0–255 grayscale display range. Error is measured before clipping for display. Counts refer to scalar values, not JPEG file size.</p></figcaption>
<label>Image: <select aria-label="Image reconstruction rank"><option value="0">Original</option><option value="5">Rank 5</option><option value="20">Rank 20</option><option value="50">Rank 50</option></select></label>
<img alt="Original grayscale lecture image" src="'''+choices['0']['src']+'''">
<output aria-live="polite"></output><script type="application/json" class="image-options">'''+json.dumps(choices)+'</script></figure>'
    return content


def main():
    pca=get_pca();data=make_figures(pca)
    source=MD.read_text(encoding='utf-8')
    earlier=(ROOT.parent/'Week 5'/'Week_5_Exam_Study_Guide.html').read_text(encoding='utf-8')
    css=re.search(r'<style>(.*?)</style>',earlier,re.S).group(1)
    toolbar=re.search(r'<script>(.*?)</script>',earlier,re.S).group(1)
    body=mistune.create_markdown(escape=False,plugins=['table'])(source)
    entries=[]
    def heading(match):
        title=match.group(1)
        slug=re.sub(r'[^a-z0-9]+','-',re.sub('<[^>]+>','',title).lower()).strip('-')
        entries.append((slug,title));return f'<h2 id="{slug}">{title}</h2>'
    body=re.sub(r'<h2>(.*?)</h2>',heading,body)
    body=re.sub(r'(<table>.*?</table>)',r'<div class="table-scroll">\1</div>',body,flags=re.S)
    def image_replace(match):
        path=ROOT/match.group(1)
        assert path.is_file(),path
        return 'src="'+data_uri(path)+'"'
    body=re.sub(r'src="(Week_9_Figures/[^"]+)"',image_replace,body)
    for anchor,content in [('<h2 id="11-why-raw-full-wine-pca-is-dominated-by-units">',projection_demo(data['X'],data['W'])),
                           ('<h2 id="21-storage-counts-and-compression-limits">',image_demo(data))]:
        assert body.count(anchor)==1,anchor
        body=body.replace(anchor,content+'\n'+anchor)
    nav=''.join(f'<li><a href="#{slug}">{title}</a></li>' for slug,title in entries)
    extra_css='''
main img { display:block; max-width:100%; height:auto; margin:22px auto; border:1px solid #dbe3eb; border-radius:8px; }
.interactive-panel { border:1px solid #c8dce4; border-radius:12px; padding:20px; margin:25px 0; background:#fcfefe; }
.interactive-panel figcaption strong { color:#153c51; font-size:1.08rem; }
.interactive-panel figcaption p { font-size:.9em; color:#526276; }
.interactive-panel svg { display:block; width:100%; max-height:500px; background:white; }
.interactive-panel output { display:block; margin-top:14px; font-size:.95em; font-weight:550; }
.projection-buttons { display:flex; gap:8px; flex-wrap:wrap; margin:12px 0; }
.interactive-panel input[type=range] { width:200px; max-width:100%; vertical-align:middle; }
.interactive-panel select { padding:7px 12px; margin:10px; font:inherit; border-radius:6px; border:1px solid #768b9f; }
.projection-demo svg .source-point { fill:#58758f; opacity:.4; }
.projection-demo svg .projected-point { fill:#c34f15; opacity:.65; }
.projection-demo svg .projection-line { stroke:#176c70; stroke-width:3; }
@media print { .interactive-panel { break-inside:avoid; } .projection-buttons,.interactive-panel input,.interactive-panel select { display:none; } main img { max-height:170mm; object-fit:contain; } }
'''
    script='''
document.querySelectorAll('.projection-demo').forEach(demo=>{
 const {X,pcAngle}=JSON.parse(demo.querySelector('.projection-data').textContent);
 const slider=demo.querySelector('input'),svg=demo.querySelector('svg'),ns='http://www.w3.org/2000/svg';
 const maxNorm=Math.max(...X.map(p=>Math.hypot(...p)))*1.15,scale=175/maxNorm;
 const coords=([x,y])=>[310+x*scale,205-y*scale];
 const element=(tag,attrs)=>{const e=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([key,value])=>e.setAttribute(key,String(value)));return e;};
 const render=()=>{
  const angle=Number(slider.value),radians=angle*Math.PI/180,u=[Math.cos(radians),Math.sin(radians)];
  const scores=X.map(([x,y])=>x*u[0]+y*u[1]),mean=scores.reduce((a,b)=>a+b,0)/scores.length;
  const variance=scores.reduce((sum,t)=>sum+(t-mean)**2,0)/(scores.length-1);
  let error=0;svg.replaceChildren();
  svg.append(element('line',{x1:30,y1:205,x2:590,y2:205,stroke:'#d0dae3'}),element('line',{x1:310,y1:20,x2:310,y2:395,stroke:'#d0dae3'}));
  const a=coords(u.map(v=>-maxNorm*v)),b=coords(u.map(v=>maxNorm*v));
  svg.append(element('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],class:'projection-line'}));
  X.forEach((point,i)=>{
   const original=coords(point),projected=[scores[i]*u[0],scores[i]*u[1]],p=coords(projected);
   error+=(point[0]-projected[0])**2+(point[1]-projected[1])**2;
   svg.append(element('circle',{cx:original[0],cy:original[1],r:2.5,class:'source-point'}),element('circle',{cx:p[0],cy:p[1],r:2.5,class:'projected-point'}));
  });
  demo.querySelector('output').textContent=`Angle ${angle.toFixed(1)}° · Retained sample variance ${variance.toFixed(4)} · Total squared reconstruction error ${error.toFixed(4)}. PC1 angle ≈ ${pcAngle.toFixed(1)}°.`;
 };
 slider.addEventListener('input',render);
 demo.querySelectorAll('[data-angle]').forEach(button=>button.addEventListener('click',()=>{slider.value=button.dataset.angle==='pc'?String(pcAngle):button.dataset.angle;render();}));
 slider.value=String(pcAngle);render();
});
document.querySelectorAll('.image-demo').forEach(demo=>{
 const choices=JSON.parse(demo.querySelector('.image-options').textContent),select=demo.querySelector('select'),img=demo.querySelector('img');
 const render=()=>{const k=select.value,item=choices[k];img.src=item.src;img.alt=k==='0'?'Original grayscale lecture image':`Rank ${k} approximation of the lecture image`;
  demo.querySelector('output').textContent=`${k==='0'?'Original':`Rank ${k}`} · Mean squared reconstruction error ${item.mse.toFixed(2)} · Stored scalar values ${item.values.toLocaleString('en-US')}.`;};
 select.addEventListener('change',render);render();
});
'''
    html=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Week 9 beginner MTech exam notes: projections, PCA, SVD, Wine data visualization and image compression.">
<title>Week 9 Exam Study Guide</title><style>{css}\n{extra_css}</style></head><body><div class="layout">
<nav aria-label="Contents"><strong>Week 9 contents</strong><ol>{nav}</ol></nav><main><div class="toolbar">
<button id="answers" type="button">Expand all answers</button><button id="print" type="button">Print / Save as PDF</button></div>{body}</main></div>
<script>{toolbar}\n{script}</script></body></html>'''
    assert len(entries)==26
    assert html.count('<details>')==html.count('</details>')==7
    assert 'src="Week_9_Figures/' not in html
    MD.with_suffix('.html').write_text(html,encoding='utf-8')
    print('Created:',MD.with_suffix('.html'))
    print('Standalone plot PNGs: 9; rank-preview PNGs: 4; all HTML images embedded; interactive demos: 2.')


if __name__=='__main__':main()
