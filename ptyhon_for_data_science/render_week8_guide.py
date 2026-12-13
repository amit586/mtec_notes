"""Render the Week 8 guide with offline matrix and geometry demonstrations."""
from pathlib import Path
from html import escape
import json
import re
import numpy as np
import mistune

ROOT = Path(__file__).resolve().parent
MD = ROOT / 'Week_8_Exam_Study_Guide.md'


def table(values, *, headings=None, labels=None, precision=3, extra_class=''):
    a = np.asarray(values)
    if a.ndim==1:
        a=a[None,:]
    result=f'<div class="table-scroll"><table class="matrix-table {extra_class}">'
    if headings:
        result+='<thead><tr>' + ('<th></th>' if labels else '')
        result+=''.join(f'<th scope="col">{escape(str(h))}</th>' for h in headings)+'</tr></thead>'
    result+='<tbody>'
    for i,row in enumerate(a):
        result+='<tr>'
        if labels:
            result+=f'<th scope="row">{escape(str(labels[i]))}</th>'
        for j,value in enumerate(row):
            text=f'{float(value):.{precision}f}'.rstrip('0').rstrip('.') if np.issubdtype(a.dtype,np.number) else str(value)
            result+=f'<td data-row="{i}" data-col="{j}">{escape(text)}</td>'
        result+='</tr>'
    return result+'</tbody></table></div>'


def figure(title, explanation, content, *, classes=''):
    return f'<figure class="matrix-figure {classes}"><figcaption><strong>{escape(title)}</strong><p>{escape(explanation)}</p></figcaption>{content}</figure>'


def before(body, anchor, content):
    assert body.count(anchor)==1,anchor
    return body.replace(anchor,'<!-- WEEK8-VISUAL -->\n'+content+'\n'+anchor)


def multiplication():
    A=[[1,2],[3,4]];B=[[5,6],[7,8]]
    content='<div class="matrix-flex"><div><strong>A</strong>'+table(A,extra_class='factor-a')+'</div>'
    content+='<div><strong>B</strong>'+table(B,extra_class='factor-b')+'</div>'
    content+='<div><strong>A @ B: choose an output entry</strong><table class="product-output"><tbody>'
    for i,row in enumerate(np.array(A)@np.array(B)):
        content+='<tr>'+''.join(f'<td><button type="button" data-i="{i}" data-j="{j}">{value}</button></td>' for j,value in enumerate(row))+'</tr>'
    content+='</tbody></table></div></div><output aria-live="polite"></output>'
    content+='<script type="application/json" class="product-data">'+json.dumps({'A':A,'B':B})+'</script>'
    return figure('Matrix product: click one answer to see its calculation',
                  'A row of A and a column of B determine each output entry. Indices shown below start at zero.',content,classes='product-demo')


def gaussian():
    M=np.array([[2.,1.,-1.,8.],[-3.,-1.,2.,-11.],[-2.,1.,2.,-3.]])
    frames=[{'M':M.tolist(),'row':None,'message':'Start: the three equations in augmented form [A | b].'}]
    M[1]+=1.5*M[0]
    frames.append({'M':M.tolist(),'row':1,'message':'R2 ← R2 + 1.5 R1. The x coefficient becomes −3 + 1.5×2 = 0.'})
    M[2]+=M[0]
    frames.append({'M':M.tolist(),'row':2,'message':'R3 ← R3 + R1. The x coefficient becomes −2 + 2 = 0.'})
    M[2]-=4*M[1]
    frames.append({'M':M.tolist(),'row':2,'message':'R3 ← R3 − 4 R2. The y coefficient becomes 2 − 4×0.5 = 0. Back substitution gives z=−1, y=3, x=2.'})
    content='<div class="elimination-grid"></div><output aria-live="polite"></output>'
    content+='<div class="demo-controls"><button type="button" data-elim="back">Previous</button>'
    content+='<button type="button" data-elim="next">Next row operation</button><button type="button" data-elim="reset">Reset</button></div>'
    content+='<script type="application/json" class="elimination-data">'+json.dumps(frames)+'</script>'
    return figure('Gaussian elimination: rewrite the equations step by step',
                  'The last column is b, not another unknown. The highlighted row receives the operation, including its right-side value.',content,classes='elimination-demo')


def line_diagram(kind):
    # Coordinate range x=-1..5 and y=-1..4, rendered consistently in all three panels.
    def point(x,y):return (55+(x+1)*44,245-(y+1)*44)
    desc={'none':'Two parallel distinct lines: no intersection.',
          'unique':'Two lines intersect at (1,1): one solution.',
          'infinite':'Both equations describe the same line: infinitely many solutions.'}[kind]
    parts=[f'<svg viewBox="0 0 360 310" role="img" aria-label="{desc}">']
    for n in range(6):
        x0,y0=point(n,-1);x1,y1=point(n,4)
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#e4ebf1"/>')
    for n in range(5):
        x0,y0=point(-1,n);x1,y1=point(5,n)
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#e4ebf1"/>')
    for a,b in [((-1,0),(5,0)),((0,-1),(0,4))]:
        x0,y0=point(*a);x1,y1=point(*b)
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#5d7080" stroke-width="2"/>')
    funcs=[lambda x:(3-x)/2]
    funcs.append({'none':lambda x:(7-2*x)/4,'unique':lambda x:(5-2*x)/3,'infinite':lambda x:(6-2*x)/4}[kind])
    for i,fn in enumerate(funcs):
        x0,y0=point(-1,fn(-1));x1,y1=point(5,fn(5))
        dash=' stroke-dasharray="8 5"' if i else ''
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{["#176c70","#c34f15"][i]}" stroke-width="4"{dash}/>')
    if kind=='unique':
        x,y=point(1,1)
        parts.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#633296"/><text x="{x+10}" y="{y-10}">(1,1)</text>')
    parts.append('<text x="325" y="214">x</text><text x="108" y="20">y</text>'
                 f'<text x="180" y="291" text-anchor="middle" font-size="13">{escape(kind.title())}: solution count</text></svg>')
    return ''.join(parts)


def determinant_diagram(A,title):
    A=np.array(A,dtype=float)
    source=np.array([[0,0],[1,0],[1,1],[0,1]])
    target=source@A.T
    combined=np.vstack([source,target]);lo=combined.min(axis=0)-.6;hi=combined.max(axis=0)+.6
    def pt(v):return (45+300*(v[0]-lo[0])/(hi[0]-lo[0]),280-230*(v[1]-lo[1])/(hi[1]-lo[1]))
    polygon=lambda vals:' '.join(f'{x:.1f},{y:.1f}' for x,y in map(pt,vals))
    det=round(float(np.linalg.det(A)),6)
    parts=[f'<svg viewBox="0 0 400 330" role="img" aria-label="{escape(title)}; determinant {det}">',
           f'<polygon points="{polygon(source)}" fill="#dce6f2" stroke="#61778c" stroke-width="2"/>',
           f'<polygon points="{polygon(target)}" fill="#b8e4d5" fill-opacity=".65" stroke="#176c70" stroke-width="3"/>']
    for label,v in zip(['0','A e1','A(e1+e2)','A e2'],target):
        x,y=pt(v)
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#153c51"/>'
                     f'<text x="{x+5:.1f}" y="{y-6:.1f}" font-size="12">{label}</text>')
    parts.append(f'<text x="200" y="315" text-anchor="middle">det(A) = {det:g}</text></svg>')
    return ''.join(parts)


def eigen_diagram(v,lam,label,ident):
    v=np.array(v,float);mapped=lam*v
    def pt(a):return (190+a[0]*42,175-a[1]*42)
    parts=[f'<svg viewBox="0 0 400 350" role="img" aria-label="{escape(label)}">',
           f'<defs><marker id="{ident}-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           '<path d="M0 0 L10 5 L0 10Z" fill="context-stroke"/></marker></defs>',
           '<line x1="30" y1="175" x2="360" y2="175" stroke="#c3ced8"/><line x1="190" y1="25" x2="190" y2="315" stroke="#c3ced8"/>']
    # Draw transformed vector first, then the shorter original so both remain visible.
    for vec,color,width,dash in [(mapped,'#c34f15',5,''),(v,'#176c70',3,' stroke-dasharray="5 3"')]:
        x,y=pt(vec)
        parts.append(f'<line x1="190" y1="175" x2="{x}" y2="{y}" stroke="{color}" stroke-width="{width}"{dash} marker-end="url(#{ident}-arrow)"/>')
    x,y=pt(mapped)
    parts.append(f'<text x="{x+8}" y="{y-6}" font-size="13">Kv = {list(map(int,mapped))}</text>'
                 f'<text x="200" y="335" text-anchor="middle">λ = {lam}; v = {list(map(int,v))}</text></svg>')
    return ''.join(parts)


def main():
    source=MD.read_text(encoding='utf-8')
    older=(ROOT.parent/'Week 5'/'Week_5_Exam_Study_Guide.html').read_text(encoding='utf-8')
    base_css=re.search(r'<style>(.*?)</style>',older,re.S).group(1)
    base_script=re.search(r'<script>(.*?)</script>',older,re.S).group(1)
    body=mistune.create_markdown(escape=False,plugins=['table'])(source)
    headings=[]
    def heading(match):
        title=match.group(1)
        slug=re.sub(r'[^a-z0-9]+','-',re.sub('<[^>]+>','',title).lower()).strip('-')
        headings.append((slug,title))
        return f'<h2 id="{slug}">{title}</h2>'
    body=re.sub(r'<h2>(.*?)</h2>',heading,body)
    body=re.sub(r'(<table>.*?</table>)',r'<div class="table-scroll">\1</div>',body,flags=re.S)
    marks=np.array([[78,85,62,90],[92,88,79,65],[55,60,70,82],[88,95,91,73],[70,65,58,88]])
    names=['Asha','Ravi','Meena','Kiran','Arjun'];subjects=['Maths','Physics','Chemistry','English']
    body=before(body,'<h2 id="3-translate-mathematical-notation-into-shapes">',figure(
        'Read the dataset as a labeled matrix','Select Ravi by row 1, or Maths by column 0. Each cell is one student’s mark in one subject.',
        table(marks,headings=subjects,labels=names)))
    body=before(body,'<h2 id="7-broadcasting-inspect-shapes-from-the-right">',multiplication())
    M=np.arange(12).reshape(3,4);r=np.array([10,20,30,40])
    body=before(body,'<h2 id="8-reductions-the-named-axis-disappears">',figure(
        'Broadcasting: one offset per column','The four offsets are reused for all three rows; broadcasting does not sum entries.',
        '<div class="matrix-flex"><div><strong>M: (3,4)</strong>'+table(M)+'</div>'
        '<div><strong>r: (4,)</strong>'+table(r)+'</div><div><strong>M+r: (3,4)</strong>'+table(M+r)+'</div></div>'))
    body=before(body,'<h2 id="9-normalize-rows-and-standardize-columns">',figure(
        'Two ways to reduce the marks matrix','Column totals have four entries; row totals have five. These are different reductions, not different arrangements of the same result.',
        '<div class="matrix-flex"><div><strong>Subject totals: axis=0</strong>'+table(marks.sum(axis=0),headings=subjects)+'</div>'
        '<div><strong>Student totals: axis=1</strong>'+table(marks.sum(axis=1)[:,None],labels=names,headings=['Total'])+'</div></div>'))
    body=before(body,'<h2 id="10-diagonal-matrices-scale-rows-or-columns">',figure(
        'Asha’s row shares: every entry divided by 315','This is a share of one student’s total, not a subject z-score. Rounded entries can sum slightly differently from 1.',
        table(marks[0]/marks[0].sum(),headings=subjects,precision=4)))
    A=np.array([[1,2,3],[4,5,6]])
    body=before(body,'<h2 id="11-elementary-row-operations-and-determinant-changes">',figure(
        'Diagonal scaling: the side of multiplication matters','Left: rows multiply by 10 and 100. Right: columns multiply by 1, 0 and −1.',
        '<div class="matrix-flex"><div><strong>A</strong>'+table(A)+'</div>'
        '<div><strong>diag(10,100) @ A</strong>'+table(np.diag([10,100])@A)+'</div>'
        '<div><strong>A @ diag(1,0,−1)</strong>'+table(A@np.diag([1,0,-1]))+'</div></div>'))
    body=before(body,'<h2 id="13-a-small-elimination-implementation">',gaussian())
    content='<div class="geometry-grid">'
    for kind in ['none','unique','infinite']:
        content+='<div><strong>'+{'none':'No solution','unique':'One solution','infinite':'Infinitely many'}[kind]+'</strong>'+line_diagram(kind)+'</div>'
    content+='</div><p class="visual-note">Solid teal: x+2y=3. Dashed orange: the second equation of each lecture example. Coincident lines overlap exactly.</p>'
    body=before(body,'<h2 id="15-matrix-product-properties-and-weighted-scores">',figure(
        'Rank examples viewed as lines','A solution must lie on both lines. Parallel distinct lines never meet; intersecting lines meet once; coincident lines share every point.',content))
    weights=np.array([.3,.3,.2,.2]);score=marks@weights
    score_svg='<svg viewBox="0 0 650 285" role="img" aria-label="Weighted scores for the five students">'
    for i,(name,value) in enumerate(zip(names,score)):
        y=20+i*48
        score_svg+=f'<text x="90" y="{y+23}" text-anchor="end">{name}</text><rect x="110" y="{y}" width="{value*4.7:.1f}" height="32" rx="5" fill="#176c70"/>'
        score_svg+=f'<text x="{120+value*4.7:.1f}" y="{y+23}">{value:.1f}</text>'
    score_svg+='</svg>'
    body=before(body,'<h2 id="16-dot-product-outer-product-and-orthogonality">',figure(
        'Output: final weighted scores','The four subject weights add to 1. Each score is one row’s dot product with [.3,.3,.2,.2].',score_svg))
    body=before(body,'<h2 id="18-inverse-and-solving-ax-b">',figure(
        'Determinant geometry: transform the unit square','Grey is the original unit square; teal is its image. The panels fit their own coordinate ranges, so compare the stated determinants rather than screen areas.',
        '<div class="geometry-grid"><div><strong>A=[[1,2],[3,4]]: area factor 2</strong>'+determinant_diagram([[1,2],[3,4]],'Area doubles and orientation reverses')+'</div>'
        '<div><strong>A=[[1,2],[2,4]]: area collapses to zero</strong>'+determinant_diagram([[1,2],[2,4]],'The transformed square collapses to a line')+'</div></div>'))
    norm_svg='''<svg viewBox="0 0 470 330" role="img" aria-label="The vector 3 minus 4 forms a right triangle with lengths 3, 4 and 5">
<line x1="75" y1="60" x2="360" y2="60" stroke="#8c9eaf"/><line x1="75" y1="30" x2="75" y2="290" stroke="#8c9eaf"/>
<path d="M75 60 L255 60 L255 300 Z" fill="#e5f3ed" stroke="#176c70" stroke-width="3"/>
<text x="165" y="48">3</text><text x="265" y="190">4</text><text x="130" y="205">L2 = 5</text>
<text x="45" y="55">0</text><text x="270" y="315">(3,−4)</text><text x="380" y="65">x</text><text x="60" y="25">y</text></svg>'''
    body=before(body,'<h2 id="20-eigenvalues-and-eigenvectors">',figure(
        'Norms of [3,−4]: straight line versus component totals','L2 is the diagonal length 5. L1 is 3+4=7. L∞ is the larger absolute component, 4.',norm_svg))
    body=before(body,'<h2 id="21-coding-practice-try-before-opening-the-answers">',figure(
        'Eigenvectors: directions that keep their line','Dashed teal is v; solid orange is K@v. For λ=3 the output is three times longer; for λ=1 it coincides with the input.',
        '<div class="geometry-grid">'+eigen_diagram([1,1],3,'Eigenvalue three stretches the vector','eig-three')+
        eigen_diagram([1,-1],1,'Eigenvalue one leaves the vector unchanged','eig-one')+'</div>'))
    css='''
.matrix-figure { border:1px solid #cadce4; border-radius:12px; padding:20px; margin:25px 0; background:#fcfefe; }
.matrix-figure figcaption strong { color:#153c51; font-size:1.08rem; }
.matrix-figure figcaption p,.visual-note { font-size:.9em; color:#526276; }
.matrix-flex { display:flex; gap:20px; flex-wrap:wrap; align-items:flex-start; }
.matrix-flex>div { flex:1 1 160px; min-width:0; }
.matrix-table td { text-align:center; font-variant-numeric:tabular-nums; }
.matrix-table th { white-space:nowrap; }
.matrix-figure svg { display:block; width:100%; max-height:420px; background:white; border-radius:8px; font:15px system-ui,sans-serif; }
.geometry-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:18px; }
.product-output { width:auto; margin:15px 0; }
.product-output button { min-width:54px; }
.matrix-table td.selected { background:#ffe1b4; color:#7e3806; font-weight:700; }
.product-output button.active { background:#a14a12; }
.demo-controls { display:flex; flex-wrap:wrap; gap:8px; margin-top:15px; }
.matrix-figure output { display:block; margin:12px 0; font-weight:550; }
.elimination-grid td:last-child { border-left:3px solid #566e84; }
.elimination-grid tr.changed td { background:#ffe1b4; }
.elimination-grid table { max-width:440px; }
@media print { .matrix-figure { break-inside:avoid; padding:10px; } .demo-controls { display:none; } .matrix-figure svg { max-height:300px; } }
'''
    script='''
document.querySelectorAll('.product-demo').forEach(demo=>{
 const {A,B}=JSON.parse(demo.querySelector('.product-data').textContent);
 const buttons=[...demo.querySelectorAll('.product-output button')];
 const choose=button=>{
  const i=Number(button.dataset.i),j=Number(button.dataset.j);
  demo.querySelectorAll('.factor-a td').forEach(cell=>cell.classList.toggle('selected',Number(cell.dataset.row)===i));
  demo.querySelectorAll('.factor-b td').forEach(cell=>cell.classList.toggle('selected',Number(cell.dataset.col)===j));
  buttons.forEach(b=>b.classList.toggle('active',b===button));
  const terms=A[i].map((a,k)=>`${a} × ${B[k][j]}`);
  const total=A[i].reduce((sum,a,k)=>sum+a*B[k][j],0);
  demo.querySelector('output').textContent=`Entry (${i},${j}): row ${i} of A · column ${j} of B = ${terms.join(' + ')} = ${total}.`;
 };
 buttons.forEach(button=>button.addEventListener('click',()=>choose(button)));choose(buttons[1]);
});
document.querySelectorAll('.elimination-demo').forEach(demo=>{
 const frames=JSON.parse(demo.querySelector('.elimination-data').textContent);let index=0;
 const render=()=>{
  const frame=frames[index],table=document.createElement('table');table.className='matrix-table';
  const header=document.createElement('tr');['x','y','z','b'].forEach(text=>{const th=document.createElement('th');th.textContent=text;header.append(th);});table.append(header);
  frame.M.forEach((row,i)=>{const tr=document.createElement('tr');if(i===frame.row)tr.className='changed';
   row.forEach(value=>{const td=document.createElement('td');td.textContent=String(value);tr.append(td);});table.append(tr);});
  demo.querySelector('.elimination-grid').replaceChildren(table);demo.querySelector('output').textContent=`Step ${index+1}/${frames.length}: ${frame.message}`;
  demo.querySelector('[data-elim="back"]').disabled=index===0;demo.querySelector('[data-elim="next"]').disabled=index===frames.length-1;
 };
 demo.querySelectorAll('[data-elim]').forEach(button=>button.addEventListener('click',()=>{
  if(button.dataset.elim==='next')index=Math.min(index+1,frames.length-1);
  if(button.dataset.elim==='back')index=Math.max(0,index-1);
  if(button.dataset.elim==='reset')index=0;render();
 }));let savedIndex=0;
 window.addEventListener('beforeprint',()=>{savedIndex=index;index=frames.length-1;render();});
 window.addEventListener('afterprint',()=>{index=savedIndex;render();});render();
});
'''
    nav=''.join(f'<li><a href="#{slug}">{title}</a></li>' for slug,title in headings)
    html=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Beginner-friendly Week 8 MTech exam guide: NumPy matrix operations, elimination, rank, determinants, norms and eigenvectors.">
<title>Week 8 Exam Study Guide</title><style>{base_css}\n{css}</style></head><body>
<div class="layout"><nav aria-label="Contents"><strong>Week 8 contents</strong><ol>{nav}</ol></nav>
<main><div class="toolbar"><button id="answers" type="button">Expand all answers</button><button id="print" type="button">Print / Save as PDF</button></div>{body}</main></div>
<script>{base_script}\n{script}</script></body></html>'''
    assert len(headings)==24
    assert html.count('<details>')==html.count('</details>')==7
    ids=re.findall(r'\bid="([^"]+)"',html)
    assert len(ids)==len(set(ids))
    MD.with_suffix('.html').write_text(html,encoding='utf-8')
    print('Created:',MD.with_suffix('.html'))
    print('Sections:',len(headings),'Visual panels:',html.count('<figure '),'SVG diagrams:',html.count('<svg '),'Interactive demonstrations: 2')


if __name__=='__main__':
    main()
