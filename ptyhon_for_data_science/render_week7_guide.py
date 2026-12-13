"""Render Week 7 Markdown and add self-contained learning diagrams."""
from pathlib import Path
import ast
import importlib.util
import json
import re
from html import escape
import mistune
import networkx as nx

ROOT = Path(__file__).resolve().parent
MD = ROOT / 'Week_7_Exam_Study_Guide.md'
HTML = MD.with_suffix('.html')


def block(content):
    return '<!-- WEEK7-VISUAL-START -->\n' + content + '\n<!-- WEEK7-VISUAL-END -->'


def before(html, anchor, content):
    assert html.count(anchor) == 1, anchor
    return html.replace(anchor, block(content) + '\n' + anchor)


def bubble_frames(values):
    a = values.copy()
    frames = [{'values':a.copy(), 'pair':[], 'fixed':0, 'comparisons':0,
               'swaps':0, 'message':'Start. No comparisons or swaps yet.'}]
    comparisons = swaps = 0
    for p in range(len(a)-1):
        changed = False
        for j in range(len(a)-1-p):
            comparisons += 1
            frames.append({'values':a.copy(), 'pair':[j,j+1], 'fixed':p,
                           'comparisons':comparisons, 'swaps':swaps,
                           'message':f'Pass {p+1}: compare {a[j]} and {a[j+1]}.'})
            if a[j] > a[j+1]:
                a[j],a[j+1] = a[j+1],a[j]
                swaps += 1
                changed = True
                frames.append({'values':a.copy(), 'pair':[j,j+1], 'fixed':p,
                               'comparisons':comparisons, 'swaps':swaps,
                               'message':f'Swap the out-of-order pair. Pass {p+1} continues.'})
        frames.append({'values':a.copy(), 'pair':[], 'fixed':len(a) if not changed else p+1,
                       'comparisons':comparisons,'swaps':swaps,
                       'message':f'End of pass {p+1}. ' + ('No swaps: stop; the whole list is sorted.'
                                                                    if not changed else 'The sorted suffix grows by one.')})
        if not changed:
            break
    return frames


def sorting_stepper():
    frames=bubble_frames([5,1,4,2,8])
    assert frames[-1]['comparisons']==9 and frames[-1]['swaps']==4
    return '''<figure class="sort-demo"><figcaption><strong>Bubble sort: step through the lecture input</strong>
<p>Orange marks the compared pair; green marks the certified sorted suffix. Watch the extra no-swap pass.</p></figcaption>
<div class="sort-cells" aria-label="Current list values"></div><p class="sort-counts"></p>
<output aria-live="polite"></output><div class="sort-controls">
<button type="button" data-sort="back">Previous</button><button type="button" data-sort="next">Next step</button>
<button type="button" data-sort="reset">Reset</button><button type="button" data-sort="end">Show final result</button>
</div><script type="application/json" class="sort-frames">''' + json.dumps(frames) + '</script></figure>'


def merge_tree():
    layers=[[[8,3,5,1,7,2,6,4]],[[8,3,5,1],[7,2,6,4]],
            [[8,3],[5,1],[7,2],[6,4]],[[8],[3],[5],[1],[7],[2],[6],[4]],
            [[3,8],[1,5],[2,7],[4,6]],[[1,3,5,8],[2,4,6,7]],[[1,2,3,4,5,6,7,8]]]
    parts=['<figure class="graph-output"><figcaption><strong>Merge sort: split down, merge back up</strong>'
           '<p>The top half divides the original data; the lower half combines sorted lists. The eight leaves have one element each.</p></figcaption>'
           '<svg viewBox="0 0 900 510" role="img" aria-label="Merge sort split and merge tree for the eight-element lecture input">']
    centers=[]
    for level,groups in enumerate(layers):
        centers.append([(50+(i+.5)*800/len(groups), 42+level*68) for i in range(len(groups))])
    for level in range(6):
        for i,(x,y) in enumerate(centers[level]):
            targets=[2*i,2*i+1] if level<3 else [i//2]
            for target in targets:
                x2,y2=centers[level+1][target]
                parts.append(f'<line x1="{x}" y1="{y+18}" x2="{x2}" y2="{y2-18}" stroke="#99aaba" stroke-width="2"/>')
    for level,groups in enumerate(layers):
        for i,values in enumerate(groups):
            x,y=centers[level][i]
            label='['+','.join(map(str,values))+']'
            width=max(48,len(label)*10+20)
            fill='#e9f0fa' if level<4 else '#d9f0e6'
            parts.append(f'<rect x="{x-width/2}" y="{y-18}" width="{width}" height="36" rx="7" fill="{fill}" stroke="#607c91"/>'
                         f'<text x="{x}" y="{y+5}" text-anchor="middle" font-family="monospace" font-size="15">{label}</text>')
    parts.append('</svg><p class="graph-result">3 splitting levels for n=8; 3 merging levels, with linear total output work per level.</p></figure>')
    return ''.join(parts)


def ram_diagram():
    parts=['<figure class="graph-output"><figcaption><strong>RAM model: access a cell by its index</strong>'
           '<p>The abstract model treats each fixed-size cell access as constant time, irrespective of its address. It is a reasoning model, not a Python execution diagram.</p></figcaption>'
           '<svg viewBox="0 0 700 320" role="img" aria-label="Five indexed memory cells and a CPU accessing cell two">']
    for i,value in enumerate([5,1,4,2,8]):
        y=40+i*45
        parts.append(f'<text x="110" y="{y+28}" text-anchor="middle">{i}</text>'
                     f'<rect x="145" y="{y}" width="180" height="45" fill="#edf4fa" stroke="#59748e"/>'
                     f'<text x="235" y="{y+28}" text-anchor="middle">{value}</text>')
    parts.append('<rect x="455" y="130" width="150" height="60" rx="12" fill="#e5f2eb" stroke="#357655"/>'
                 '<text x="530" y="166" text-anchor="middle">CPU</text>'
                 '<path d="M 325 152 L 455 152" stroke="#176c70" stroke-width="3"/>'
                 '<text x="385" y="132" text-anchor="middle" font-size="14">read / write</text>'
                 '</svg></figure>')
    return ''.join(parts)


def main():
    markdown=MD.read_text(encoding='utf-8')
    previous=(ROOT.parent/'Week 5'/'Week_5_Exam_Study_Guide.html').read_text(encoding='utf-8')
    css=re.search(r'<style>(.*?)</style>',previous,re.S).group(1)
    toolbar_script=re.search(r'<script>(.*?)</script>',previous,re.S).group(1)
    body=mistune.create_markdown(escape=False,plugins=['table'])(markdown)
    entries=[]
    def heading(match):
        title=match.group(1)
        slug=re.sub(r'[^a-z0-9]+','-',re.sub('<[^>]+>','',title).lower()).strip('-')
        entries.append((slug,title))
        return f'<h2 id="{slug}">{title}</h2>'
    body=re.sub(r'<h2>(.*?)</h2>',heading,body)
    body=re.sub(r'(<table>.*?</table>)',r'<div class="table-scroll">\1</div>',body,flags=re.S)
    nav=''.join(f'<li><a href="#{slug}">{title}</a></li>' for slug,title in entries)
    # Reuse the checked native-SVG graph renderer from Week 6.
    spec=importlib.util.spec_from_file_location('week6_graph_renderer',ROOT.parent/'Week 6'/'render_week6_graphs.py')
    renderer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    figure=renderer.figure
    week6=(ROOT.parent/'Week 6'/'Week_6_Exam_Study_Guide.html').read_text(encoding='utf-8')
    graph_css=re.search(r'<style id="week6-graph-style">(.*?)</style>',week6,re.S).group(1)
    graph_script=re.search(r'<script id="week6-graph-script">(.*?)</script>',week6,re.S).group(1)
    # Load only imports and functions from the guide, avoiding its print examples.
    env={}
    for code in re.findall(r'```python\n(.*?)```',markdown,re.S):
        tree=ast.parse(code)
        nodes=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'<guide>','exec'),env)
    graph={0:[1,2],1:[0,3,4],2:[0,4],3:[1,5],4:[1,2,5],5:[3,4,6],6:[5]}
    G=nx.Graph(graph)
    pos={0:(0,1),1:(1,2),2:(1,0),3:(2,2),4:(2,0),5:(3,1),6:(4,1)}
    body=before(body,'<h2 id="4-bubble-sort-complexity-and-frequently-missed-details">',sorting_stepper())
    body=before(body,'<h3>Count the operations using a stated model</h3>',ram_diagram())
    body=before(body,'<h2 id="11-why-merge-sort-is-n-log-n">',merge_tree())
    body=before(body,'<h2 id="13-bfs-levels-give-shortest-unweighted-distances">',figure(G,
        'Output: the seven-node Week 7 lecture graph','7 nodes, 8 undirected edges; it differs from the six-node Week 6 graph.',positions=pos))
    for source,anchor,title,kind in [
        (0,'<h2 id="14-dfs-go-deep-then-backtrack">','BFS from 0: shortest-distance layers','bfs'),
        (0,'<h2 id="15-reconstruct-paths-and-handle-edge-cases">','DFS from 0: branch exploration','dfs'),
    ]:
        if kind=='bfs':
            order,levels,parent=env['bfs_all'](graph,source)
            caption='Expand 0,1,2,3,4,5,6. The highlighted path to 6 has four hops; visits and path positions differ.'
        else:
            order,parent=env['dfs_all'](graph,source)
            caption='Expand 0,1,3,5,4,2,6. The search backtracks before visiting 6; the expansion list is not a path.'
        body=before(body,anchor,figure(G,title,caption,positions=pos,
            path=env['reconstruct_path'](parent,6),order=order,start=source,goal=6,interactive=True))
    weighted={'A':{'B':4,'C':2},'B':{'A':4,'C':1,'D':5},'C':{'A':2,'B':1,'D':8,'E':10},
              'D':{'B':5,'C':8,'E':2},'E':{'C':10,'D':2}}
    W=nx.Graph()
    for u,vs in weighted.items():
        W.add_weighted_edges_from((u,v,w) for v,w in vs.items())
    dist,parent,order=env['dijkstra_all'](weighted,'A')
    assert dist['E']==10
    body=before(body,'<h2 id="17-optional-heuristics-and-approximation-guarantees">',figure(W,
        'Dijkstra output: printed lecture weights','A→C→B→D→E costs 10. Settled distances: A=0, C=2, B=3, D=8, E=10.',
        positions={'A':(0,1),'B':(1,2),'C':(1,0),'D':(2,2),'E':(2,0)},
        path=env['reconstruct_path'](parent,'E'),order=order,start='A',goal='E',weighted=True,interactive=True))
    tsp=nx.Graph()
    costs=[[0,1,2,2],[1,0,2,2],[2,2,0,100],[2,2,100,0]]
    for u in range(4):
        for v in range(u+1,4):tsp.add_edge(u,v,weight=costs[u][v])
    tsppos={0:(0,0),1:(0,1),2:(1,1),3:(1,0)}
    body=before(body,'<h3>Vertex cover: a simple 2-approximation</h3>',
        figure(tsp,'Nearest-neighbor tour: cost 105','Tour 0→1→2→3→0 makes the expensive 2–3 edge unavoidable after the greedy choices.',
               positions=tsppos,path=[0,1,2,3,0],start=0,weighted=True)+
        figure(tsp,'A better tour: cost 8','Tour 0→2→1→3→0 avoids the cost-100 edge. This is an arbitrary-distance example.',
               positions=tsppos,path=[0,2,1,3,0],start=0,weighted=True))
    cover_graph=nx.path_graph(4)
    def cover_figure(nodes,title,caption):
        result=figure(cover_graph,title,caption,positions={u:(u,0) for u in cover_graph})
        for u in nodes:
            result=re.sub(r'(class="graph-node ordinary)("\s+data-node="'+str(u)+r'")',r'\1 cover\2',result)
        return result
    body=before(body,'<h2 id="18-solve-the-lecture-s-three-practice-questions">',
        cover_figure([0,1,2,3],'Approximation output: all four endpoints','Choosing (0,1), then (2,3), returns {0,1,2,3}. Green nodes form the cover.')+
        cover_figure([1,2],'An optimal cover: two nodes','{1,2} touches all three edges. The approximation has twice this size in this example.'))
    extra=''
    for kind in ['bfs','dfs']:
        if kind=='bfs':order,levels,parent=env['bfs_all'](graph,2)
        else:order,parent=env['dfs_all'](graph,2)
        extra+=figure(G,f'Lecture practice: {kind.upper()} from vertex 2',
            'Increasing numeric neighbors; the highlighted parent-tree route to 6 and expansion order match the solution above.',
            positions=pos,path=env['reconstruct_path'](parent,6),order=order,start=2,goal=6,interactive=True)
    body=before(body,'<h2 id="19-extra-coding-practice">',extra)
    sort_css='''
.sort-demo { border:1px solid #ccdce6; padding:20px; border-radius:12px; margin:24px 0; background:#fcfefe; }
.sort-demo figcaption p { font-size:.9em; color:#526276; }
.sort-cells { display:flex; gap:12px; flex-wrap:wrap; margin:20px 0; }
.sort-cell { min-width:65px; padding:18px; text-align:center; background:#e9f0fa; border:2px solid #58718a; border-radius:8px; font-size:22px; font-weight:650; }
.sort-cell small { display:block; font-size:12px; font-weight:400; }
.sort-cell.fixed { background:#d9f0e4; border-color:#28764b; }
.sort-cell.comparing { background:#ffe1a8; border-color:#bb6214; }
.sort-controls { display:flex; gap:8px; flex-wrap:wrap; margin-top:15px; }
.sort-demo output { display:block; }
.graph-node.cover { fill:#c9efdb; stroke:#23754c; stroke-width:4; }
@media print { .sort-controls { display:none; } .sort-demo { break-inside:avoid; } }
'''
    sort_script='''
document.querySelectorAll('.sort-demo').forEach(demo=>{
 const frames=JSON.parse(demo.querySelector('.sort-frames').textContent); let index=0;
 function render(){
  const frame=frames[index],cells=demo.querySelector('.sort-cells'); cells.replaceChildren();
  frame.values.forEach((value,i)=>{
   const cell=document.createElement('div'); cell.className='sort-cell';
   cell.classList.toggle('fixed',i>=frame.values.length-frame.fixed);
   cell.classList.toggle('comparing',frame.pair.includes(i));
   cell.append(document.createTextNode(String(value)));
   const label=document.createElement('small'); label.textContent=`index ${i}`; cell.append(label); cells.append(cell);
  });
  demo.querySelector('.sort-counts').textContent=`Comparisons: ${frame.comparisons} · Swaps: ${frame.swaps} · Step ${index+1}/${frames.length}`;
  demo.querySelector('output').textContent=frame.message;
  demo.querySelector('[data-sort="back"]').disabled=index===0;
  demo.querySelector('[data-sort="next"]').disabled=index===frames.length-1;
 }
 demo.querySelectorAll('[data-sort]').forEach(button=>button.addEventListener('click',()=>{
  if(button.dataset.sort==='next')index=Math.min(index+1,frames.length-1);
  if(button.dataset.sort==='back')index=Math.max(0,index-1);
  if(button.dataset.sort==='reset')index=0;
  if(button.dataset.sort==='end')index=frames.length-1;
  render();
 }));
 let savedIndex=0;
 window.addEventListener('beforeprint',()=>{savedIndex=index;index=frames.length-1;render();});
 window.addEventListener('afterprint',()=>{index=savedIndex;render();});
 render();
});
'''
    html=f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Week 7 MTech exam notes: bubble sort, merge sort, RAM model, complexity, BFS, DFS and Dijkstra.">
<title>Week 7 Exam Study Guide</title><style>{css}\n{graph_css}\n{sort_css}</style></head>
<body><div class="layout"><nav aria-label="Contents"><strong>Week 7 contents</strong><ol>{nav}</ol></nav>
<main><div class="toolbar"><button id="answers" type="button">Expand all answers</button>
<button id="print" type="button">Print / Save as PDF</button></div>{body}</main></div>
<script>{toolbar_script}\n{graph_script}\n{sort_script}</script></body></html>'''
    assert len(entries)==22
    assert len({slug for slug,title in entries})==22
    assert html.count('<details>')==html.count('</details>')==10
    ids=re.findall(r'\bid="([^"]+)"',html)
    assert len(ids)==len(set(ids))
    HTML.write_text(html,encoding='utf-8')
    print('Created:',HTML)
    print('Sections:',len(entries),'SVG diagrams:',html.count('<svg '),
          'Traversal steppers:',html.count('class="graph-order"'),'Sorting frames:',len(bubble_frames([5,1,4,2,8])))


if __name__=='__main__':
    main()
