"""Embed reproducible, offline SVG graph outputs in the Week 6 HTML guide."""
from pathlib import Path
from html import escape
from itertools import combinations
import json
import math
import re

import networkx as nx

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "Week_6_Exam_Study_Guide.html"
COUNTER = 0


def figure(graph, title, caption, *, positions=None, path=None, order=None,
           start=None, goal=None, weighted=False, interactive=False):
    global COUNTER
    COUNTER += 1
    ident = f"graph-output-{COUNTER}"
    if positions is None:
        positions = nx.spring_layout(graph, seed=42)
    # Fit the layout within a generous SVG margin.
    xs = [float(positions[u][0]) for u in graph]
    ys = [float(positions[u][1]) for u in graph]
    xlo, xhi, ylo, yhi = min(xs), max(xs), min(ys), max(ys)
    coords = {u: (65 + 570 * (float(positions[u][0]) - xlo) / (xhi-xlo or 1),
                  60 + 280 * (yhi - float(positions[u][1])) / (yhi-ylo or 1))
              for u in graph}
    path = path or []
    order = order or []
    route_edges = set(zip(path, path[1:]))
    parts = [f'<figure class="graph-output" id="{ident}">',
             f'<figcaption><strong>{escape(title)}</strong><p>{escape(caption)}</p></figcaption>',
             f'<svg viewBox="0 0 700 400" role="img" aria-labelledby="{ident}-title {ident}-desc">',
             f'<title id="{ident}-title">{escape(title)}</title>',
             f'<desc id="{ident}-desc">{escape(caption)} Nodes: {escape(str(list(graph)))}. '
             f'Edges: {escape(str(list(graph.edges)))}.</desc>',
             f'<defs><marker id="{ident}-arrow" viewBox="0 0 10 10" refX="9" refY="5" '
             'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
             '<path d="M 0 0 L 10 5 L 0 10 z" fill="context-stroke"/></marker></defs>']
    for u, v, data in graph.edges(data=True):
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        dx, dy = x2-x1, y2-y1
        length = math.hypot(dx, dy) or 1
        ux, uy = dx/length, dy/length
        highlighted = (u,v) in route_edges or (not graph.is_directed() and (v,u) in route_edges)
        color = '#c34f15' if highlighted else '#7b8b9c'
        width = 5 if highlighted else 2
        attr = f' marker-end="url(#{ident}-arrow)"' if graph.is_directed() else ''
        bend = 20 if graph.is_directed() and graph.has_edge(v,u) else 0
        cx, cy = (x1+x2)/2-uy*bend, (y1+y2)/2+ux*bend
        parts.append(f'<path d="M {x1+ux*24:.1f} {y1+uy*24:.1f} Q {cx:.1f} {cy:.1f} '
                     f'{x2-ux*29:.1f} {y2-uy*29:.1f}" fill="none" stroke="{color}" '
                     f'stroke-width="{width}"{attr}/>' )
        if weighted:
            label = escape(str(data.get('weight', 1)))
            parts.append(f'<rect x="{cx-15:.1f}" y="{cy-12:.1f}" width="30" height="24" rx="5" fill="white"/>'
                         f'<text x="{cx:.1f}" y="{cy+5:.1f}" text-anchor="middle" class="edge-label">{label}</text>')
    for u in graph:
        x, y = coords[u]
        kind = 'source' if u == start else 'goal' if u == goal else 'ordinary'
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="23" class="graph-node {kind}" '
                     f'data-node="{escape(str(u), quote=True)}"/>'
                     f'<text x="{x:.1f}" y="{y+5:.1f}" text-anchor="middle" class="node-label">{escape(str(u))}</text>')
        if order and u in order:
            parts.append(f'<text x="{x:.1f}" y="{y+42:.1f}" text-anchor="middle" class="visit-label">visit {order.index(u)+1}</text>')
    parts.append('</svg>')
    if path:
        parts.append(f'<p class="graph-result"><strong>Path:</strong> {escape(" → ".join(map(str,path)))} '
                     f' · <strong>Hops:</strong> {len(path)-1}</p>')
    if order:
        parts.append(f'<p class="graph-result"><strong>Expansion order:</strong> {escape(" → ".join(map(str,order)))}</p>')
    if start is not None or goal is not None or path:
        parts.append('<p class="graph-legend">Green = source · Purple = goal · Orange edges = returned path. '
                     '“Visit” numbers show expansion order, not path position.</p>')
    if interactive and order:
        parts.append('<div class="graph-controls"><button type="button" data-action="back">Previous</button>'
                     '<button type="button" data-action="next">Next expansion</button>'
                     '<button type="button" data-action="reset">Reset</button>'
                     '<output aria-live="polite">0 nodes expanded. Press Next expansion.</output></div>'
                     f'<script type="application/json" class="graph-order">{json.dumps(list(map(str,order)))}</script>')
    parts.append('</figure>')
    return '\n'.join(parts)


def insert_before(html, anchor, content):
    assert html.count(anchor) == 1, anchor
    return html.replace(anchor, content + '\n' + anchor)


def main():
    html = TARGET.read_text(encoding='utf-8')
    # Idempotent: replace only this generator's additions.
    html = re.sub(r'<!-- WEEK6-GRAPH-START -->.*?<!-- WEEK6-GRAPH-END -->\s*', '', html, flags=re.S)
    html = re.sub(r'<style id="week6-graph-style">.*?</style>\s*', '', html, flags=re.S)
    html = re.sub(r'<script id="week6-graph-script">.*?</script>\s*', '', html, flags=re.S)
    def add(anchor, content):
        nonlocal html
        html = insert_before(html, anchor, '<!-- WEEK6-GRAPH-START -->\n'+content+'\n<!-- WEEK6-GRAPH-END -->')

    base = nx.Graph([(0,1),(0,2),(1,3),(2,4),(3,4),(3,5)])
    pos = {0:(0,1),1:(1,1),2:(0,0),3:(2,1),4:(2,0),5:(3,1)}
    add('<h2 id="3-graph-types-and-properties">', figure(base, 'Output: the six-node example graph',
        '6 nodes and 6 undirected edges. Node 3 has three neighbors. Each line is one edge.', positions=pos))

    lines = (ROOT/'graph_small_adj_list.txt').read_text().splitlines()
    listed = nx.DiGraph()
    listed.add_nodes_from(range(len(lines)))
    listed.add_edges_from((u,int(v)) for u,line in enumerate(lines) for v in line.split())
    assert listed.number_of_edges() == 8
    add('<h3>Read the supplied matrix and preserve every node</h3>', figure(listed,
        'Output: graph_small_adj_list.txt', '6 nodes and 8 directed edges. Arrows follow the outgoing-neighbor lists; node 2 has no outgoing edges.'))
    matrix = [[int(v) for v in line.split()] for line in (ROOT/'graph_small_adj_matrix.txt').read_text().splitlines()]
    directed = nx.DiGraph()
    directed.add_nodes_from(range(len(matrix)))
    directed.add_edges_from((u,v) for u,row in enumerate(matrix) for v,value in enumerate(row) if value)
    assert directed.number_of_edges() == 16
    add('<h2 id="5-hypergraphs-one-relationship-can-involve-several-nodes">',
        figure(directed, 'Output: matrix loaded as a directed graph',
               '6 nodes and 16 arcs. The matrix is symmetric, so each connection has arrows in both directions.')+
        figure(nx.Graph(directed), 'Same matrix viewed as an undirected graph',
               'The reciprocal arcs become 8 undirected edges. This is a different graph from the adjacency-list file.'))

    single = nx.Graph()
    single.add_edges_from(combinations([0,2,4,5],2))
    hypers = [list(map(int,line.split())) for line in (ROOT/'graph_small_hyprgraph.txt').read_text().splitlines()]
    expansion = nx.Graph()
    for edge in hypers:
        expansion.add_nodes_from(edge)
        expansion.add_edges_from(combinations(edge,2))
    assert expansion.number_of_edges() == 13
    add('<h2 id="6-networkx-basics-and-graph-visualization">',
        figure(single, 'Output: one four-node hyperedge expanded into a clique',
               'Hyperedge {0,2,4,5} produces all 6 pairs; every node connects to the other three.')+
        figure(expansion, 'Output: graph_small_hyprgraph.txt clique expansion',
               '8 original hyperedges produce 6 nodes and 13 unique pairwise edges. Repeated pairs merge; original group membership is not preserved.'))

    basics = nx.Graph()
    basics.add_nodes_from(['A','B','C','isolated'])
    basics.add_weighted_edges_from([('A','B',3),('B','C',2)])
    lecture = nx.Graph()
    lecture.add_weighted_edges_from([('A','B',3),('A','C',1),('B','D',2),('C','D',5),('D','E',4),('C','E',2)])
    add('<h2 id="7-search-foundations-frontier-visited-and-parent">',
        figure(basics, 'Output: the NetworkX basics example',
               '4 nodes, 2 edges and 2 connected components. The isolated node remains visible. Edge labels are weights.', weighted=True)+
        figure(lecture, 'Output: the weighted graph from the lecture notebook',
               'A–E are node labels. The six edge labels are the weights provided in the notebook.',weighted=True))

    add('<h2 id="9-dfs-follow-a-branch-with-a-stack">', figure(base,
        'BFS output: shortest-hop path and expansion order',
        'BFS explores by layers. Node 4 is expanded before the goal but is not on the returned path.',
        positions=pos,path=[0,1,3,5],order=[0,1,2,3,4,5],start=0,goal=5,interactive=True))
    add('<h2 id="10-heaps-and-heapsort">', figure(base,
        'DFS output: branch exploration and returned path',
        'DFS visits 4 and 2 along a branch, then returns to 3 and reaches 5. Expansion order is not a path.',
        positions=pos,path=[0,1,3,5],order=[0,1,3,4,2,5],start=0,goal=5,interactive=True))

    heap = nx.DiGraph([(0,1),(0,2),(1,3)])
    heap = nx.relabel_nodes(heap,{0:'1 [0]',1:'2 [1]',2:'9 [2]',3:'7 [3]'})
    add('<h3>A short heapsort using an extra heap</h3>',figure(heap,
        'Heap output: heapify([7,2,9,1]) gives [1,2,9,7]',
        'Labels show value [array index]. Each parent is no larger than its children. The array is not fully sorted.',
        positions={'1 [0]':(1,2),'2 [1]':(0,1),'9 [2]':(2,1),'7 [3]':(-.5,0)}))

    weighted = nx.Graph()
    weighted.add_weighted_edges_from([(0,1,10),(0,2,1),(2,1,1)])
    weighted_pos={0:(0,0),1:(2,0),2:(1,1)}
    add('<h2 id="13-a-extension-cost-so-far-plus-estimated-cost-remaining">',figure(weighted,
        'Dijkstra output: cheaper route with more hops',
        'Direct route 0→1 costs 10. Highlighted route 0→2→1 costs 2 and uses 2 hops.',
        positions=weighted_pos,path=[0,2,1],order=[0,2,1],start=0,goal=1,weighted=True,interactive=True))
    add('<h2 id="14-social-network-assignment-jaccard-weights-and-heuristic">',figure(weighted,
        'A* output with h=0: the same optimum as Dijkstra',
        'For the guide’s zero-heuristic example, priorities depend only on cost so far: expand 0, then 2, then 1. Total cost is 2.',
        positions=weighted_pos,path=[0,2,1],order=[0,2,1],start=0,goal=1,weighted=True,interactive=True))

    small=nx.gnp_random_graph(15,.2,seed=43)
    assert nx.is_connected(small)
    smallpos=nx.spring_layout(small,seed=42)
    bfsorder=list(nx.bfs_tree(small,0,sort_neighbors=sorted))
    bfsorder=bfsorder[:bfsorder.index(13)+1]
    bfspath=nx.shortest_path(nx.bfs_tree(small,0,sort_neighbors=sorted),0,13)
    dfstree=nx.dfs_tree(small,0,sort_neighbors=sorted)
    dfsorder=list(nx.dfs_preorder_nodes(small,0,sort_neighbors=sorted))
    dfsorder=dfsorder[:dfsorder.index(13)+1]
    dfspath=nx.shortest_path(dfstree,0,13)
    add('<h2 id="17-coding-practice-try-before-opening-solutions">',
        figure(small,'Assignment small graph: BFS output',
               'Actual seeded 15-node in-class graph, source 0 and goal 13; increasing neighbor IDs; stop when the goal is processed.',
               positions=smallpos,path=bfspath,order=bfsorder,start=0,goal=13,interactive=True)+
        figure(small,'Assignment small graph: DFS output',
               'The same graph and layout. Smallest unvisited neighbor first; compare the returned path with the BFS path.',
               positions=smallpos,path=dfspath,order=dfsorder,start=0,goal=13,interactive=True))

    practice=[
        ('<h3>B. Explain a DFS output</h3>',nx.Graph([(0,1),(0,2),(1,3),(2,3)]),
         'Practice A output: BFS on a cycle',[0,1,3],[0,1,2,3],0,3),
        ('<h3>C. Minimum hops versus minimum cost</h3>',nx.Graph([(0,1),(0,2),(1,2),(1,3)]),
         'Practice B output: DFS accepts node 2 through node 1',[0,1,3],[0,1,2,3],0,3),
    ]
    for anchor,g,title,path,order,start,goal in practice:
        add(anchor,figure(g,title,'The highlighted path and numbered expansions match the solution above.',
                         path=path,order=order,start=start,goal=goal,interactive=True))
    cost=nx.Graph()
    cost.add_weighted_edges_from([(0,1,8),(0,2,2),(2,1,2)])
    add('<h3>D. Count nodes and undirected edges</h3>',
        figure(cost,'Practice C: BFS chooses the direct edge', 'One hop, total cost 8.',
               positions=weighted_pos,path=[0,1],start=0,goal=1,weighted=True)+
        figure(cost,'Practice C: Dijkstra chooses the cheaper route','Two hops, total cost 4.',
               positions=weighted_pos,path=[0,2,1],start=0,goal=1,weighted=True))
    isolated=nx.Graph([(0,1),(1,2)])
    isolated.add_node(3)
    add('<h3>E. Implement a reusable path validator</h3>',figure(isolated,
        'Practice D output: an isolated node still counts',
        '4 nodes, 2 edges and 2 components; node 3 has degree zero.',positions={0:(0,0),1:(1,0),2:(2,0),3:(1,1)}))

    style='''<style id="week6-graph-style">
.graph-output { margin:24px 0; padding:18px; border:1px solid #ccdce6; border-radius:12px; background:#fcfefe; }
.graph-output figcaption strong { font-size:1.05rem; color:#153c51; }
.graph-output figcaption p { margin:7px 0 12px; font-size:.9em; color:#526276; }
.graph-output svg { display:block; width:100%; max-height:460px; background:white; border-radius:8px; }
.graph-node { fill:#e5edf6; stroke:#49627b; stroke-width:2; }
.graph-node.source { fill:#c9efdb; stroke:#23754c; }
.graph-node.goal { fill:#e6d7f6; stroke:#7341a0; }
.graph-node.expanded { stroke:#c34f15; stroke-width:4; }
.graph-node.current { fill:#ffe1a8; stroke:#9a470c; stroke-width:5; }
.node-label { fill:#173448; font:600 15px system-ui,sans-serif; pointer-events:none; }
.edge-label { fill:#273c4d; font:600 15px system-ui,sans-serif; }
.visit-label { fill:#65758a; font:12px system-ui,sans-serif; }
.graph-result { margin:8px 0; font-size:.9em; }
.graph-legend { font-size:.8em; color:#526276; margin:10px 0; }
.graph-controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:12px; }
.graph-controls output { flex-basis:100%; font-size:.9em; }
@media print { .graph-output { break-inside:avoid; padding:8px; } .graph-output svg { max-height:300px; } .graph-controls { display:none; } }
</style>'''
    script='''<script id="week6-graph-script">
document.querySelectorAll('.graph-output').forEach(figure => {
 const data=figure.querySelector('.graph-order'); if(!data) return;
 const order=JSON.parse(data.textContent), nodes=[...figure.querySelectorAll('.graph-node')];
 const status=figure.querySelector('output'); let step=0;
 const render=()=>{
   nodes.forEach(node=>{
     const index=order.indexOf(node.dataset.node);
     node.classList.toggle('expanded',index>=0 && index<step);
     node.classList.toggle('current',index>=0 && index===step-1);
   });
   status.textContent=step===0 ? '0 nodes expanded. Press Next expansion.' :
     `Step ${step}/${order.length}: expanded node ${order[step-1]}. Visited: ${order.slice(0,step).join(' → ')}.`;
   figure.querySelector('[data-action="back"]').disabled=step===0;
   figure.querySelector('[data-action="next"]').disabled=step===order.length;
 };
 figure.querySelectorAll('[data-action]').forEach(button=>button.addEventListener('click',()=>{
   if(button.dataset.action==='next') step=Math.min(step+1,order.length);
   if(button.dataset.action==='back') step=Math.max(0,step-1);
   if(button.dataset.action==='reset') step=0;
   render();
 })); render();
});
</script>'''
    html=html.replace('</head>',style+'\n</head>').replace('</body>',script+'\n</body>')
    assert html.count('<svg ')==COUNTER
    assert html.count('<details>')==html.count('</details>')
    ids=re.findall(r'\bid="([^"]+)"',html)
    assert len(ids)==len(set(ids)), 'Duplicate HTML ids'
    TARGET.write_text(html,encoding='utf-8')
    print(f'Embedded {COUNTER} SVG diagrams; {html.count("class=\"graph-order\"")} interactive traversal diagrams.')
    print('Assignment BFS:',bfspath,'order:',bfsorder)
    print('Assignment DFS:',dfspath,'order:',dfsorder)


if __name__=='__main__':
    main()
