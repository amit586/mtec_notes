"""Render the consolidated foundations guide with small offline demonstrations."""
from pathlib import Path
from html import escape
import json
import re
import mistune

ROOT=Path(__file__).resolve().parent
MD=ROOT/'Weeks_1_to_4_Exam_Study_Guide.md'


def panel(title,description,content,kind):
    return f'<figure class="foundation-panel {kind}"><figcaption><strong>{escape(title)}</strong><p>{escape(description)}</p></figcaption>{content}</figure>'


def controls(kind):
    return '<div class="foundation-controls">'+''.join(f'<button type="button" data-{kind}="{action}">{text}</button>' for action,text in [('back','Previous'),('next','Next step'),('reset','Reset')])+'</div>'


def loop_demo():
    frames=[{'value':None,'picked':[],'total':0,'message':'Start with total=0. Inspect positive integers below 10.'}]
    selected=[];total=0
    for value in range(1,10):
        qualifies=value%3==0 or value%5==0
        if qualifies:selected.append(value);total+=value
        frames.append({'value':value,'picked':selected.copy(),'total':total,'message':f'{value}: '+('divisible by 3 or 5; add it once.' if qualifies else 'not divisible by either; skip it.')})
    content='<div class="loop-values">'+''.join(f'<span data-value="{value}">{value}</span>' for value in range(1,10))+'</div><output aria-live="polite"></output>'
    content+=controls('loop')+'<script type="application/json" class="loop-frames">'+json.dumps(frames)+'</script>'
    return panel('Trace the multiples loop','The bound 10 is excluded. Green marks accepted values; orange marks the current iteration.',content,'loop-demo')


def leap_demo():
    content='<label>Year: <input type="number" min="1" step="1" value="1900" aria-label="Year for leap-year test"></label>'
    content+='<div class="year-buttons">'+''.join(f'<button type="button" data-year="{year}">{year}</button>' for year in [1900,2000,2100,1984,2001])+'</div>'
    content+='<output aria-live="polite"></output>'
    return panel('Trace the leap-year decision','Check divisibility by 400, 100 and 4. A century needs the 400-year exception.',content,'leap-demo')


def alias_demo():
    frames=[{'a':[1,2],'b':[1,2],'c':[1,2],'same':True,'message':'a=[1,2]; b=a; c=a.copy(). a and b refer to one list; c is another.'},
            {'a':[1,2,3],'b':[1,2,3],'c':[1,2],'same':True,'message':'b.append(3) mutates the shared list, so both a and b show the new item.'},
            {'a':[1,2,3],'b':[1,2,3],'c':[9,2],'same':True,'message':'c[0]=9 changes only the separate copied outer list.'},
            {'a':[1,2,3],'b':[],'c':[9,2],'same':False,'message':'b=[] rebinds b. It does not empty the old list still referenced by a.'}]
    content='<div class="alias-values"></div><output aria-live="polite"></output>'+controls('alias')
    content+='<script type="application/json" class="alias-frames">'+json.dumps(frames)+'</script>'
    return panel('Mutation versus rebinding','Watch a, b and c after each statement. Identical values are not the same thing as object identity.',content,'alias-demo')


def slice_demo():
    a=[10,20,30,40,50]
    options={text:{'indices':list(range(len(a)))[selection],'result':a[selection]} for text,selection in [
        ('1:4',slice(1,4)),(':',slice(None)),('::2',slice(None,None,2)),('::-1',slice(None,None,-1)),('-3:',slice(-3,None)),('4:1',slice(4,1))]}
    content='<label>Slice: <select aria-label="List slice expression">'+''.join(f'<option value="{escape(key)}">a[{escape(key)}]</option>' for key in options)+'</select></label>'
    content+='<div class="slice-values">'+''.join(f'<span data-index="{i}"><strong>{value}</strong><small>index {i} / {i-len(a)}</small></span>' for i,value in enumerate(a))+'</div><output aria-live="polite"></output>'
    content+='<script type="application/json" class="slice-data">'+json.dumps(options)+'</script>'
    return panel('Read a list slice','Selected indices are highlighted. The output preserves the order specified by the slice, including reversal.',content,'slice-demo')


def flow_svg(labels,title):
    width=900;parts=[f'<svg viewBox="0 0 {width} 170" role="img" aria-label="{escape(title)}">']
    for i,label in enumerate(labels):
        x=15+i*220
        parts.append(f'<rect x="{x}" y="35" width="190" height="85" rx="10" fill="#e6f2f2" stroke="#176c70" stroke-width="2"/>')
        for j,line in enumerate(label.split('\n')):
            parts.append(f'<text x="{x+95}" y="{70+j*22}" text-anchor="middle" font-size="16">{escape(line)}</text>')
        if i<len(labels)-1:
            parts.append(f'<path d="M{x+193} 78 L{x+217} 78 M{x+210} 72 L{x+217} 78 L{x+210} 84" fill="none" stroke="#637e93" stroke-width="2"/>')
    parts.append('</svg>');return ''.join(parts)


def main():
    source=MD.read_text(encoding='utf-8')
    earlier=(ROOT.parent/'Week 5'/'Week_5_Exam_Study_Guide.html').read_text(encoding='utf-8')
    css=re.search(r'<style>(.*?)</style>',earlier,re.S).group(1)
    toolbar=re.search(r'<script>(.*?)</script>',earlier,re.S).group(1)
    body=mistune.create_markdown(escape=False,plugins=['table'])(source);entries=[]
    def heading(match):
        title=match.group(1);slug=re.sub(r'[^a-z0-9]+','-',re.sub('<[^>]+>','',title).lower()).strip('-')
        entries.append((slug,title));return f'<h2 id="{slug}">{title}</h2>'
    body=re.sub(r'<h2>(.*?)</h2>',heading,body)
    body=re.sub(r'(<table>.*?</table>)',r'<div class="table-scroll">\1</div>',body,flags=re.S)
    additions=[('<h2 id="7-while-break-and-continue">',loop_demo()),
               ('<h2 id="9-lists-positions-slices-and-nested-items">',leap_demo()),
               ('<h2 id="10-list-methods-what-changes-and-what-returns">',slice_demo()),
               ('<h2 id="12-tuples-sets-and-choosing-a-container">',alias_demo()),
               ('<h2 id="31-jupyter-environments-and-git-the-useful-basics">',panel('Text processing is a sequence of deliberate choices','A regex token policy is not a part-of-speech tagger. Counts depend on case and segmentation rules.',
                    flow_svg(['Raw text\nCat, cat! Dog.','Casefold + extract\ncat, cat, dog','Frequency counts\ncat:2, dog:1','Optional toy encoding\nIDs use a vocabulary'],'Text to tokens to counts or vocabulary-based encoding'),'static-demo'))]
    for anchor,content in additions:
        assert body.count(anchor)==1,anchor;body=body.replace(anchor,content+'\n'+anchor)
    anchor='<h2 id="32-coding-practice">'
    content=panel('Git snapshots: local work to remote history','git add stages a snapshot; commit records it locally; push transfers commits. Editing after staging does not automatically update the staged copy.',
        flow_svg(['Working files\nedit/save','Staging area\ngit add','Local history\ngit commit','Remote repository\ngit push'],'Git editing staging committing and pushing'),'static-demo')
    assert body.count(anchor)==1;body=body.replace(anchor,content+'\n'+anchor)
    extra_css='''
.foundation-panel { border:1px solid #cadde5; border-radius:12px; padding:20px; margin:25px 0; background:#fcfefe; }
.foundation-panel figcaption strong { color:#153c51; font-size:1.08rem; }
.foundation-panel figcaption p { color:#526276; font-size:.9em; }
.foundation-panel output { display:block; margin:14px 0; font-weight:550; }
.foundation-controls,.year-buttons { display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }
.foundation-panel input,.foundation-panel select { font:inherit; border:1px solid #8ba0ae; border-radius:6px; padding:6px; max-width:100%; }
.loop-values,.slice-values,.alias-values { display:flex; gap:10px; flex-wrap:wrap; margin:18px 0; }
.loop-values span,.slice-values span,.alias-values div { background:#e6eef6; padding:12px; border:2px solid #617c94; border-radius:8px; min-width:42px; text-align:center; }
.loop-values .accepted,.slice-values .selected { background:#d6efdf; border-color:#23774a; }
.loop-values .current { border-color:#be5d12; background:#ffe0ac; }
.slice-values small { display:block; font-size:12px; }
.alias-values div { flex:1 1 100px; }
.alias-values .shared { background:#d6efdf; border-color:#23774a; }
.foundation-panel svg { display:block; width:100%; background:white; }
@media print { .foundation-panel { break-inside:avoid; } .foundation-controls,.year-buttons,.foundation-panel input,.foundation-panel select { display:none; } }
'''
    script='''
document.querySelectorAll('.loop-demo').forEach(demo=>{
 const frames=JSON.parse(demo.querySelector('.loop-frames').textContent);let index=0;
 const render=()=>{const frame=frames[index];demo.querySelectorAll('[data-value]').forEach(cell=>{const value=Number(cell.dataset.value);cell.classList.toggle('accepted',frame.picked.includes(value));cell.classList.toggle('current',value===frame.value);});
  demo.querySelector('output').textContent=`${frame.message} Accepted: [${frame.picked.join(', ')}]; total=${frame.total}.`;
  demo.querySelector('[data-loop="back"]').disabled=index===0;demo.querySelector('[data-loop="next"]').disabled=index===frames.length-1;};
 demo.querySelectorAll('[data-loop]').forEach(button=>button.addEventListener('click',()=>{if(button.dataset.loop==='next')index=Math.min(index+1,frames.length-1);if(button.dataset.loop==='back')index=Math.max(0,index-1);if(button.dataset.loop==='reset')index=0;render();}));
 let savedIndex=0;window.addEventListener('beforeprint',()=>{savedIndex=index;index=frames.length-1;render();});window.addEventListener('afterprint',()=>{index=savedIndex;render();});render();
});
document.querySelectorAll('.leap-demo').forEach(demo=>{
 const input=demo.querySelector('input');const render=()=>{const year=Number(input.value);if(!Number.isInteger(year)||year<=0){demo.querySelector('output').textContent='Please enter a positive integer year.';return;}
  const d4=year%4===0,d100=year%100===0,d400=year%400===0,leap=d400||(d4&&!d100);
  demo.querySelector('output').textContent=`${year}: divisible by 4=${d4}, by 100=${d100}, by 400=${d400}. ${leap?'Leap year':'Not a leap year'}.`;};
 input.addEventListener('input',render);demo.querySelectorAll('[data-year]').forEach(button=>button.addEventListener('click',()=>{input.value=button.dataset.year;render();}));render();
});
document.querySelectorAll('.slice-demo').forEach(demo=>{
 const options=JSON.parse(demo.querySelector('.slice-data').textContent),select=demo.querySelector('select');
 const render=()=>{const item=options[select.value];demo.querySelectorAll('[data-index]').forEach(cell=>cell.classList.toggle('selected',item.indices.includes(Number(cell.dataset.index))));demo.querySelector('output').textContent=`a[${select.value}] selects indices [${item.indices.join(', ')}] in that order, giving [${item.result.join(', ')}].`;};
 select.addEventListener('change',render);render();
});
document.querySelectorAll('.alias-demo').forEach(demo=>{
 const frames=JSON.parse(demo.querySelector('.alias-frames').textContent);let index=0;
 const render=()=>{const frame=frames[index],container=demo.querySelector('.alias-values');container.replaceChildren();['a','b','c'].forEach(name=>{const cell=document.createElement('div');cell.className=frame.same&&name!=='c'?'shared':'';cell.textContent=`${name} = [${frame[name].join(', ')}]`;container.append(cell);});
  demo.querySelector('output').textContent=`${frame.message} a is b: ${frame.same}.`;demo.querySelector('[data-alias="back"]').disabled=index===0;demo.querySelector('[data-alias="next"]').disabled=index===frames.length-1;};
 demo.querySelectorAll('[data-alias]').forEach(button=>button.addEventListener('click',()=>{if(button.dataset.alias==='next')index=Math.min(index+1,frames.length-1);if(button.dataset.alias==='back')index=Math.max(0,index-1);if(button.dataset.alias==='reset')index=0;render();}));render();
});
'''
    nav=''.join(f'<li><a href="#{slug}">{title}</a></li>' for slug,title in entries)
    html=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Consolidated Weeks 1 to 4 MTech Python exam notes: fundamentals, lists, functions, classes, strings, regex, Git and environments.">
<title>Weeks 1–4 Exam Study Guide</title><style>{css}\n{extra_css}</style></head><body><div class="layout">
<nav aria-label="Contents"><strong>Weeks 1–4 contents</strong><ol>{nav}</ol></nav><main><div class="toolbar">
<button id="answers" type="button">Expand all answers</button><button id="print" type="button">Print / Save as PDF</button></div>{body}</main></div>
<script>{toolbar}\n{script}</script></body></html>'''
    assert len(entries)==35
    assert html.count('<details>')==html.count('</details>')==11
    ids=re.findall(r'\bid="([^"]+)"',html);assert len(ids)==len(set(ids))
    MD.with_suffix('.html').write_text(html,encoding='utf-8')
    print('Created:',MD.with_suffix('.html'));print('35 sections; 4 interactive demonstrations; 2 offline SVG diagrams; 11 expandable answer blocks.')


if __name__=='__main__':main()
