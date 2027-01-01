'use strict';
(()=>{
const $=id=>document.getElementById(id);
const {N,factors,scenes,simulate,direction}=Sim;
const methods={
  jm:['JM-ProMo A*','#ca2756','#ff5181',[]],
  off:['JM sin búsqueda','#7c46ba','#daaaff',[6,4]],
  ne:['Nesterov','#3263b6','#fff',[2,5]],
  ad:['AdamW','#ac5607','#ffc04b',[11,4]]
};
const ids=Object.keys(methods);
let cfg={...Sim.defaults},run,t=20,current,phase,selected,timer,terrainCache;
let visible=new Set(ids),metric='loss';
const features={loss:['Pérdida','Cuanto más baja, mejor. En escala logarítmica, cada nivel equivale a multiplicar o dividir por 10.'],
  lr:['Tasa usada','La tasa escala la dirección. Observa los saltos cuando A* cambia el tamaño del paso.'],
  move:['Distancia recorrida por paso','Esta es la longitud del desplazamiento entre dos puntos consecutivos, √(Δx² + Δy²). Un salto grande puede aumentar la pérdida.']};
const measure=(a,i,path)=>metric==='move'?(i?Math.hypot(...a.p.map((x,k)=>x-path[i-1].p[k])):0):a[metric];

const factor=i=>'×'+factors[i];
const num=(n,k=4)=>n===0?'0':Math.abs(n)<10**-k||Math.abs(n)>=1000?n.toExponential(2):n.toFixed(k);
const fmt=n=>num(n,5);
const clamp=(n,min,max)=>Math.max(min,Math.min(max,n));

function context(id){
  const canvas=$(id),w=canvas.clientWidth,h=canvas.clientHeight;
  const ratio=Math.min(2,window.devicePixelRatio||1);
  if(canvas.width!==Math.round(w*ratio))canvas.width=Math.round(w*ratio);
  if(canvas.height!==Math.round(h*ratio))canvas.height=Math.round(h*ratio);
  const c=canvas.getContext('2d');
  c.setTransform(ratio,0,0,ratio,0,0);c.clearRect(0,0,w,h);c.textAlign="left";c.lineJoin=c.lineCap='round';
  return {c,w,h};
}
function view(points,w,h,pad=1.25){
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const x=Math.min(...xs),y=Math.min(...ys),dx=Math.max(...xs)-x,dy=Math.max(...ys)-y;
  const scale=Math.max(dx/w,dy/h,1e-10)*pad;
  const cx=x+dx/2,cy=y+dy/2;
  return {
    pos:([u,v])=>[w/2+(u-cx)/scale,h/2-(v-cy)/scale],
    point:(u,v)=>[cx+(u-w/2)*scale,cy-(v-h/2)*scale]
  };
}
function line(c,xy,color,width=2,dash=[],edge=false){
  if(xy.length<2)return;
  c.beginPath();
  xy.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
  c.setLineDash(dash);
  if(edge){c.lineWidth=width+2.8;c.strokeStyle='#071d32ad';c.stroke()}
  c.lineWidth=width;c.strokeStyle=color;c.stroke();c.setLineDash([]);
}
function dot(c,p,r,color,border='#0e2c3c'){
  c.beginPath();c.arc(...p,r,0,2*Math.PI);c.fillStyle=color;c.fill();
  c.lineWidth=1.8;c.strokeStyle=border;c.stroke();
}
function tag(c,text,x,y,w,h){
  c.font='bold 12px system-ui';
  const size=c.measureText(text).width;
  const a=clamp(x,8,w-size-8),b=clamp(y,17,h-12);
  c.fillStyle='#102b3bec';c.beginPath();c.roundRect(a-6,b-13,size+12,20,5);c.fill();
  c.fillStyle='#fff';c.fillText(text,a,b+1);
}

// El relieve se calcula una vez por terreno, encuadre y tamaño.
function terrain(w,h,point){
  const bg=document.createElement('canvas');
  const ratio=Math.min(window.devicePixelRatio||1,1.4);
  const W=bg.width=Math.round(w*ratio),H=bg.height=Math.round(h*ratio);
  const c=bg.getContext('2d'),im=c.createImageData(W,H),pix=im.data;
  const f=scenes[cfg.scene].f,vals=new Float32Array(W*H);
  const ramp=[[6,32,62],[9,62,89],[13,101,120],[25,147,148],[104,191,166],[204,221,150],[249,210,124],[215,129,76]];
  let peak=0;
  for(let j=0;j<H;j++)for(let i=0;i<W;i++){
    const v=Math.sqrt(f(...point(i/ratio,j/ratio)));
    vals[j*W+i]=v;peak=Math.max(peak,v);
  }
  const l=26/peak;
  for(let j=0;j<H;j++)for(let i=0;i<W;i++){
    const n=j*W+i,v=vals[n]*l,b=Math.floor(v);
    const a=Math.min(6.999,(b+0.4*(v-b))*7.9/26),z=Math.floor(a),u=a-z;
    const dx=i?vals[n]-vals[n-1]:0,dy=j?vals[n]-vals[n-W]:0;
    const border=v-b<Math.min(.48,(Math.abs(dx)+Math.abs(dy))*l*ratio*(b%4===0?1.4:0.8));
    const light=border?(b%4===0?.69:.84):1;
    for(let k=0;k<3;k++)pix[4*n+k]=(ramp[z][k]*(1-u)+ramp[z+1][k]*u)*light;
    pix[4*n+3]=255;
  }
  c.putImageData(im,0,0);return bg;
}
let fraction=0;
const camera=createCamera({$,redraw:map,line,dot,tag,methods});
function map(){
  if(camera.active){
    camera.draw(context('map'),run,scenes[cfg.scene],visible,t+fraction);
    return;
  }
  const {c,w,h}=context('map');
  const points=Object.values(run.paths).flatMap(a=>a.map(v=>v.p));
  const {pos,point}=view([...points,[.5,-.3],[0,0]],w,h,1.32);
  if(!w||!h)return;
  if(!terrainCache||terrainCache.w!==w||terrainCache.h!==h){
    terrainCache={w,h,bg:terrain(w,h,point)};
  }
  c.drawImage(terrainCache.bg,0,0,w,h);
  const origin=pos(Sim.start),goal=pos([0,0]),names=[];
  for(const id of [...ids].reverse())if(visible.has(id)){
    const [,,color,dash]=methods[id],path=run.paths[id].slice(0,t+1).map(a=>pos(a.p));
    line(c,path,color,id==='jm'?3.7:2.6,dash,true);
    if(id==='jm')path.slice(1,-1).forEach((p,i)=>{if((i+1)%4===0)dot(c,p,2.5,'white','#c20b50')});
    dot(c,path[t],id==='jm'?6.5:5,color,id==='jm'?'#fff':'#102b3b');
    names.push(methods[id][0]+' '+fmt(run.paths[id][t].loss));
  }
  dot(c,origin,4,'white');dot(c,goal,11,'#08223777','#fff');dot(c,goal,3,'#fff','#fff');
  tag(c,'Inicio',origin[0]+12,origin[1]+2,w,h);
  tag(c,'Mínimo',goal[0]+16,goal[1]+22,w,h);
  $('map').setAttribute('aria-label','Pérdida en el paso '+t+'. '+names.join(', '));
}

function chart(){
  const {c,w,h}=context('chart'),log=metric==='loss'&&$('log').checked;
  $('log').parentElement.hidden=metric!=='loss';
  $('chartTitle').textContent=features[metric][0];
  const series=Object.fromEntries(ids.map(id=>[id,run.paths[id].map(measure)]));
  const summary=ids.filter(id=>visible.has(id)).map(id=>methods[id][0]+' '+fmt(series[id][t])).join(' · ');
  $('chart').setAttribute('aria-label',features[metric][0]+' en el paso '+t+'. '+summary);
  $('chartTip').textContent=features[metric][1]+' Toca la gráfica para ir a un paso.';
  $('liveRead').textContent=metric==='loss'?'El mapa muestra el recorrido hasta la línea vertical de la gráfica.':summary;
  const val=n=>log?Math.log10(Math.max(1e-12,n)):n;
  const losses=ids.filter(id=>visible.has(id)).flatMap(id=>series[id].map(val));
  const low=log?Math.floor(Math.min(...losses)):0,high=log?Math.ceil(Math.max(...losses)):Math.max(1e-9,Math.max(...losses)*1.05);
  const X=i=>46+i*(w-56)/N,Y=y=>h-23-(h-34)*(y-low)/(high-low);
  c.font='11px system-ui';c.fillStyle='#506872';
  const ticks=log?Array.from({length:high-low+1},(_,i)=>high-i).filter((_,i)=>i%Math.ceil((high-low)/5)===0):[0,high/2,high];
  for(const k of ticks){
    const y=Y(k);line(c,[[X(0),y],[X(N),y]],'#dde6e5',1);
    c.textAlign='right';c.fillText(log?(k< -3?'1e'+k:String(10**k)):String(+k.toPrecision(3)),40,y+4);
  }
  c.textAlign='center';
  for(let i=0;i<=N;i+=10)c.fillText(i,X(i),h-4);
  line(c,[[X(t),5],[X(t),h-20]],'#45616a',1.2,[3,3]);
  for(const id of [...ids].reverse())if(visible.has(id)){
    const pts=series[id].map((s,i)=>[X(i),Y(val(s))]);
    line(c,pts,methods[id][1],id==='jm'?2.5:1.9,methods[id][3]);
    dot(c,pts[t],3.8,methods[id][1],'white');
  }
}
function metrics(){
  $('now').textContent='Paso '+t;
  for(const id of ids){
    $('cur'+id).textContent=fmt(run.paths[id][t].loss);
    $('end'+id).textContent=fmt(run.paths[id][N].loss);
  }
  const min=Math.min(...ids.map(id=>run.paths[id][t].loss));
  for(const id of ids)$('cur'+id).classList.toggle('best',t>0 && run.paths[id][t].loss===min);
  const d=run.paths.jm[t].loss-run.paths.off[t].loss;
  $('delta').innerHTML=`<strong>A* frente a JM sin búsqueda</strong><br>`+
    (d===0?'Ambos tienen la misma pérdida':`Con A* la pérdida es ${fmt(Math.abs(d))} ${d>0?'mayor':'menor'}`)+` en el paso ${t}.`;
}
function makeTable(){
  $('values').innerHTML=ids.map(id=>`<tr style="--ac:${methods[id][1]}"><td><label class="check"><input id="vis${id}" type="checkbox" checked><i class="swatch" style="border-bottom-style:${id==='jm'?'solid':id==='ne'?'dotted':'dashed'}"></i>${methods[id][0]}</label></td><td id="cur${id}"></td><td id="end${id}"></td></tr>`).join('');
  for(const id of ids)$('vis'+id).onchange=e=>{
    if(!e.target.checked&&visible.size===1){e.target.checked=true;return}
    if(e.target.checked)visible.add(id);else visible.delete(id);
    e.target.closest('tr').classList.toggle('off',!e.target.checked);
    document.querySelectorAll('.maplegend span')[ids.indexOf(id)].hidden=!e.target.checked;
    map();chart();
  };
}


function lesson(){
  const id=$('method').value,i=Math.max(1,t),path=run.paths[id],from=path[i-1],to=path[i];
  const e=to.lr,wd=cfg.wd;
  const rate0=Sim.schedule(i-1,id==='ad'&&!cfg.linked?cfg.adam:cfg.rate);
  const texts={
    jm:'Parte de Nesterov, corrige el impulso que se opone al descenso y, en las búsquedas, compara pares de tasas.',
    off:'Usa la misma corrección de JM y sigue la tasa del calendario. Permite aislar el efecto de activar A*.',
    ne:'Combina el gradiente actual con la memoria de gradientes anteriores. Esa inercia puede ayudar a cruzar zonas planas.',
    ad:'Adapta la dirección de cada peso con dos promedios, uno de los gradientes y otro de sus cuadrados. Aplica el decaimiento por separado.'
  };
  $('lessonTitle').textContent=methods[id][0];
  $('lessonText').textContent=texts[id];
  $('calcStep').textContent=(t===0?'Vista previa · ':'')+'Paso '+(i-1)+' → '+i;
  $('calcRate').textContent='η = '+fmt(rate0)+(id==='jm'&&(i-1)%cfg.every<2?' × '+(e/rate0)+' ≈ '+fmt(e):'')+'   ·   λ = '+wd;
  const table=[['Peso anterior',from.p],['Dirección d',to.d],['Tras decaimiento',from.p.map(x=>x*(1-e*wd))],['Cambio −ηd',to.d.map(x=>-e*x)],['Peso nuevo',to.p]];
  $('calcRows').innerHTML=table.map(([name,p])=>'<tr><td>'+name+'</td>'+p.map(n=>'<td>'+fmt(n)+'</td>').join('')+'</tr>').join('');
  const delta=to.loss-from.loss;
  $('calcChange').textContent='Pérdida del mapa   '+fmt(from.loss)+' → '+fmt(to.loss)+(delta===0?' · Sin cambio':(delta<0?' · Bajó ':' · Subió ')+fmt(Math.abs(delta)));
  $('lossFormula').textContent='L(x, y) = '+scenes[cfg.scene].formula+'. Los números se redondean al mostrarse.';
  $('prevCalc').disabled=i===1;$('nextCalc').disabled=i===N;
}
$('method').onchange=()=>{pause();lesson()};
$('prevCalc').onclick=()=>go(t-1);
$('nextCalc').onclick=()=>go(t+1);
function showChart(key){
  metric=key;
  for(const btn of document.querySelectorAll('[data-metric]'))btn.setAttribute('aria-pressed',btn.dataset.metric===key);
  chart();
}
for(const btn of document.querySelectorAll('[data-metric]'))btn.onclick=()=>showChart(btn.dataset.metric);

function lens(routes,chosen,open){
  const {c,w,h}=context('lens');
  const {p,branches,all}=current;
  const {pos}=view([p,...branches.map(b=>b.q),...all.map(a=>a.z)],w,h,1.52);
  c.fillStyle='#0d3144';c.fillRect(0,0,w,h);
  for(let i=0;i<w;i+=24)for(let j=0;j<h;j+=24){
    c.fillStyle='#275063';c.fillRect(i,j,1.5,1.5);
  }
  const root=pos(p);
  for(const b of branches){
    const q=pos(b.q);
    line(c,[root,q],'#e2f7f4',2);
    for(const r of routes)if(r.i===b.i){
      const z=pos(r.z);
      line(c,[q,z],'#80bbb9',2,b.routes[r.j]?[]:[4,5]);dot(c,z,4,'#9cdada');
    }
  }
  if(chosen){
    const q=pos(branches[chosen.i].q),z=pos(chosen.z);
    line(c,[root,q,z],'#ff6287',3.5,[],true);dot(c,z,6,'#ff6287','#fff');
  }
  for(const b of branches){
    const q=pos(b.q),ang=Math.atan2(q[1]-root[1],q[0]-root[0]);
    dot(c,q,5,b.i===open?'#ffca60':'white');
    tag(c,factor(b.i),q[0]-Math.sin(ang)*19-10,q[1]+Math.cos(ang)*19+4,w,h);
  }
  dot(c,root,6,'#77efcb','white');
  tag(c,'Inicio',root[0]-15,root[1]+23,w,h);
}
function tree(){
  const {events,branches,best,completed,expanded,all}=current;
  const e=events[phase],done=['prune','apply'].includes(e.kind);
  const seen=events.slice(0,phase+1).filter(x=>x.kind==='route');
  const leader=seen.at(-1)?.best;
  const evaluated=seen.map(x=>branches[x.i].routes[x.j]);
  const showAll=$('audit').checked;
  const chosen=selected??(e.kind==='route'?branches[e.i].routes[e.j]:done?best:null);
  const routes=showAll?all:evaluated;
  $('phase').textContent={first:'Tres primeras ramas',open:'Abrir una rama',route:'Evaluar una ruta',prune:'Aplicar la poda',apply:'Ruta elegida'}[e.kind];
  $('counter').textContent=`Etapa ${phase+1} de ${events.length}`;
  $('prior').disabled=$('rewind').disabled=!phase;
  $('forward').disabled=phase===events.length-1;
  const pair=r=>factor(r.i)+' → '+factor(r.j);
  if(e.kind==='first')$('explain').textContent='Cada punto blanco muestra un primer paso. Se ordenan por su cota 2L₁. Pulsa «Siguiente etapa» para abrir la rama más prometedora.';
  if(e.kind==='open')$('explain').textContent=`Se abre ${factor(e.i)} con cota ${fmt(2*branches[e.i].l1)}. Aquí se vuelve a calcular el gradiente para el segundo paso.`;
  if(e.kind==='route')$('explain').textContent=`Se evalúa ${pair(e)}. ${e.best===branches[e.i].routes[e.j]?'Es la mejor ruta hasta ahora.':'La mejor ruta se mantiene.'} La línea rosa muestra la ruta seleccionada.`;
  if(done)$('explain').textContent=`A* ${completed===9?'examinó todas las rutas':`omitió ${9-completed} de las 9 rutas`} y calculó ${expanded} de 3 gradientes del segundo paso. ${e.kind==='apply'?`La red simulada aplica ${pair(best)} y conserva el momento de esa rama.`:'Las rutas omitidas ya no podían ganar, incluidos los desempates.'}`;
  let html='<span>Paso 1 ↓<small>Paso 2 →</small></span>'+factors.map(a=>`<span>×${a}</span>`).join('');
  for(const b of branches){
    html+=`<span><b>${factor(b.i)}</b><small>Cota<br>${num(b.l1*2)}</small></span>`;
    for(let j=0;j<3;j++){
      const r=all[3*b.i+j],was=evaluated.includes(b.routes[j]),cut=done&&!was;
      const label=leader&&leader.i===b.i&&leader.j===j?(done?'Elegida':'Mejor'):'';
      const state=label||(was?'Evaluada':cut?'Podada':'Pendiente');
      const active=chosen?.i===b.i&&chosen.j===j;
      const value=was||showAll?num(r.key[0],4):'—';
      html+=`<button data-id="${3*b.i+j}" class="${label?'winner':was?'':'cut'} ${active?'selected':''}" aria-label="${pair(r)}, ${state}, ${value}" aria-pressed="${active}" ${!was&&!showAll?'disabled':''}>${value}<small>${state}</small></button>`;
    }
  }
  $('grid').innerHTML=html;
  for(const btn of $('grid').querySelectorAll('button'))btn.onclick=()=>{
    pause();selected=all[+btn.dataset.id];tree();
    $('grid').querySelector('[data-id="'+btn.dataset.id+'"]').focus({preventScroll:true});
  };
  if(done && events[1].i!==best.i) $('explain').textContent+=' El mejor primer paso era '+factor(events[1].i)+', pero al comparar pares gana '+pair(best)+'.';
  const pruned=9-completed;
  const figures=[['Rutas posibles','3 × 3 = 9'],['Evaluadas',seen.length+' / 9'],['Podadas',done?pruned:'…'],['Gradientes del 2.º paso',events.slice(0,phase+1).filter(x=>x.kind==='open').length+' / 3']];
  $('pruneStats').innerHTML=figures.map(([name,n])=>'<div><span>'+name+'</span><b>'+n+'</b></div>').join('');
  $('finish').disabled=phase===events.length-1;
  const cut=all.find(r=>!branches[r.i].routes[r.j] && 2*r.key[1]>best.key[0])??all.find(r=>!branches[r.i].routes[r.j]);
  const example=done && cut ? 'Se omite '+pair(cut)+'. Incluso en el mejor caso su coste sería '+num(cut.key[1]*2,8)+
    (cut.key[1]*2===best.key[0]?' y perdería por el desempate.':' o más. La ruta elegida cuesta '+num(best.key[0],8)+'.') :
    done?'En esta decisión ninguna ruta pudo descartarse.': 'La cota de cada fila se calcula antes de explorar sus tres continuaciones. Avanza para comprobar cuáles se descartan.';
  $('boundExample').textContent=example;
  $('detail').innerHTML=chosen?
    `<strong>${pair(chosen)} · Coste ${fmt(chosen.key[0])}</strong>
    J ≈ ${num(chosen.key[1],7)} + máx(${num(chosen.key[1],7)}, ${num(chosen.l2,7)})<br>
    ${chosen.l2<=chosen.key[1]?'L₂ ≤ L₁. Esta ruta alcanza su cota.':'L₂ > L₁. El segundo paso aumenta el coste.'}<br>
    <span>Tasas aplicables ${fmt(factors[chosen.i]*current.lr1)} y ${fmt(factors[chosen.j]*current.lr2)}${!branches[chosen.i].routes[chosen.j]?' · Solo auditoría':''}</span>`:
    'Elige una celda evaluada o activa «Ver las 9» para inspeccionar los costes de la enumeración completa.';
  const count=run.decisions.reduce((n,d)=>n+d.completed,0),max=9*run.decisions.length;
  $('proof').innerHTML=`<b>Verificación · ${run.decisions.length} de ${run.decisions.length} decisiones coinciden</b><br>En 60 pasos, A* evaluó ${count} de ${max} rutas. Omitió el ${(100*(max-count)/max).toFixed(1)} % de los pares posibles. Este porcentaje mide rutas, no tiempo. La comprobación exhaustiva se cuenta aparte.`;
  lens(routes,chosen,e.kind==='open'?e.i:chosen?.i);
}
function setPhase(k){
  phase=clamp(k,0,current.events.length-1);selected=null;tree();
}
function formulaPair(d){
  const {i,j,key,l2}=d.best;
  const one=d.t+1,two=d.t+2;
  $('pairTitle').textContent='Pasos '+one+' y '+two+' · '+factor(i)+' → '+factor(j);
  $('pairPrev').disabled=d===run.decisions[0];
  $('pairNext').disabled=d===run.decisions.at(-1);
  $('pairSchedule').textContent='Se busca cada '+cfg.every+' pasos. En este bloque, los pasos '+one+' y '+two+' usan la ruta elegida. Del '+(two+1)+' al '+(d.t+cfg.every)+' se sigue la tasa programada.';
  $('pairRows').innerHTML=[i,j].map((k,n)=>'<tr><th scope="row">'+(one+n)+'</th><td>'+num(n?d.lr2:d.lr1,6)+'</td><td class="eta">'+factor(k)+'</td><td><b>'+num(run.paths.jm[one+n].lr,6)+'</b></td></tr>').join('');
  $('pairCost').textContent='L₁ ≈ '+num(key[1],7)+' · L₂ ≈ '+num(l2,7)+' · Coste J ≈ '+num(key[0],7)+'. Se evaluaron '+d.completed+' de las 9 rutas.';
}
$('pairPrev').onclick=()=>go(current.t-cfg.every);
$('pairNext').onclick=()=>go(current.t+cfg.every);
$('seePair').onclick=()=>{pause();setPhase(current.events.length-1)};
$('playPair').onclick=()=>{
  const first=current.t;
  $('method').value='jm';
  if(!visible.has('jm'))$('visjm').click();
  go(first);
  $('recorrido').scrollIntoView({block:'start'});
  play(first+2,1450);
};
function render(){
  $('stepText').textContent=`Paso ${t} de ${N}`;
  $('step').value=t;$('back').disabled=t===0;$('next').disabled=t===N;
  const d=run.decisions[Math.floor(Math.min(t,N-1)/cfg.every)];
  $('jump').textContent=d===run.decisions.at(-1)?'Primera búsqueda':'Próxima búsqueda';
  const offset=t-d.t;
  $('pairBadge').textContent=offset<2?'A* · '+(d.t+1)+' y '+(d.t+2)+'   '+factor(d.best.i)+' → '+factor(d.best.j):offset===2?'A* · Par aplicado':'JM · Tasa programada';
  $('inspect').textContent=`Ver A* · ${d.t+1} y ${d.t+2} ↓`;
  if(current!==d){
    current=d;formulaPair(d);$('pick').value=d.t;setPhase(d.events.length-1);
  }
  metrics();map();chart();lesson();
}
function setup(){
  pause();
  run=simulate(cfg);terrainCache=null;
  $('example').hidden=cfg.seed!==32||cfg.rate!==0.12||cfg.wd!==0.005||cfg.every!==20||cfg.scene!=='valle';
  for(const k of ['seed','scene','rate','wd','every','adam'])$(k).value=cfg[k];
  $('linked').checked=$('adamCtrl').hidden=cfg.linked;
  $('adamInfo').textContent=cfg.linked?'Se comparte la tasa de JM y Nesterov.':`Referencia del terreno con WD 0.005 · ${Sim.tunedAdam[cfg.scene].toFixed(2)}`;
  $('rates').textContent=`Tasas base · JM y Nesterov ${cfg.rate.toFixed(2)}   /   AdamW · ${(cfg.linked?cfg.rate:cfg.adam).toFixed(3)}`;
  $('rateVal').value=cfg.rate.toFixed(2);$('adamVal').value=cfg.adam.toFixed(3);
  $('formula').textContent=`${scenes[cfg.scene].name}. La pérdida es ${scenes[cfg.scene].formula}. El mínimo global está en (0, 0).`;
  $('pick').innerHTML=run.decisions.map(d=>`<option value="${d.t}">Pasos ${d.t+1} y ${d.t+2}</option>`).join('');
  render();
}
function pause(){
  if(timer!=null)cancelAnimationFrame(timer);
  timer=null;$('play').textContent='▶ Reproducir';
  if(fraction){fraction=0;map()}
}
function go(step){pause();t=clamp(step,0,N);render()}
function play(stop=N,duration=+$('speed').value){
  if(t===N)go(0);
  $('play').textContent='Ⅱ Pausar';
  const ms=duration;
  let base=performance.now();
  function advance(now){
    const progress=clamp((now-base)/ms,0,1);
    if(progress>=1){
      t++;fraction=0;base=now;render();
      if(t>=stop){pause();return}
    }else if(camera.active){
      fraction=progress;map();
    }
    timer=requestAnimationFrame(advance);
  }
  timer=requestAnimationFrame(advance);
}
$('startOver').onclick=()=>{go(0);play()};
$('play').onclick=()=>timer?pause():play();
$('speed').onchange=()=>{if(timer){pause();play()}};
$('back').onclick=()=>go(t-1);$('next').onclick=()=>go(t+1);
$('step').oninput=e=>go(+e.target.value);
$('jump').onclick=()=>go(run.decisions.find(d=>d.t>t)?.t??0);
$('pick').onchange=e=>go(+e.target.value);
$('inspect').onclick=()=>{pause();setPhase(current.events.length-1)};
$('chart').onclick=e=>go(Math.round(N*(e.offsetX-46)/($('chart').clientWidth-56)));
$('log').onchange=chart;
$('finish').onclick=()=>{pause();setPhase(current.events.length-1)};
$('rewind').onclick=()=>{pause();setPhase(0)};
$('prior').onclick=()=>{pause();setPhase(phase-1)};
$('forward').onclick=()=>{pause();setPhase(phase+1)};
$('audit').onchange=()=>{pause();setPhase(phase)};
$('reset').onclick=()=>{
  pause();camera.reset();cfg={...Sim.defaults};t=0;$('method').value='jm';showChart('loss');visible=new Set(ids);makeTable();
  for(const item of document.querySelectorAll('.maplegend span'))item.hidden=false;
  $('log').checked=true;$('audit').checked=false;$('speed').value='325';setup();
};
for(const k of ['scene','wd','every','linked','seed','rate','adam']){
  $(k)[['rate','adam'].includes(k)?'oninput':'onchange']=()=>{
    const value=$(k).value;
    if(k==='scene')camera.reset();
    if(k==='scene' && cfg.adam===Sim.tunedAdam[cfg.scene]) cfg.adam=Sim.tunedAdam[value];
    cfg[k]=k==='scene'?value:k==='linked'?$(k).checked:k==='seed'?clamp(Math.round(+value),0,999999):+value;
    setup();
  };
}
$('newSeed').onclick=()=>{cfg.seed=(cfg.seed+1)%1000000;setup()};
$('csv').onclick=()=>{
  const rows=['terreno,semilla,wd,intervalo,tasa_base,tasa_adam,metodo,paso,x,y,tasa_usada,perdida'];
  for(const id of ids)run.paths[id].forEach((a,i)=>{
    rows.push([cfg.scene,cfg.seed,cfg.wd,cfg.every,cfg.rate,cfg.linked?cfg.rate:cfg.adam,
      methods[id][0],i,...a.p,a.lr,a.loss].join(','));
  });
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\ufeff'+rows.join('\n')],{type:'text/csv;charset=utf-8'}));
  a.download=`JM-ProMo_${cfg.scene}_${cfg.seed}.csv`;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};


function vectors(){
  const angle=+$('angle').value,a=angle*Math.PI/180;
  const V=[3*Math.sin(a),3*Math.cos(a)],{d,base,c}=direction([0,1],V);
  const up=angle>90;
  $('degrees').value=angle+'°';
  $('projValue').textContent='Componente hacia abajo · Nesterov '+base[1].toFixed(3)+'   /   JM '+d[1].toFixed(3)+'. Un valor negativo apunta cuesta arriba.';
  $('vectorText').textContent=!up?'La proyección deja intacta la dirección de Nesterov. Las dos flechas coinciden.':base[1]<0?'El paso de Nesterov apunta cuesta arriba. La corrección elimina la oposición al descenso.':'Nesterov aún apunta cuesta abajo o queda de lado. La corrección recupera la componente de descenso perdida.';
  function arrow(v,col,w,dash=''){
    const L=Math.hypot(...v),x=155+v[0]*28,y=100+v[1]*28;
    if(L<1e-7)return '';
    return `<g stroke="${col}" stroke-width="${w}" stroke-linecap="round" fill="none">
    <path d="M155 100L${x} ${y}" stroke-dasharray="${dash}"/>
    <path transform="translate(${x},${y}) rotate(${Math.atan2(v[1],v[0])*180/Math.PI})" d="M-9 -5L0 0L-9 5"/></g>`;
  }
  $('vectors').innerHTML=`<path d="M12 100H388M155 10V236" stroke="#b3c7cc" stroke-dasharray="4 4"/>
    <g fill="#526975" font-family="system-ui" font-size="13" text-anchor="end">
    <text x="385" y="25">Cuesta arriba ↑</text><text x="385" y="232">Cuesta abajo ↓</text></g>`+
    arrow(V,'#3263b6',7)+arrow(base,'#ac5607',5,'5 5')+arrow(d,'#ca2756',3)+
    '<circle cx="155" cy="100" r="5" fill="#132f3a"/>';
}
const gpuRows=keys=>keys.map(key=>{
  const d=GPU[key],avg=a=>a.reduce((n,x)=>n+x,0)/a.length;
  return [d.name+(d.name==='AdamW'?' · '+d.rate:''),avg(d.test_pct),avg(d.test_ce),d.sec];
});
const studies={
  ajustes:{
    intro:'ResNet-18 en CIFAR-10 · 30 épocas · 3 semillas · RTX 4060 Ti. JM y Nesterov usan tasa máxima 0.06 y WD 0.005. Las dos tasas de AdamW usan WD 0.15.',
    rows:gpuRows(['ne','off','jm','ad','low']),
    text:'Frente a AdamW con tasa 0.0036, JM-ProMo A* ganó 0.420 puntos porcentuales y JM sin búsqueda ganó 0.440. Activar A* cambió la exactitud media en −0.020 puntos. La comparación reutiliza las imágenes de prueba y los controles previos.',
    url:'jm_astar/resnet/regularizacion/adamw'
  },
  wd:{
    intro:'ResNet-18 en CIFAR-10 · 30 épocas · 3 semillas · RTX 4060 Ti. Los tres métodos aplicaron decaimiento desacoplado de 0.005.',
    rows:gpuRows(['jm','off','ne']),
    text:'A* ganó en dos semillas frente a JM sin búsqueda. El promedio fue −0.020 puntos porcentuales y el tiempo subió 2.63 %. JM-ProMo A* tuvo la menor pérdida de prueba, pero JM sin búsqueda tuvo la menor pérdida de validación. AdamW quedó fuera de este control.',
    url:'jm_astar/resnet/regularizacion/controles'
  },
  original:{
    intro:'ResNet-18 en CIFAR-10 · 30 épocas · 3 semillas. Nesterov usó L2 acoplada de 0.0005. JM usó decaimiento desacoplado de 0.0005.',
    rows:[['JM-ProMo A*',90.543,.33740,42.91],['JM sin búsqueda',90.503,.33436,41.66],['Nesterov',92.187,.26787,41.03],['AdamW',90.397,.39221,42.07]],
    text:'Nesterov encabezó la comparación original. Activar A* cambió la exactitud en +0.040 puntos frente a JM sin búsqueda. Los tiempos se calcularon sobre 89 épocas emparejadas por una suspensión del equipo.',
    url:'jm_astar/resnet'
  },
  mnist:{
    intro:'MNIST 5k · red multicapa · 240 pasos · cinco pliegues con diez semillas cada uno. Cada método ajustó su tasa en validación.',
    rows:[['JM-ProMo A* cada 20 pasos',92.494],['JM sin búsqueda',92.626],['Nesterov',92.540],['AdamW',91.910]],
    text:'La búsqueda periódica quedó 0.046 puntos porcentuales por debajo de Nesterov. El 92.486 % de la regla por conflicto corresponde a un calendario diferente. En la auditoría inicial de poda, 600 de 600 decisiones coincidieron con la enumeración completa.',
    url:'jm_astar/activacion'
  }
};
function evidence(){
  const s=studies[$('study').value];
  const names=['Método','Exactitud','Pérdida','s/época'].slice(0,s.rows[0].length);
  $('protocol').textContent=s.intro+' Las métricas son medias de prueba.';
  const cells=s.rows.map(row=>'<tr>'+row.map((v,i)=>{
    if(!i)return `<td>${v}</td>`;
    const top=(i===1?Math.max:Math.min)(...s.rows.map(r=>r[i]));
    return `<td class="${v===top?'best':''}">${v.toFixed([0,3,5,2][i])}${i===1?' %':''}</td>`;
  }).join('')+'</tr>').join('');
  $('dataTable').innerHTML='<table><thead><tr>'+names.map(n=>`<th>${n}</th>`).join('')+'</tr></thead><tbody>'+cells+'</tbody></table>';
  $('finding').textContent=s.text;
  $('source').href='https://github.com/jesusmanueldl/momento-proyectado/tree/main/'+s.url;
}
$('study').onchange=evidence;$('angle').oninput=vectors;
makeTable();setup();vectors();evidence();
const resize=new ResizeObserver(()=>{map();chart();tree()});
for(const id of ['map','lens','chart'])resize.observe($(id));

})();
