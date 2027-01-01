'use strict';
(()=>{
const $=id=>document.getElementById(id);
const keys=Object.keys(GPU),seeds=[820,821,822];
const colors={jm:'#c92255',off:'#7741b9',ne:'#245daa',ad:'#a54c00',low:'#086c66',old:'#525f75'};
let a='jm',b='ad';
const name=k=>GPU[k].name+(GPU[k].name==='AdamW'?' '+GPU[k].rate+' · WD '+GPU[k].wd:'');
const label=k=>GPU[k].name+' · η '+GPU[k].rate+' · WD '+GPU[k].wd;
const mean=xs=>xs.reduce((s,v)=>s+v,0)/xs.length;
const pct=()=>$('gpuMetric').value==='pct';
const round=(x,signed=false)=>{
  const k=pct()?3:5,v=Math.abs(x)<.5*10**(-k)?0:x;
  return (signed&&v>0?'+':'')+v.toFixed(k).replace('-','−')+(pct()?(signed?' pp':' %'):'');
};
const from=()=>$('zoom').checked?20:1;
function chart(){
  const metric=$('gpuMetric').value,k=+$('epoch').value;
  const start=from(),n=30-start;
  const series=[GPU[a][metric],GPU[b][metric]];
  const data=series.flatMap(r=>r.slice(start-1));
  const lo=Math.min(...data),hi=Math.max(...data),span=Math.max(1e-6,hi-lo);
  const low=lo-span*.06,high=hi+span*.06;
  const canvas=$('gpuChart'),w=canvas.clientWidth,h=canvas.clientHeight,r=Math.min(window.devicePixelRatio||1,2);
  canvas.width=Math.round(w*r);canvas.height=Math.round(h*r);
  const c=canvas.getContext('2d'); c.scale(r,r);
  const X=t=>48+(w-65)*(t-start)/n,Y=v=>h-31-(h-48)*(v-low)/(high-low);
  function line(path,color,width,dash=[]){
    c.beginPath();c.setLineDash(dash);c.strokeStyle=color;c.lineWidth=width;
    path.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke();c.setLineDash([]);
  }
  c.fillStyle='#435e6c';c.font='11px system-ui';c.textAlign='right';
  for(let i=0;i<=4;i++){
    const z=lo+span*i/4,y=Y(z);
    line([[48,y],[w-17,y]],'#dce4ea',1);
    c.fillText(z.toFixed(pct()?(span<6?1:0):(span<.25?3:2))+(pct()?'%':''),42,y+4);
  }
  c.textAlign='center';
  for(const i of start===1?[1,5,10,15,20,25,30]:[20,22,24,26,28,30]) c.fillText(i,X(i),h-9);
  line([[X(k),8],[X(k),h-29]],'#42626c',1,[3,3]);
  series.forEach((values,j)=>{
    const color=colors[j?b:a],pts=values.map((v,i)=>[X(i+1),Y(v)]).slice(start-1);
    line(pts,color,2.5,j?[6,4]:[]);
    const x=X(k),y=Y(values[k-1]);
    c.beginPath();if(j)c.rect(x-4,y-4,8,8);else c.arc(x,y,6,0,Math.PI*2);
    c.fillStyle=color;c.fill();c.strokeStyle='white';c.lineWidth=1.5;c.stroke();
  });
  const av=series[0][k-1],bv=series[1][k-1];
  $('epochLabel').textContent='Época '+k;
  $('gpuVals').textContent='A  '+round(av)+'   /   B  '+round(bv);
  $('gpuDiff').textContent='A − B   '+round(av-bv,true);
  canvas.setAttribute('aria-label',(pct()?'Exactitud':'Pérdida')+' de validación en la época '+k+'. '+name(a)+' '+round(av)+', '+name(b)+' '+round(bv));
}
function render(){
  for(const [id,key,other] of [['aGPU',a,b],['bGPU',b,a]]){
    const sel=$(id);
    sel.value=key;
    for(const opt of sel.options)opt.disabled=opt.value===other;
  }
  $('dotA').style.background=colors[a];$('dotB').style.background=colors[b];
  for(const el of document.querySelectorAll('[data-pair]'))el.setAttribute('aria-pressed',el.dataset.pair===a+','+b);
  const m='test_'+$('gpuMetric').value,x=GPU[a][m],y=GPU[b][m];
  const dif=x.map((p,i)=>p-y[i]),avg=mean(dif),max=Math.max(1e-12,...dif.map(Math.abs));
  const winner=d=>d===0?null:(d>0)===pct()?a:b;
  const bar=(d,i)=>{
    const width=47*Math.abs(d)/max;
    return '<div class="barRow"><b>'+seeds[i]+'</b><div class="track"><i style="background:'+(colors[winner(d)]||'#ccc')+';width:'+width+'%;left:'+(d<0?50-width:50)+'%"></i></div><span>'+round(d,true)+'</span></div>';
  };
  $('bars').innerHTML='<div class="axisKey"><span>−</span><span>0</span><span>+</span></div>'+dif.map(bar).join('');
  const tr=(head,u,v,d)=>'<tr><th scope="row">'+head+'</th><td>'+round(u)+'</td><td>'+round(v)+'</td><td>'+round(d,true)+'</td></tr>';
  $('seedRows').innerHTML=seeds.map((s,i)=>tr(s,x[i],y[i],dif[i])).join('')+tr('Media',mean(x),mean(y),avg);
  const lead=winner(avg),k=dif.filter(d=>winner(d)===lead).length;
  const statement=lead?name(lead)+' obtuvo '+(pct()?'mayor exactitud':'menor pérdida')+' media de prueba. El resultado favoreció a ese método en '+k+' de 3 semillas.':'Las medias de prueba coinciden.';
  let note='';
  if([a,b].includes('jm')){
    note=[a,b].includes('off')?'Activar A* cambió la exactitud en −0.020 pp y la pérdida en −0.00651. El entrenamiento tardó un 2.63 % más.':'Para aislar el efecto de la búsqueda, selecciona «¿Qué aporta A*?».';
  }else if([a,b].every(key=>['ad','old','low'].includes(key))){
    note=[a,b].includes('old')&&[a,b].includes('ad')?'Cambian la tasa y el decaimiento. Compara los dos ajustes de tasa 0.0018 para estudiar solo el decaimiento.':
      [a,b].includes('old')?'La tasa se mantiene en 0.0018. Solo cambia el coeficiente de decaimiento.':'Con WD 0.15, duplicar la tasa también cambia la contracción acumulada de los pesos.';
  }
  $('interpret').textContent=statement+' '+note;
  chart();
}
for(const id of ['aGPU','bGPU'])$(id).innerHTML=keys.map(k=>'<option value="'+k+'">'+label(k)+'</option>').join('');
$('aGPU').onchange=e=>{a=e.target.value;render()};
$('bGPU').onchange=e=>{b=e.target.value;render()};
$('swap').onclick=()=>{[a,b]=[b,a];render()};
for(const el of document.querySelectorAll('[data-pair]'))el.onclick=()=>{[a,b]=el.dataset.pair.split(',');render()};
$('gpuMetric').onchange=render;
$('epoch').oninput=chart;
$('zoom').onchange=()=>{$('epoch').min=from();chart()};
$('gpuChart').onclick=e=>{
  $('epoch').value=Math.round(from()+(30-from())*(e.offsetX-48)/($('gpuChart').clientWidth-65));
  chart();
};
$('downloadReal').onclick=()=>{
  const rows=['grupo,metodo,tasa,wd,conjunto,epoca,semilla,exactitud_pct,entropia_cruzada'];
  for(const [group,id] of [['A',a],['B',b]]){
    const g=GPU[id],base=[group,g.name,g.rate,g.wd];
    g.pct.forEach((p,i)=>rows.push([...base,'validacion',i+1,'media',p,g.ce[i]].join(',')));
    seeds.forEach((seed,i)=>rows.push([...base,'prueba',30,seed,g.test_pct[i],g.test_ce[i]].join(',')));
  }
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob(['\ufeff'+rows.join('\n')],{type:'text/csv;charset=utf-8'}));
  link.download='ResNet18_'+a+'_'+b+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),5000);
};
render();
new ResizeObserver(chart).observe($('gpuChart'));
})();
