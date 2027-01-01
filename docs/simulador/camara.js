/* Cámara y anotaciones. No modifica series ni parámetros del entrenamiento. */
'use strict';
function createCamera({$,redraw,line,dot,tag,methods}){
  const canvas=$('map'),stage=$('stage'),ptr=new Map();
  const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
  let active=true,cam=Relief.home(),model,prev,cache,spin=false,last=0,raf=0;
  const invalidate=()=>{cache=null;schedule()};
  function schedule(){
    if(!raf)raf=requestAnimationFrame(now=>{
      raf=0;
      if(spin){
        if(last)cam.yaw+=Math.min(90,now-last)*.00033;
        last=now;cache=null;schedule();
      }
      if(active)redraw();
    });
  }
  function rotate(on){
    last=0;spin=on;
    $('spin').setAttribute('aria-pressed',String(on));
    $('spin').textContent=on?'Ⅱ Detener giro':'↻ Giro automático';
    invalidate();
  }
  function reset(){cam=Relief.home();rotate(false)}
  function zoom(k){
    cam.zoom=clamp(cam.zoom*k,.65,3.6);
    $('zoomIn').disabled=cam.zoom>=3.6;
    $('zoomOut').disabled=cam.zoom<=.65;
    invalidate();
  }
  function mode(next){
    active=next;
    if(!active)rotate(false);
    $('cameraControls').hidden=$('orbitTip').hidden=!active;
    $('flat').setAttribute('aria-pressed',String(!active));
    $('three').setAttribute('aria-pressed',String(active));
    canvas.tabIndex=active?0:-1;
    canvas.classList.toggle('orbit',active);
    redraw();
  }
  $('flat').onclick=()=>mode(false);$('three').onclick=()=>mode(true);
  $('spin').onclick=()=>rotate(!spin);
  $('homeView').onclick=()=>{reset();zoom(1)};
  $('zoomIn').onclick=()=>zoom(1.22);$('zoomOut').onclick=()=>zoom(1/1.22);
  $('linearZ').onchange=()=>{model=null;invalidate()};
  $('enlarge').onclick=()=>{
    const open=stage.classList.toggle('maximized');
    document.body.classList.toggle('viewOpen',open);
    $('enlarge').textContent=open?'✕ Cerrar':'⛶ Ampliar';
    $('enlarge').setAttribute('aria-expanded',String(open));
    for(const node of document.querySelectorAll('header, footer, main > :not(.layout), .panel'))node.inert=open;
    if(!open)stage.scrollIntoView({block:'nearest'});
    invalidate();
  };
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&stage.classList.contains('maximized'))$('enlarge').click();
  });
  function move(dx,dy){
    cam.yaw+=dx;
    cam.pitch=clamp(cam.pitch+dy,.07,Math.PI/2);
    invalidate();
  }
  canvas.onkeydown=e=>{
    if(!active)return;
    const arrows={ArrowRight:[.12,0],ArrowLeft:[-.12,0],ArrowUp:[0,.08],ArrowDown:[0,-.08]};
    if(Object.hasOwn(arrows,e.key)){rotate(false);move(...arrows[e.key])}
    else if(e.key==='+'||e.key==='=')zoom(1.15);
    else if(e.key==='-')zoom(1/1.15);
    else if(e.key==='Home')$('homeView').click();
    else return;
    e.preventDefault();
  };
  canvas.onwheel=e=>{
    if(!active||e.ctrlKey||!e.shiftKey)return;
    e.preventDefault();zoom(Math.exp(-Math.sign(e.deltaY||e.deltaX)*.12));
  };
  const span=()=>{
    const [a,b]=ptr.values();return Math.hypot(a[0]-b[0],a[1]-b[1]);
  };
  canvas.onpointerdown=e=>{
    if(!active||e.button!==0||ptr.size>=2)return;
    canvas.setPointerCapture(e.pointerId);
    ptr.set(e.pointerId,[e.clientX,e.clientY]);
    rotate(false);canvas.classList.add('dragging');
  };
  canvas.onpointermove=e=>{
    if(!active||!ptr.has(e.pointerId))return;
    const old=ptr.get(e.pointerId),dist=ptr.size===2?span():0;
    const dx=e.clientX-old[0],dy=e.clientY-old[1];
    ptr.set(e.pointerId,[e.clientX,e.clientY]);
    if(ptr.size===2||e.shiftKey){
      if(dist>2)zoom(span()/dist);
      cam.x=clamp(cam.x+dx/ptr.size/canvas.clientWidth,-1,1);
      cam.y=clamp(cam.y+dy/ptr.size/canvas.clientHeight,-1,1);
      invalidate();
    }else move(dx*5/canvas.clientWidth,dy*2.1/canvas.clientHeight);
  };
  canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=e=>{
    ptr.delete(e.pointerId);
    if(!ptr.size){canvas.classList.remove('dragging');invalidate()}
  };
  function draw({c,w,h},run,scene,visible,time){
    if(!w||!h)return;
    if(prev!==run||!model){
      prev=run;model=Relief.mesh(run,scene,$('linearZ').checked);cache=null;
    }
    if(!cache||w!==cache.w||h!==cache.h){
      const moving=spin||ptr.size>0;
      const r=Math.min(moving?1:1.7,window.devicePixelRatio||1,Math.sqrt((moving?265000:1080000)/(w*h)));
      const W=Math.max(1,Math.round(w*r)),H=Math.max(1,Math.round(h*r));
      const layer=document.createElement('canvas');layer.width=W;layer.height=H;
      const ctx=layer.getContext('2d'),im=ctx.createImageData(W,H);
      const frame=Relief.frame(model,cam,W,H);
      const depth=Relief.raster(model,W,H,im.data);
      ctx.putImageData(im,0,0);
      cache={w,h,layer,depth,frame,W,H};
    }
    const {layer,depth,frame,W,H}=cache;
    const project=p=>{
      const [x,y,z]=frame.pos(...p),u=Math.round(x),v=Math.round(y);
      const hidden=u>=0&&v>=0&&u<W&&v<H&&depth[v*W+u]-z>Math.max(.008,3/frame.scale);
      return [x*w/W,y*h/H,hidden];
    };
    const bg=c.createLinearGradient(0,0,0,h);
    bg.addColorStop(0,'#173c50');bg.addColorStop(1,'#081f32');c.fillStyle=bg;c.fillRect(0,0,w,h);
    for(let k=-8;k<=8;k++){
      for(const swap of [true,false]){
        const xy=[-.8,.8].map(n=>{
          const [x,y]=frame.project(...(swap?[k/10,n]:[n,k/10]),-.045);
          return [x*w/W,y*h/H];
        });
        line(c,xy,'#87c3cb20',.9);
      }
    }
    c.drawImage(layer,0,0,w,h);
    const end=Math.floor(time),frac=time-end;
    const start=project(Sim.start),goal=project([0,0]);
    const markers=[];
    for(const id of Object.keys(methods).reverse()){
      if(!visible.has(id))continue;
      const path=run.paths[id],[,,col,dash]=methods[id];
      let chunk=[start],point=start;
      function paint(){
        c.globalAlpha=chunk[0][2]?.38:1;
        line(c,chunk,col,id==='jm'?3.5:2.6,dash,true);c.globalAlpha=1;
      }
      for(let i=1;i<=Math.ceil(time);i++){
        const [x,y]=path[i-1].p,dx=path[i].p[0]-x,dy=path[i].p[1]-y;
        const limit=i<=end?1:frac;
        const n=clamp(Math.ceil(Math.hypot(dx,dy)*limit*24),1,120);
        for(let j=1;j<=n;j++){
          const q=j/n*limit;
          point=project([x+dx*q,y+dy*q]);
          chunk.push(point);
          if(point[2]!==chunk[0][2]){paint();chunk=[point]}
        }
      }
      paint();markers.push({id,col,point});
    }
    dot(c,goal.slice(0,2),10,'#07203b66','#fff');dot(c,goal.slice(0,2),2.6,'#fff','#fff');
    dot(c,start.slice(0,2),4,'white');
    for(const {id,col,point:[x,y,hidden]} of markers){
      const size=id==='jm'?6.5:5;
      c.globalAlpha=hidden?.72:1;
      const g=c.createRadialGradient(x-2,y-2,.2,x,y,size);
      g.addColorStop(0,'#fff');g.addColorStop(.52,col);g.addColorStop(1,col);
      dot(c,[x,y],size,g,id==='jm'?'white':'#082136');c.globalAlpha=1;
    }
    for(const [p,name] of [[start,'Inicio'],[goal,'Mínimo']]){
      const [x,y]=p;
      if(x>=0&&x<=w&&y>=0&&y<=h)tag(c,name,x+(x>w-90?-63:13),y+(y>h-40?-18:18),w,h);
    }
    $('orientation').textContent=Math.round((cam.yaw*180/Math.PI%360+360)%360)%360+'°  /  '+Math.round(cam.pitch*180/Math.PI)+'°   ·   '+cam.zoom.toFixed(1)+'×';
    canvas.setAttribute('aria-label','Relieve 3D. '+scene.name+'. Paso '+end+'. '+$('orientation').textContent);
  }
  return {draw,get active(){return active},reset:()=>{reset();zoom(1)}};
}
