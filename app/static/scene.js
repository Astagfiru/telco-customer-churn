// Orthographic projection of tenure, monthly payment and actual model score.
function createScene(canvas) {
  const ctx = canvas.getContext('2d');
  const layer = document.createElement('canvas');
  const bg = layer.getContext('2d');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const clamp = (x, min, max) => Math.min(max, Math.max(min, x));
  const projectRow = ([months, payment, score]) => [months / 72, (payment - 18) / 102, score];
  let yaw = .71, pitch = .34, drag, w, h, dpr, project, points = [];
  let dirty = true, frame = 0, threshold, start, target, current, time, label, selected;
  const light = '#45efbf', hot = '#ff748b', gold = '#ffd17e';
  function schedule(rebuild = false) {
    dirty ||= rebuild;
    if (!frame) frame = requestAnimationFrame(draw);
  }
  function path(c, pts, stroke, width = 1, fill = null) {
    c.beginPath();
    pts.forEach(([x,y],i) => i ? c.lineTo(x,y) : c.moveTo(x,y));
    if (fill) { c.closePath(); c.fillStyle = fill; c.fill(); }
    c.lineWidth = width;
    c.strokeStyle = stroke;
    c.stroke();
  }
  function dot(c, [x,y], radius, color) {
    c.beginPath(); c.arc(x,y,radius,0,2*Math.PI); c.fillStyle = color; c.fill();
  }
  function background() {
    dirty = false;
    bg.clearRect(0,0,w,h);
    const c = Math.cos(yaw), s = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const sx = Math.min((w-64)/1.43,h*1.12);
    const sy = (h-64)/(cp + 1.42*sp);
    project = (x,y,z) => [
      w/2 + ((x-.5)*c - (y-.5)*s)*sx,
      h/2 - 3 + (((x-.5)*s+(y-.5)*c)*sp - (z-.5)*cp)*sy
    ];
    const line = (a,b,color,weight) => path(bg,[project(...a),project(...b)],color,weight);
    const quad = z => [[0,0],[1,0],[1,1],[0,1]].map(([x,y]) => project(x,y,z));
    const sideX = s >= 0 ? 1 : 0, sideY = c >= 0 ? 1 : 0;
    path(bg,quad(0),'#447193',1,'#102e46cc');
    for (let i=0; i<=10; i++) {
      const n=i/10;
      line([n,0,0],[n,1,0],'#30506b');
      line([0,n,0],[1,n,0],'#30506b');
      if (i%2===0) {
        line([0,1-sideY,n],[1,1-sideY,n],'#36556d80');
        line([1-sideX,0,n],[1-sideX,1,n],'#36556d80');
      }
    }
    for (const x of [0,1]) for (const y of [0,1]) {
      line([x,y,0],[x,y,1],'#48709199');
    }
    const leftX = c>0 ? 0 : 1, leftY = s>0 ? 1 : 0;
    bg.font = '12px Consolas, monospace'; bg.textAlign = 'right';
    for (const z of [0,threshold,.5,1]) {
      const [x,y]=project(leftX,leftY,z);
      bg.fillStyle = z === threshold ? gold : '#a5bdd6';
      if (y>50 || x>150) bg.fillText(Math.round(z*100)+'%',Math.max(33,x-6),y+4);
    }
    function cloud(above) {
      for (const p of points) {
        if ((p[2]>=threshold)!==above) continue;
        dot(bg,project(...p),above?1.9:1.65,above?'#ff839aba':'#48e4c496');
      }
    }
    cloud(false);
    path(bg,quad(threshold),'#ffc669d9',1.25,'#ffbb421c');
    for (let i=1; i<5; i++) {
      line([i/5,0,threshold],[i/5,1,threshold],'#ffd17e35');
      line([0,i/5,threshold],[1,i/5,threshold],'#ffd17e35');
    }
    cloud(true);
    line([0,sideY,0],[1,sideY,0],'#71b2d4',1.35);
    line([sideX,0,0],[sideX,1,0],'#71b2d4',1.35);
    bg.fillStyle='#cfdfef'; bg.font='600 12px Segoe UI, sans-serif'; bg.textAlign='center';
    const axis = (p,t) => bg.fillText(t,clamp(p[0],62,w-62),Math.min(p[1]+21,h-6));
    axis(project(.5,sideY,0),'Стаж · мес.');
    axis(project(sideX,.5,0),'Платёж · $');
  }
  function draw(now) {
    frame = 0;
    if (!target || !w || !h) return;
    if (dirty) background();
    ctx.clearRect(0,0,w,h);
    ctx.drawImage(layer,0,0,w,h);
    const k = reduced.matches ? 1 : clamp((now-time)/245,0,1);
    current = target.map((v,i)=> v+(start[i]-v)*(1-k)**3);
    const [x,y,z]=current, pt=project(x,y,z), base=project(x,y,0);
    const color = selected ? hot : light;
    ctx.setLineDash([4,4]);
    path(ctx,[project(x,0,0),base,project(0,y,0)],'#76e9ffb3');
    path(ctx,[base,pt],'#ffffffd9',1.5);
    ctx.setLineDash([]);
    dot(ctx,base,3,'#d4faff');
    const [px,py] = pt;
    ctx.shadowColor=color; ctx.shadowBlur=16;
    dot(ctx,pt,9+(1-k)*7,color+'40');
    dot(ctx,pt,6.5,color);
    ctx.shadowBlur=0;
    dot(ctx,pt,3.2,'#fff');
    ctx.font='bold 13px Consolas, monospace';
    const width=ctx.measureText(label).width+18;
    const bx=clamp(px+(px>w*.58 ? -width-15 : 15),6,w-width-6);
    const by=clamp(py-33,px<150 ? 50 : 8,h-48);
    ctx.beginPath();ctx.roundRect(bx,by,width,25,5);
    ctx.fillStyle='#081321f5';ctx.fill();ctx.strokeStyle=color;ctx.stroke();
    ctx.fillStyle='#fff';ctx.fillText(label,bx+9,by+17);
    if (k<1) schedule();
  }
  new ResizeObserver(([entry]) => {
    ({width:w,height:h} = entry.contentRect);
    dpr=Math.min(2,window.devicePixelRatio||1);
    for (const view of [canvas,layer]) {
      view.width=Math.round(w*dpr); view.height=Math.round(h*dpr);
      view.getContext('2d').setTransform(dpr,0,0,dpr,0,0);
    }
    schedule(true);
  }).observe(canvas);
  function rotate(dx,dy) {
    yaw+=dx*.009; pitch=clamp(pitch+dy*.006,.14,.85); schedule(true);
  }
  canvas.onpointerdown=e=>{
    if (e.button!==0) return;
    canvas.setPointerCapture(e.pointerId); drag=e;
  };
  canvas.onpointermove=e=>{
    if (drag && drag.pointerId===e.pointerId) {
      rotate(e.clientX-drag.clientX,e.clientY-drag.clientY); drag=e;
    }
  };
  canvas.onlostpointercapture=()=>{ drag=null; };
  canvas.onkeydown=e=>{
    const step={ArrowUp:[0,12],ArrowDown:[0,-12],ArrowLeft:[-12,0],ArrowRight:[12,0]}[e.key];
    if (step) {e.preventDefault();rotate(...step);}
  };
  document.getElementById('reset-cam').onclick=()=>{yaw=.71;pitch=.34;schedule(true);};
  fetch('/static/cloud.json').then(r=>r.json()).then(rows=>{
    points=rows.map(projectRow);
    document.getElementById('sample').textContent=rows.length+' из теста';
    schedule(true);
  }).catch(()=>{document.getElementById('sample').textContent='Без фоновой выборки';});
  return (row,d,percent) => {
    if (threshold!==d.threshold) dirty=true;
    threshold=d.threshold; selected=d.prediction; label=percent;
    target=projectRow([row.tenure,row.MonthlyCharges,d.churn_probability]);
    start=current||target; time=performance.now(); schedule();
  };
}
