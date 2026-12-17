'use strict';
const g = id => document.getElementById(id);
const scene = createScene(g('hud'));
const toggles = [
  ['PaperlessBilling','Эл. счёт'], ['SeniorCitizen','Пожилой'], ['Partner','Партнёр'],
  ['Dependents','Иждивенцы'], ['PhoneService','Телефон'], ['MultipleLines','Неск. линий'],
  ['OnlineSecurity','Безопасность'], ['OnlineBackup','Бэкап'], ['DeviceProtection','Защита устр.'],
  ['TechSupport','Поддержка'], ['StreamingTV','ТВ-стриминг'], ['StreamingMovies','Кино']
];
const ru = {
  'Month-to-month':'помесячно','Two year':'2 года','One year':'1 год',
  'Fiber optic':'оптоволокно','Electronic check':'эл. чек','Mailed check':'бумажный чек',
  'Bank transfer (automatic)':'авто со счёта','Credit card (automatic)':'авто с карты',
  'No internet service':'нет интернета','No phone service':'нет телефона',No:'нет',Yes:'да',
  Female:'женский',Male:'мужской'
};
const fields = ['tenure','MonthlyCharges','TotalCharges','Contract','InternetService','PaymentMethod'];
const stages = ['Ввод','Признаки','Scaler / OHE','Инференс','SHAP и решение'];
const percent = x => (100*x).toFixed(1).replace('.',',')+'%';
const ms = x => x.toFixed(2).replace('.',',')+' мс';
const buttons = [], factors = [], meters = [];
let meta, timer, active = 0, pending, running = false, generation = 0, pulseTimer;

function element(parent,tag,cls,text) {
  const el=document.createElement(tag);
  if (cls) el.className=cls;
  if (text) el.textContent=text;
  parent.append(el);
  return el;
}
function makeControls() {
  for (const [id,text] of toggles) {
    const label=element(g('toggles'),'label','toggle');
    const input=element(label,'input');
    input.id=id; input.type='checkbox';
    element(label,'span','',text);
  }
  for (let i=0;i<8;i++) {
    const item=element(g('shap-list'),'div','factor');
    const row=element(item,'label');
    const name=element(row,'span'), value=element(row,'b');
    const bar=element(element(item,'div','track'),'i');
    factors.push({item,name,value,bar});
  }
  for (const name of stages) {
    const item=element(g('pipe'),'div');
    const row=element(item,'div','timing');
    element(row,'span','',name);
    const number=element(row,'b','', '—');
    const bar=element(element(item,'div','rail'),'i');
    meters.push({number,bar});
  }
  for (const path of document.querySelectorAll('.wires path')) {
    const pulse=path.cloneNode();
    pulse.classList.add('pulse');
    path.after(pulse);
  }
}
function payload() {
  const row={gender:'Male'};
  for (const id of fields) row[id]=g(id).type==='range' ? +g(id).value : g(id).value;
  for (const [id] of toggles) {
    row[id]=id==='SeniorCitizen' ? Number(g(id).checked) : g(id).checked?'Yes':'No';
  }
  return row;
}
function updateInputs(row) {
  g('v-tenure').textContent=row.tenure+' мес.';
  g('v-mc').textContent='$'+row.MonthlyCharges.toFixed(2);
  g('v-tc').textContent='$'+row.TotalCharges;
  for (const id of fields.slice(0,3)) {
    const input=g(id);
    input.style.setProperty('--fill',(row[id]-input.min)/(input.max-input.min)*100+'%');
  }
  g('services').textContent=toggles.slice(4).filter(([k])=>row[k]==='Yes').length+' / 8';
  buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===active)));
}
function renderDrivers(data) {
  const max=Math.max(.05,...data.map(d=>Math.abs(d.shap)));
  factors.forEach(({item,name,value,bar},i)=>{
    const d=data[i];
    item.hidden=!d;
    if (!d) return;
    const [feature,category]=d.label_ru.split(': ');
    // A one-hot column can influence the prediction even when its value is zero.
    const inactive=category && d.value===0;
    name.textContent=category ? feature+(inactive?' ≠ ':' · ')+(ru[category]||category) : feature;
    item.title=(inactive?'Категория отсутствует у клиента. ':'')+d.feature+'  |  '+d.shap.toFixed(4);
    const positive=d.shap>0, len=Math.abs(d.shap)/max*50;
    value.textContent=(positive?'+':'')+d.shap.toFixed(3).replace('.',',');
    bar.style.background=value.style.color=positive?'var(--rose)':'var(--teal)';
    bar.style.left=(positive?50:50-len)+'%';
    bar.style.width=len+'%';
  });
}
function showStatus(text,ok) {
  g('status').textContent=text;
  g('status').dataset.ok=String(ok);
}
function render(row,d,roundtrip) {
  const score=percent(d.churn_probability);
  document.body.style.setProperty('--accent',d.prediction?'var(--rose)':'var(--teal)');
  showStatus('В сети',true);
  g('p-churn').textContent=g('score').textContent=score;
  g('p-stay').textContent=percent(d.stay_probability);
  g('risk-tier').textContent=d.risk_tier[0]+d.risk_tier.slice(1).toLowerCase();
  g('bar-churn').style.width=d.churn_probability*100+'%';
  g('lat-badge').textContent='API '+ms(roundtrip);
  for (const [name,val] of Object.entries(d.model_votes)) {
    const vote=g('vote-'+name);
    vote.textContent=percent(val);
    vote.className=val>=d.threshold?'high':'low';
  }
  renderDrivers(d.top_drivers);
  g('decision').textContent=d.prediction?'Связаться с клиентом':'Без предложения';
  const net=d.prediction?Math.round(d.churn_probability*meta.benefit-meta.cost):0;
  g('money').textContent='Оценка '+(net>0?'+':'')+net+' $';
  g('money').title='Вероятность ухода × '+meta.benefit+' $ − '+meta.cost+' $ за контакт';
  // Risk bands and contact policy have separate cutoffs. Use the API risk_tier for the badge.
  const action=d.retention_action.replace(/^(Низкий риск оттока\. |[А-ЯЁ ]+РИСК: необходимо )/,'');
  g('advice').textContent=action[0].toUpperCase()+action.slice(1);
  const max=Math.max(.01,...d.stages.map(s=>s.ms));
  d.stages.forEach(({ms:duration},i)=>{
    meters[i].number.textContent=ms(duration);
    meters[i].bar.style.width=100*duration/max+'%';
  });
  const cached=d.stages[3].name.includes('CACHE');
  meters[3].number.textContent=cached?'Кэш':ms(d.stages[3].ms);
  g('tlog').textContent='Сервер '+ms(d.latency_ms)+'   /   '+new Date().toLocaleTimeString('ru-RU');
  g('tlog').title='Вектор · '+d.tensor_hex;
  scene(row,d,score);
  const flow=document.querySelector('.voting');
  flow.classList.add('live');
  clearTimeout(pulseTimer);
  pulseTimer=setTimeout(()=>flow.classList.remove('live'),720);
}

// One in-flight call and one replaceable slot for the most recent input.
async function pump() {
  if (running || !meta) return;
  running=true;
  while (pending) {
    const {row,id}=pending;
    pending=null;
    const start=performance.now();
    try {
      const response=await fetch('/predict',{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(row),
        signal:AbortSignal.timeout(10000)
      });
      if (!response.ok) throw new Error(response.status);
      const data=await response.json();
      if (generation===id) render(row,data,performance.now()-start);
    } catch (e) {
      if (generation===id) {
        showStatus('Ошибка запроса',false);
        g('decision').textContent='Нет нового прогноза';
        g('money').textContent='';
        g('advice').textContent='Показаны предыдущие данные. Измените параметр, чтобы повторить запрос.';
      }
    }
  }
  running=false;
}
function predict() {
  const row=payload();
  updateInputs(row);
  pending={row,id:++generation};
  pump();
}
function preset(index) {
  active=index;
  const row=meta.demo_presets[index].data;
  for (const id of fields) g(id).value=row[id];
  for (const [id] of toggles) g(id).checked=row[id]==='Yes'||row[id]===1;
  predict();
}
function stopDemo() {
  clearInterval(timer);timer=null;
  g('demo').setAttribute('aria-pressed','false');
  g('demo').textContent='▶  Автопоказ';
}
function setup(data) {
  meta=data;
  g('m-badge').textContent=meta.model_name;
  g('inputs').textContent=meta.inputs;
  const threshold=Math.round(meta.threshold*100)+'%';
  g('thr-mark').style.left=g('cutoff').style.left=threshold;
  g('plane').textContent=g('cutoff').textContent='Порог '+threshold;
  const weights=Object.values(meta.weights), total=weights.reduce((a,b)=>a+b,0);
  g('weight-label').textContent='Веса  '+weights.join(' : ');
  for (const [name,weight] of Object.entries(meta.weights)) {
    const node=element(g('models'),'div');
    element(node,'strong','',name);
    element(node,'span','',Math.round(100*weight/total)+'%');
    element(node,'b','','—').id='vote-'+name;
  }
  meta.demo_presets.forEach(({label},i)=>{
    const b=element(g('presets'),'button');
    element(b,'i','',String(i+1).padStart(2,'0'));
    b.append(label);
    b.onclick=()=>{ stopDemo();preset(i); };
    buttons.push(b);
  });
  const demo=element(g('presets'),'button');
  demo.id='demo';stopDemo();
  demo.onclick=()=>{
    if (timer) return stopDemo();
    const next=()=>preset((active+1)%buttons.length);
    demo.textContent='Ⅱ  Пауза';demo.setAttribute('aria-pressed','true');
    next();timer=setInterval(next,3000);
  };
  document.querySelector('.controls').oninput=e=>{
    stopDemo();active=-1;
    if (['tenure','MonthlyCharges'].includes(e.target.id))
      g('TotalCharges').value=Math.round(g('tenure').value*g('MonthlyCharges').value);
    predict();
  };
  preset(0);
}
makeControls();
fetch('/meta').then(r=>r.json()).then(setup).catch(()=>{
  showStatus('Нет связи',false);
  g('advice').textContent='Проверьте запуск локального сервера и обновите страницу.';
});
