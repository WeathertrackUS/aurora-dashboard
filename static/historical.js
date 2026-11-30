/* Historical observations: independent sources, explicit gaps, UTC throughout. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const safeURL = value => { try { const u = new URL(value); return u.protocol === 'https:' ? escape(u.href) : '#'; } catch { return '#'; } };
  const dayMS = 86400000;
  const today = new Date().toISOString().slice(0, 10);
  const dateOf = value => new Date(value + 'T00:00:00Z');
  const validDay = day => /^\d{4}-\d{2}-\d{2}$/.test(day)&&Number.isFinite(dateOf(day).getTime())&&dateOf(day).toISOString().slice(0,10)===day&&day>='1932-01-01'&&day<=today;
  const shift = (value, days) => new Date(dateOf(value).getTime() + days * dayMS).toISOString().slice(0, 10);
  const clock = value => value ? new Date(value).toLocaleTimeString('en-GB', {timeZone:'UTC',hour:'2-digit',minute:'2-digit'}) : '—';
  const valid = value => typeof value === 'number' && Number.isFinite(value);
  const num = (value, places = 0) => valid(value) ? value.toLocaleString('en-US', {maximumFractionDigits:places}) : '—';
  const names = {xray:'NOAA GOES X-ray Sensor',kp:'GFZ planetary Kp',omni:'NASA OMNI / CDAWeb',flares:'NOAA GOES flare catalog',events:'NASA CCMC DONKI',reports:'NOAA / USAF daily reports'};
  const kinds = {FLR:'Solar flare',CME:'Coronal mass ejection',GST:'Geomagnetic storm',SEP:'Solar energetic particle event',IPS:'Interplanetary shock',HSS:'High-speed stream'};
  const state = {date:'', sources:{}, controller:null, revision:0, search:[], limit:50, searchController:null};
  const charts = new Map();
  const palette = {sage:'#a0c4bc',blue:'#86aabe',rose:'#d58c85',amber:'#d5b074',violet:'#aca1c1'};
  let toastTimer;
  function toast(message) { $('toast').textContent=message; $('toast').hidden=false; clearTimeout(toastTimer); toastTimer=setTimeout(() => $('toast').hidden=true,4000); }
  function emptyChart(id,message) { if(charts.has(id)) { charts.get(id).dispose(); charts.delete(id); } $(id).innerHTML=`<p class="empty">${escape(message)}</p>`; }
  function rows(source) { return state.sources[source]?.data || []; }
  function values(source,key) { return rows(source).map(r=>r[key]).filter(valid); }
  function extreme(source,key,method) { const list=values(source,key); return list.length ? Math[method](...list) : null; }
  function metric(id,value,unit='',digits=0) { $(id).innerHTML=`${num(value,digits)}${valid(value)&&unit?` <small>${escape(unit)}</small>`:''}`; }

  // Interpolate muted colors in measurement space, not relative to each line's peak.
  // Only the fill is smoothed: observed values and gaps are never interpolated.
  function intensity(stops, low, high, logarithmic, top, bottom) {
    const transform = n => logarithmic ? Math.log10(n) : n;
    const anchors=stops.map(([value,color])=>[transform(value), color]);
    const lo=transform(low), hi=transform(high);
    const colors=Array.from({length:65},(_,i)=>{
      const offset=i/64, value=hi-offset*(hi-lo);
      let left=anchors[0],right=anchors.at(-1);
      if(value<=left[0]) right=left;
      else if(value>=right[0]) left=right;
      else for(let j=1;j<anchors.length;j++) if(value<=anchors[j][0]) {left=anchors[j-1];right=anchors[j];break;}
      let mix=right[0]===left[0]?0:(value-left[0])/(right[0]-left[0]); mix=mix*mix*(3-2*mix);
      const rgb=[0,1,2].map(k=>Math.round(left[1][k]+(right[1][k]-left[1][k])*mix));
      return {offset,color:`rgba(${rgb.join(',')},0.24)`};
    });
    return new echarts.graphic.LinearGradient(0,top,0,bottom,colors,true);
  }
  const C={green:[109,158,137],amber:[192,159,102],red:[189,112,106],violet:[149,131,172],blue:[113,155,178]};
  const fills={
    xray:[[1e-9,C.blue],[1e-7,C.green],[1e-6,C.green],[1e-5,C.amber],[1e-4,C.red],[1e-3,C.violet]],
    kp:[[0,C.green],[4,C.green],[5,C.amber],[7,C.red],[9,C.violet]],
    speed:[[200,C.green],[400,C.green],[600,C.amber],[800,C.red],[1200,C.violet]],
    density:[[0,C.green],[10,C.green],[25,C.amber],[50,C.red],[100,C.violet]],
    dst:[[-500,C.violet],[-200,C.red],[-50,C.amber],[0,C.green],[100,C.green]],
    bz:[[-60,C.violet],[-25,C.red],[-10,C.amber],[0,C.green],[60,C.green]],
    protons:[[.001,C.green],[1,C.green],[10,C.amber],[100,C.red],[1000,C.violet]]
  };
  function draw(id, data, series, settings={}) {
    if(!window.echarts) { emptyChart(id,'Chart library could not load. Observations are still available in the JSON export.'); return; }
    const observed=data.flatMap(r=>series.map(s=>r[s.key])).filter(v=>valid(v)&&(!settings.log||v>0));
    if(!observed.length) { emptyChart(id,settings.empty || 'No valid measurements in this archive for the selected day.'); return; }
    const low=settings.min ?? (Math.min(0,...observed) < 0 ? Math.min(...observed)*1.15 : Math.max(0,Math.min(...observed)*.8));
    const high=settings.max ?? Math.max(low+1,Math.max(...observed)*1.15);
    const start=dateOf(state.date).getTime(), end=start+dayMS;
    const element=$(id); element.innerHTML='';
    let chart=charts.get(id); if(chart) chart.dispose();
    chart=echarts.init(element,null,{renderer:'canvas'}); charts.set(id,chart);chart.group='archive-day';
    const top=settings.log?24:25, bottom=58;
    const formatValue=v=>!valid(v)?'No data':settings.log?v.toExponential(2):num(v,2);
    const option={animation:false,useUTC:true,backgroundColor:'transparent',textStyle:{fontFamily:'Inter, sans-serif'},
      grid:{top,right:settings.classAxis?45:20,bottom,left:settings.log?62:48},
      tooltip:{trigger:'axis',confine:true,backgroundColor:'#20282d',borderColor:'#414e56',textStyle:{color:'#e2e8eb',fontSize:11},
        formatter:items=>{const first=items[0];if(!first)return '';return `<strong>${escape(clock(first.value[0]))} UTC${settings.bar?' · interval midpoint':''}</strong><br>`+items.map(p=>`${escape(p.seriesName)}: ${formatValue(p.value[1])} ${escape(settings.unit||'')}`).join('<br>');}},
      xAxis:{type:'time',min:start,max:end,splitNumber:5,axisLine:{lineStyle:{color:'#39454b'}},axisTick:{show:false},axisLabel:{color:'#99a9b2',fontSize:9,hideOverlap:true,formatter:v=>v===end?'24:00':clock(v)},splitLine:{show:false}},
      yAxis:{type:settings.log?'log':'value',min:low,max:high,splitNumber:4,axisLabel:{color:'#99a9b2',fontSize:9,formatter:v=>settings.log?Number(v).toExponential(0):num(v)},axisLine:{show:false},axisTick:{show:false},splitLine:{lineStyle:{color:'rgba(159,177,186,.08)'}}},
      dataZoom:[{type:'inside',xAxisIndex:0,filterMode:'none',zoomOnMouseWheel:'ctrl',moveOnMouseMove:true,preventDefaultMouseMove:false},
        {type:'slider',xAxisIndex:0,filterMode:'none',bottom:10,height:14,left:settings.log?62:48,right:settings.classAxis?45:20,
          showDetail:false,showDataShadow:false,brushSelect:true,borderColor:'#39454b',backgroundColor:'#141b1f',
          fillerColor:'rgba(160,196,188,.12)',handleSize:'100%',handleStyle:{color:'#809d95',borderColor:'#a0c4bc'},moveHandleSize:0}],
      series:series.map((s,i)=>({name:s.name,type:settings.bar?'bar':'line',symbol:'none',showSymbol:false,connectNulls:false,smooth:false,clip:true,
        barMaxWidth:54,lineStyle:{color:s.color,width:i===0?1.6:1.2,type:s.dashed?'dashed':'solid'},itemStyle:{color:s.color},
        areaStyle:i===0&&!settings.bar?{origin:settings.origin||'auto',color:intensity(fills[settings.fill||'bz'],low,high,settings.log,top,element.clientHeight-bottom)}:undefined,
        data:data.map(r=>[Date.parse(r.time)+(settings.bar?1.5*3600000:0),settings.log&&r[s.key]<=0?null:r[s.key]??null])
      }))};
    if(settings.classAxis) option.yAxis=[option.yAxis,{...option.yAxis,position:'right',splitLine:{show:false},
      axisLabel:{color:'#a1afb7',fontSize:9,formatter:value=>({'1e-8':'A','1e-7':'B','1e-6':'C','1e-5':'M','1e-4':'X','1e-3':'X10','1e-2':'X100'}[Number(value).toExponential(0)]||'')}}];
    if(settings.bar) option.series[0].data=data.map(r=>({value:[Date.parse(r.time)+1.5*3600000,r.kp],itemStyle:{color:r.kp>=7?palette.rose:r.kp>=5?palette.amber:palette.sage,opacity:.8}}));
    chart.setOption(option);chart.__archive={data,series,settings};echarts.connect('archive-day');
  }
  function renderCharts(source) {
    const payload=state.sources[source], data=payload?.data || [];
    const message=payload?.message || 'No valid measurements are available for this day.';
    if(source==='xray') {
      $('xray-label').textContent=payload.satellite || 'NOAA / GOES';
      $('status-xray').textContent=payload.status==='ok'?`${payload.satellite} · ${num(payload.valid_samples)} / 1,440 valid long-channel minutes · science calibration` : message;
      $('status-xray').dataset.error=payload.status!=='ok';
      const max=extreme('xray','long','max');
      draw('chart-xray',data,[{key:'long',name:'0.1–0.8 nm',color:palette.sage},{key:'short',name:'0.05–0.4 nm',color:palette.blue}],{log:true,min:1e-9,max:Math.max(1e-4,10**Math.ceil(Math.log10(max||1e-4))),fill:'xray',classAxis:true,unit:'W/m²',empty:message});
    } else if(source==='kp') {
      $('status-kp').textContent=payload.status==='ok'?`${data.length} / 8 intervals · ${data.every(r=>r.quality==='def')?'definitive':'includes preliminary or unspecified values'} · GFZ CC BY 4.0`:message;
      draw('chart-kp',data,[{key:'kp',name:'Kp',color:palette.sage}],{min:0,max:9,bar:true,empty:message});
    } else if(source==='omni') {
      const options=[['dst','Dst',palette.sage,'nT'],['speed','Speed',palette.blue,'km/s'],['bz','Bz (GSM)',palette.sage,'nT'],['density','Density',palette.violet,'p/cm³'],['protons','>10 MeV protons',palette.amber,'pfu']];
      for(const [key,name,color,unit] of options) {
        const specs=[{key,name,color}];if(key==='bz')specs.push({key:'bt',name:'Bt',color:palette.blue,dashed:true});
        const settings={fill:key,unit,empty:payload.status==='ok'?'No valid measurements for this channel on the selected day.':message};
        if(key==='protons'){settings.log=true;settings.min=.001;settings.max=Math.max(10,10**Math.ceil(Math.log10(extreme('omni',key,'max')||10)));}
        if(key==='speed')settings.min=200;
        draw('chart-'+key,data,specs,settings);
        const count=data.filter(r=>valid(r[key])).length;
        $('chart-'+key).nextElementSibling.textContent=payload.status==='ok'?`${count} / 24 hourly samples${key==='bz'?' · solid Bz / dashed Bt':''}${key==='protons'?' · OMNI composite':''} · gaps retained`:message;
      }
    }
  }
  function renderSummary() {
    const flares=rows('flares'), strongest=flares.reduce((a,b)=>!a||(b.flux||0)>(a.flux||0)?b:a,null);
    $('metric-flare').textContent=strongest?`${strongest.saturated?'≥ ':''}${strongest.class}`:(state.sources.flares?.status==='ok'?'None':'—');
    $('detail-flare').textContent=strongest?`${clock(strongest.time)} UTC${strongest.region?' · AR '+strongest.region:''}`:'NOAA science catalog';
    metric('metric-kp',extreme('kp','kp','max'),'',2);metric('metric-dst',extreme('omni','dst','min'),'nT');metric('metric-speed',extreme('omni','speed','max'),'km/s');metric('metric-bz',extreme('omni','bz','min'),'nT',1);
    const reports=state.sources.reports, hasRegions=reports?.data?.some(r=>r.type==='SRS'&&r.status==='ok');
    metric('metric-regions',hasRegions?reports.regions.length:null);
    const completed=Object.keys(state.sources).length, okay=Object.values(state.sources).filter(s=>s.status==='ok').length;
    $('load-status').textContent=completed<6?`${completed} of 6 archives checked…`:`${okay} of 6 archives available${okay<6?' · see coverage below':''}`;
    $('export').disabled=completed<6;
    $('context-title').textContent=completed<6?'Building the day’s record':'The day in the records';
    $('context-text').textContent=state.sources.flares?.status==='ok'?`${flares.length} flare detection${flares.length===1?'':'s'} in NOAA’s science catalog${strongest?`, with a strongest reported class of ${strongest.class} at ${clock(strongest.time)} UTC`:''}.`:'The flare catalog is pending or unavailable. Available measurements and original reports provide the remaining context.';
    const facts=[['DONKI event records',state.sources.events?`${rows('events').length}${state.sources.events.status!=='ok'?' (partial coverage)':''}`:'Pending'],['Sunspot number (OMNI)',num(extreme('omni','sunspots','max'))],['10.7 cm radio flux',`${num(extreme('omni','f107','max'),1)}${values('omni','f107').length?' sfu':''}`],['Peak >10 MeV protons',`${num(extreme('omni','protons','max'),2)}${values('omni','protons').length?' pfu':''}`]];
    $('context-facts').innerHTML=facts.map(([key,value])=>`<div><span>${escape(key)}</span><strong>${escape(value)}</strong></div>`).join('');
  }
  function renderTimeline(updateRegions=false) {
    const flareSource=state.sources.flares;
    const events=[...rows('flares').map(r=>({...r,type:'FLR',url:flareSource.file_url})),...rows('events')].sort((a,b)=>a.time.localeCompare(b.time));
    if(updateRegions) {
      const selected=$('event-region').value;
      const regions=[...new Set(events.map(r=>r.region).filter(Boolean))].sort((a,b)=>a-b);
      $('event-region').innerHTML='<option value="all">All active regions</option>'+regions.map(r=>`<option value="${r}">AR ${r}</option>`).join('');
      if(regions.map(String).includes(selected))$('event-region').value=selected;
    }
    const type=$('event-type').value,region=$('event-region').value;
    const filtered=events.filter(r=>(type==='all'||r.type===type)&&(region==='all'||String(r.region)===region));
    const pending=!state.sources.flares||!state.sources.events;
    const gaps=[['flares','NOAA flares'],['events','DONKI']].filter(([key])=>state.sources[key]&&state.sources[key].status!=='ok').map(([,label])=>label);
    $('event-coverage').textContent=`${filtered.length} records shown${pending?' · additional catalog loading':''}${gaps.length?' · incomplete coverage: '+gaps.join(', '):''}. Catalog absence does not establish that no event occurred. Radio events are included in the original NOAA event log below.`;
    $('timeline').innerHTML=filtered.length?filtered.map(r=>{
      const flare=r.type==='FLR', badge=flare?r.class:r.type;
      const title=flare?`${r.class} solar flare${r.region?' · AR '+r.region:''}`:kinds[r.type];
      const detail=flare?`Start ${clock(r.start)} · peak ${clock(r.time)} · end ${clock(r.end)} UTC${r.saturated?' · detector saturated; reported peak is a lower limit':''}`:[r.location,r.region?'AR '+r.region:'',valid(r.speed)?num(r.speed)+' km/s (CME analysis)':'',...(r.instruments||[])].filter(Boolean).join(' · ');
      return `<article class="timeline-item"><time datetime="${escape(r.time)}">${clock(r.time)}</time><span class="event-badge ${flare?'flare-'+String(r.class).charAt(0).toLowerCase():r.type}">${escape(badge)}</span><div><h3>${escape(title)}</h3><p>${escape(detail)}</p>${r.note?`<details><summary>Catalog notes</summary><p>${escape(r.note)}</p></details>`:''}</div>${r.url?`<a href="${safeURL(r.url)}" target="_blank" rel="noopener noreferrer">${flare?'NOAA':'NASA'} record ↗</a>`:''}</article>`;
    }).join(''):`<p class="empty">${pending?'Loading event catalogs…':gaps.length?'No matching records in the available catalogs. Some source coverage is missing.':'No matching events recorded in these catalogs. Try another filter or consult the daily reports.'}</p>`;
  }
  function table(headings,body) { return `<table><thead><tr>${headings.map(h=>`<th scope="col">${escape(h)}</th>`).join('')}</tr></thead><tbody>${body}</tbody></table>`; }
  function renderReports() {
    const p=state.sources.reports;
    $('region-issued').textContent=p.issued?`NOAA / USAF · issued ${p.issued}`:'No region snapshot is available for this date.';
    $('region-table').innerHTML=p.regions?.length?table(['NOAA region','Location','Area (µHem)','Spots','McIntosh','Magnetic class'],p.regions.map(r=>`<tr><td><button data-region="${r.region}">AR ${r.region} ↗</button></td><td>${escape(r.location)}</td><td>${num(r.area)}</td><td>${num(r.spots)}</td><td>${escape(r.classification)}</td><td>${escape(r.magnetic)}</td></tr>`).join('')):`<p class="empty">${p.data.some(r=>r.type==='SRS'&&r.status==='ok')?'No numbered sunspot groups were listed in this snapshot.':'No region summary is available. Consult the source coverage below.'}</p>`;
    $('report-list').innerHTML=p.data.length?p.data.map(r=>`<details><summary>${escape(r.title)}<span>${r.status==='ok'?'View original report':'Not available for this date'}</span></summary>${r.text?`<a class="report-link" href="${safeURL(r.url)}" target="_blank" rel="noopener noreferrer">Open NOAA source ↗</a><pre>${escape(r.text)}</pre>`:'<p class="empty">This report could not be retrieved for the selected issue date.</p>'}</details>`).join(''):'<p class="empty">Daily reports could not be retrieved. Retry the NOAA reports source below.</p>';
  }
  function renderSources() {
    $('source-grid').innerHTML=Object.entries(names).map(([key,title])=>{
      const p=state.sources[key], status=p?.status||'loading',labels={ok:'Available',partial:'Partial',unavailable:'No coverage',error:'Unavailable',loading:'Loading…'};
      return `<article class="source-card"><div><h3>${escape(title)}</h3><span class="source-state ${status}">${labels[status]}</span></div><p>${escape(p?.coverage||(p?'Coverage could not be checked.':'Checking the selected date…'))}</p>${p?.message?`<p class="message">${escape(p.message)}</p>`:''}${p?.url?`<a href="${safeURL(p.file_url||p.url)}" target="_blank" rel="noopener noreferrer">${p.file_url?'Open source data':'About this archive'} ↗</a>`:''}${p&&status!=='ok'?`<button data-retry="${key}">Retry source</button>`:''}</article>`;
    }).join('');
  }
  async function loadSource(source,revision,signal) {
    const timerController=new AbortController(),timer=setTimeout(()=>timerController.abort(),110000);
    const cancel=()=>timerController.abort();signal.addEventListener('abort',cancel,{once:true});
    let payload;
    try { const response=await fetch(`/api/archive/${source}?date=${state.date}`,{signal:timerController.signal});payload=await response.json();if(!response.ok)throw new Error(payload.error||'Archive request failed'); }
    catch(error) {if(signal.aborted)return;payload={source,title:names[source],status:'error',data:[],message:'The archive did not respond. Retry this source below.'};}
    finally {clearTimeout(timer);signal.removeEventListener('abort',cancel);}
    if(revision!==state.revision)return;
    state.sources[source]=payload;
    if(['xray','kp','omni'].includes(source))renderCharts(source);
    if(['flares','events'].includes(source))renderTimeline(true);
    if(source==='reports')renderReports();
    renderSummary();renderSources();
  }
  function loadDay(day,{historyMode='push'}={}) {
    if(!validDay(day)){$('notice').textContent='Choose a valid date between 1932 and today (UTC).';return;}
    state.controller?.abort();state.controller=new AbortController();state.revision++;state.date=day;state.sources={};
    $('day').value=day;$('day-title').textContent=dateOf(day).toLocaleDateString('en-US',{timeZone:'UTC',weekday:'long',month:'long',day:'numeric',year:'numeric'});
    $('notice').textContent=day>shift(today,-7)?'Recent science archives may still be processing. Each source reports its own availability.':'';
    $('previous').disabled=day==='1932-01-01';$('next').disabled=day===today;
    $('event-type').value='all';$('event-region').innerHTML='<option value="all">All active regions</option>';
    document.querySelectorAll('[data-day]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.day===day));
    if(historyMode!=='none'){const url=new URL(location.href);url.searchParams.set('date',day);url.hash='';history[historyMode==='replace'?'replaceState':'pushState']({},'',url);}
    $('imagery-link').href=`https://helioviewer.org/?date=${encodeURIComponent(day+'T12:00:00Z')}`;
    for(const id of ['xray','kp','dst','speed','bz','density','protons'])emptyChart('chart-'+id,'Loading archived observations…');
    $('xray-label').textContent='NOAA / GOES';$('status-xray').textContent='Loading one-minute observations…';$('status-kp').textContent='Loading geomagnetic indices…';
    document.querySelectorAll('.omni-status').forEach(el=>el.textContent='Loading hourly observations…');
    $('region-table').innerHTML='<p class="empty">Loading region report…</p>';$('region-issued').textContent='Sunspot groups in the daily NOAA / USAF region summary';$('report-list').innerHTML='<p class="empty">Loading original daily reports…</p>';
    renderSummary();renderSources();renderTimeline();
    for(const source of Object.keys(names))loadSource(source,state.revision,state.controller.signal);
  }
  async function searchArchive() {
    const start=$('search-start').value,end=$('search-end').value;
    if(start>end||dateOf(end)-dateOf(start)>=366*dayMS){$('search-status').textContent='Choose an ordered range of up to one year (366 days).';return;}
    state.searchController?.abort();const controller=new AbortController();state.searchController=controller;
    $('search-button').disabled=true;$('search-status').textContent='Searching NOAA’s archived flare detections…';$('search-results').innerHTML='';$('more-results').hidden=true;
    const params=new URLSearchParams({start,end,region:$('search-region').value.trim(),class:$('search-class').value});
    try {
      const response=await fetch('/api/archive-search?'+params,{signal:controller.signal});const payload=await response.json();if(!response.ok)throw new Error(payload.error||'Search failed.');
      state.search=payload.data;state.limit=50;
      $('search-status').textContent=`${payload.data.length} matching flares · ${start} through ${end}${payload.missing_years.length?' · incomplete search: archive unavailable for '+payload.missing_years.join(', '):''}. Select a day to inspect its full record.`;
      renderSearch();
    } catch(error) {if(error.name!=='AbortError')$('search-status').textContent=error.message==='Failed to fetch'?'Could not reach the archive. Please retry.':error.message;}
    finally {if(state.searchController===controller)$('search-button').disabled=false;}
  }
  function renderSearch() {
    $('search-results').innerHTML=state.search.length?table(['Peak (UTC)','Flare class','Active region','Start / end (UTC)','Satellite','Day view'],state.search.slice(0,state.limit).map(r=>`<tr><td>${escape(r.time.slice(0,10))} ${clock(r.time)}</td><td><span class="class-tag">${escape(r.class)}${r.saturated?' ≥':''}</span></td><td>${r.region?'AR '+r.region:'Unassigned'}</td><td>${clock(r.start)} / ${clock(r.end)}</td><td>${escape(r.satellite)}</td><td><button data-open-day="${escape(r.time.slice(0,10))}">Open day →</button></td></tr>`).join('')):'<p class="empty">No matching catalog records in the available years. Try a wider date range or a lower flare threshold.</p>';
    $('more-results').hidden=state.limit>=state.search.length;
  }
  $('day').max=today;$('search-start').max=today;$('search-end').max=today;
  $('day-form').addEventListener('submit',e=>{e.preventDefault();loadDay($('day').value);});
  $('previous').addEventListener('click',()=>loadDay(shift(state.date,-1)));$('next').addEventListener('click',()=>loadDay(shift(state.date,1)));$('yesterday').addEventListener('click',()=>loadDay(shift(today,-1)));
  document.querySelectorAll('[data-day]').forEach(button=>button.addEventListener('click',()=>loadDay(button.dataset.day)));
  $('event-type').addEventListener('change',()=>renderTimeline());$('event-region').addEventListener('change',()=>renderTimeline());
  $('search-form').addEventListener('submit',e=>{e.preventDefault();searchArchive();});$('more-results').addEventListener('click',()=>{state.limit+=50;renderSearch();});
  $('region-table').addEventListener('click',e=>{const button=e.target.closest('[data-region]');if(!button)return;$('search-region').value=button.dataset.region;$('search-start').value=shift(state.date,-14);$('search-end').value=shift(state.date,14)>today?today:shift(state.date,14);$('search-class').value='all';$('catalog').scrollIntoView();searchArchive();});
  $('search-results').addEventListener('click',e=>{const button=e.target.closest('[data-open-day]');if(button){loadDay(button.dataset.openDay);$('main').scrollIntoView();}});
  $('source-grid').addEventListener('click',e=>{const button=e.target.closest('[data-retry]');if(button){button.disabled=true;button.textContent='Retrying…';loadSource(button.dataset.retry,state.revision,state.controller.signal);}});
  $('reset-zoom').addEventListener('click',()=>charts.values().next().value?.dispatchAction({type:'dataZoom',start:0,end:100}));
  $('share').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(location.origin+location.pathname+'?date='+state.date);toast('Day link copied.');}catch{$('notice').textContent='Copy the date-specific link from your browser’s address bar.';}});
  $('export').addEventListener('click',()=>{
    const payload={date:state.date,time_zone:'UTC',interval:'00:00 inclusive to next day 00:00 exclusive',units:{xray:'W/m²',kp:'dimensionless',dst:'nT',bt:'nT',bz:'nT GSM',speed:'km/s',density:'protons/cm³',protons:'>10 MeV, particles/(cm² s sr)',f107:'sfu',sunspots:'count'},sources:state.sources};
    const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'})),link=document.createElement('a');link.href=url;link.download=`wtus-space-weather-${state.date}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  let resizeTimer;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{const zoom=charts.values().next().value?.getOption().dataZoom?.[0];for(const [id,chart] of [...charts]){const {data,series,settings}=chart.__archive;draw(id,data,series,settings);}if(zoom)charts.values().next().value?.dispatchAction({type:'dataZoom',start:zoom.start,end:zoom.end});},120);});
  window.addEventListener('popstate',()=>{const day=new URLSearchParams(location.search).get('date')||'2024-05-10';if(day!==state.date)loadDay(day,{historyMode:'none'});});
  const requested=new URLSearchParams(location.search).get('date');
  const initial=validDay(requested)?requested:'2024-05-10';
  const searchDay=initial>='1995-01-01'?initial:'1995-01-01', searchDate=dateOf(searchDay);
  $('search-start').value=searchDay.slice(0,7)+'-01';
  const monthEnd=new Date(Date.UTC(searchDate.getUTCFullYear(),searchDate.getUTCMonth()+1,0)).toISOString().slice(0,10);
  $('search-end').value=monthEnd>today?today:monthEnd;
  loadDay(initial,{historyMode:'replace'});
  if(requested&&!validDay(requested))$('notice').textContent='The linked date is invalid. Showing the May 2024 storm; choose another date above.';
})();
