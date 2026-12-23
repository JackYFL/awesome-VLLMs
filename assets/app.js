(() => {
'use strict';
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const paths = {
  star:'<path fill="currentColor" stroke="currentColor" stroke-width="1.4" d="m12 2.3 3 6.2 6.9 1-5 4.9 1.2 6.8-6.1-3.3-6.1 3.3 1.2-6.8-5-4.9 6.9-1Z"/>',
  compass:'<circle cx="12" cy="12" r="9.2"/><path d="m16 8-2.6 5.4L8 16l2.6-5.4Z"/>',
  tree:'<rect x="9" y="2.5" width="6" height="5" rx="1"/><rect x="2" y="16" width="6" height="5" rx="1"/><rect x="16" y="16" width="6" height="5" rx="1"/><path d="M12 8v4m-7 4v-4h14v4"/>',
  bookmark:'<path d="M6.5 3.2h11A1.5 1.5 0 0 1 19 4.7V21l-7-4.7L5 21V4.7a1.5 1.5 0 0 1 1.5-1.5Z"/>',
  page:'<path d="M13.5 2.6H6A1.5 1.5 0 0 0 4.5 4v16A1.5 1.5 0 0 0 6 21.4h12a1.5 1.5 0 0 0 1.5-1.4V8.6Zm0 0v6h6M8.5 13h7m-7 4h5"/>',
  book:'<path d="M12 6Q6 3 2 5v14q4-2 10 1 6-3 10-1V5q-5-2-10 1v14"/>',
  github:'<path fill="currentColor" stroke="none" d="M12 .7a11.6 11.6 0 0 0-3.67 22.6c.58.1.8-.25.8-.56v-2.2c-3.24.7-3.92-1.37-3.92-1.37-.53-1.35-1.29-1.71-1.29-1.71-1.05-.72.08-.71.08-.71 1.17.08 1.79 1.2 1.79 1.2 1.04 1.8 2.73 1.28 3.39.98.11-.76.41-1.28.74-1.57-2.59-.29-5.31-1.29-5.31-5.75 0-1.27.45-2.31 1.19-3.13-.12-.29-.52-1.48.12-3.09 0 0 .98-.31 3.2 1.19a11.1 11.1 0 0 1 5.82 0c2.22-1.5 3.2-1.19 3.2-1.19.64 1.61.24 2.8.12 3.09a4.5 4.5 0 0 1 1.2 3.13c0 4.47-2.74 5.45-5.34 5.74.42.37.8 1.07.8 2.15v3.25c0 .31.21.67.81.55A11.6 11.6 0 0 0 12 .7Z"/>',
  sliders:'<path d="M3 6h4m4 0h10M3 12h11m4 0h3M3 18h3m4 0h11"/><circle cx="9" cy="6" r="2"/><circle cx="16" cy="12" r="2"/><circle cx="8" cy="18" r="2"/>',
  search:'<circle cx="10.5" cy="10.5" r="7.3"/><path d="m16 16 5 5"/>',
  x:'<path d="m6 6 12 12M18 6 6 18"/>',
  sort:'<path d="M3 6h18M3 12h13M3 18h8"/>',
  down:'<path d="m6 9 6 6 6-6"/>',
  list:'<path d="M8 5h13M8 12h13M8 19h13M3 5h.5M3 12h.5M3 19h.5" stroke-width="2.2"/>',
  grid:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  download:'<path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>',
  eye:'<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>',
  spark:'<path d="m10 5 1.85 6.15L18 13l-6.15 1.85L10 21l-1.85-6.15L2 13l6.15-1.85ZM18 2v6m-3-3h6m-1 12v4m-2-2h4"/>',
  pointer:'<path d="m8 8 13 5-5.5 2.5L13 21ZM3 3l2 2m5-3v2M2 10h2m12-7-2 2M3 16l2-2"/>',
  calendar:'<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M7 3v4m10-4v4M3 10h18m-13 5h1m5 0h1"/>',
  layers:'<path d="m2.5 7 9.5-5 9.5 5-9.5 5ZM3 12l9 5 9-5M3 17l9 5 9-5"/>',
  globe:'<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
  link:'<path d="M10 13a5 5 0 0 0 7 .4l3-3A5 5 0 0 0 13 3.3l-1.7 1.8M14 11a5 5 0 0 0-7-.4l-3 3a5 5 0 0 0 7 7.1l1.7-1.8"/>',
  prev:'<path d="m15 6-6 6 6 6"/>',next:'<path d="m9 6 6 6-6 6"/>',
  check:'<path d="m4 12 5 5L20 6"/>'
};
function icon(key){return `<svg aria-hidden="true" viewBox="0 0 24 24" class="icon i-${key}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${paths[key]}</svg>`}
$$('[data-icon]').forEach(el=>el.outerHTML=icon(el.dataset.icon));
const esc = s => String(s).replace(/[<>&"']/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[c]));
const normalize = s => s.normalize('NFKD').replace(/[\u0300-\u036f]/g,'').toLowerCase().replace(/[^a-z0-9\u4e00-\u9fffπ]+/g,'');
const objectives = ['Visual understanding','Visual generation','Interaction & tool use'];
const styles = ['understand','generate','interact'];
const symbols = ['eye','spark','pointer'];
const labels = {objective:'Task objective',task:'Task',topic:'Research topic',domain:'Domain',type:'Entry type',year:'Year',composition:'Composition',inputs:'Input',outputs:'Output',role:'Workflow role',protocol:'Interaction protocol',evidence:'Evidence regime',resource:'Resources'};
const keys=Object.keys(labels);
const primaryFilters=['objective','task','topic','type','year'];
const moreFilters=keys.filter(k=>!primaryFilters.includes(k));
const previewLimit=6;
const task3D='3D generation & editing';
const generationTasks=['Image generation','Editing, synthesis & stories',task3D,'Video generation & editing'];
const topics3D=['3D shapes & meshes','3D scenes & layouts','Parametric CAD','3D editing','Simulation-ready 3D','3D evaluation'];
// Normalize subdirectory links to the parent repository. Stars are repo-wide.
function githubKey(url) {
  const match = url?.match(/^https:\/\/github\.com\/([a-z0-9_.-]+\/[a-z0-9_.-]+)(?:[/?#]|$)/i);
  return match?.[1].toLowerCase().replace(/\.git$/, '');
}
const starSnapshot = window.STARS || {};
const additions = [...window.ADDITIONS, ...(window.DAILY || [])];
const records = [...window.CATALOG,...additions].map(d => {
  const item = {...d, year:[d.date.slice(0,4)],resource:[d.code&&'Code available',d.project&&'Project page'].filter(Boolean)};
  item.repoLink = [d.code, d.url, d.project].find(url => githubKey(url));
  const stat = starSnapshot[githubKey(item.repoLink)];
  if (Number.isInteger(stat?.stars)) {
    item.githubStars = stat.stars;
    item.starsAsOf = stat.date;
    item.githubRepo = stat.repo;
  }
  item.search = normalize([d.name,d.title,d.id,d.venue,...(d.authors||[]),...(d.aliases||[]),...keys.flatMap(k=>item[k]||[])].join(' '));
  return item;
});
const byId=new Map(records.map(d=>[d.id,d]));
const facets={};
for(const k of keys){
  const freq=new Map();
  for(const d of records) for(const v of d[k]||[])freq.set(v,(freq.get(v)||0)+1);
  facets[k]=[...freq.keys()].sort((a,b)=>freq.get(b)-freq.get(a)||a.localeCompare(b));
}
facets.objective=objectives;
facets.year.sort().reverse();
facets.type=['Model','System','Benchmark','Dataset','Survey','Study','Resource'];
const shortSearch=matchMedia('(max-width: 420px)');
function fitSearch(){ $('#search').placeholder=shortSearch.matches?'Search papers, authors, or tags…':'Search papers, authors, models, or tags…'; }
fitSearch();
shortSearch.addEventListener('change', fitSearch);
const storage = {
  read(k) {try{return localStorage.getItem('vllms-'+k)}catch{return null}},
  write(k,v) {try{localStorage.setItem('vllms-'+k,v);return true}catch{return false}}
};
function readSaved(){
  try{return new Set(JSON.parse(storage.read('saved')||'[]').filter(id=>byId.has(id)))}catch{return new Set()}
}
let saved=readSaved(),layout=storage.read('mode')==='grid'?'grid':'list';
let requireAll=false;
let view='all', page=1,filters={},shown=[],q='',sort='new',currentPaper='',lastFocused=null;
const pageSize=20, search=$('#search'), modal=$('#modal');
const fmtDate=s=>s.length===4?s:new Intl.DateTimeFormat('en-US',{year:'numeric',month:'short',day:s.length===10?'numeric':undefined,timeZone:'UTC'}).format(new Date(s));
const describe=d=>d.name||d.title;
function starBadge(stat) {
  if (!Number.isInteger(stat?.stars)) return '';
  const number = stat.stars.toLocaleString('en-US');
  const label = `${stat.repo} · ${number} GitHub stars · ${stat.date}`;
  return `<span class="stars" title="${esc(label)}" aria-label="${esc(label)}">${icon('star')}${number}</span>`;
}
const homeRepo = $('.external .github');
const homeStat = starSnapshot[githubKey(homeRepo.href)];
if (homeStat) {
  homeRepo.insertAdjacentHTML('beforeend', starBadge(homeStat));
  homeRepo.setAttribute('aria-label', `Awesome VLLMs on GitHub, ${homeStat.stars} stars`);
  homeRepo.title = `${homeStat.repo} · ${homeStat.stars} stars · ${homeStat.date}`;
}
function sourceLinks(d) {
  const isRepo = githubKey(d.url) && !d.url.endsWith('.pdf');
  const post = d.venue === 'Blog' || d.url.includes('notion.site') || d.url.includes('/blog/');
  const resources = [
    [d.url, isRepo ? 'Repository' : post ? 'Post' : 'Paper', isRepo ? 'github' : 'page'],
    [d.code, 'Code', 'github'],
    [d.project, 'Project', 'globe']
  ];
  return resources.filter(([url]) => url).map(([url, text, symbol]) => {
    const badge = url === d.repoLink ? starBadge(starSnapshot[githubKey(url)]) : '';
    return `<a href="${esc(url)}" target="_blank" rel="noopener">${icon(symbol)}${text}${badge}</a>`;
  }).join('');
}
const selected=(k,v)=>!!filters[k]?.includes(v);
const latestBatch=Math.max(1,...additions.map(d=>d.batch||1));
const latest=$('#latest');
function inCollection(d,v){
  if(v==='saved')return saved.has(d.id);
  if(v==='added')return !d.rows&&(!latest.checked||(d.batch||1)===latestBatch);
  if(v==='multi')return (d.objective||[]).length>1;
  return true;
}
function loadState(){
  const params=new URLSearchParams(location.search);
  view=['saved','added','multi'].includes(params.get('view'))?params.get('view'):'all';
  latest.checked=view==='added'&&params.get('latest')==='1';
  sort=['az','za','old','stars'].includes(params.get('sort'))?params.get('sort'):'new';
  q=params.get('q')||'';
  page=Math.max(1,parseInt(params.get('page'),10)||1);
  filters={};
  for(const k of keys){
    const valid=facets[k].filter(v=>params.getAll(k).includes(v));
    if(valid.length)filters[k]=valid;
  }
  requireAll=params.get('match')==='all'&&filters.objective?.length>1;
  search.value=q;
  $('#sort').value=sort;
  currentPaper=byId.has(params.get('paper'))?params.get('paper'):'';
}
function saveState(){
  const url=new URL(location.href);
  url.search='';url.hash='';
  const p=url.searchParams;
  if(view!=='all')p.set('view',view);
  if(view==='added'&&latest.checked)p.set('latest','1');
  if(requireAll)p.set('match','all');
  if(q.trim())p.set('q',q);
  if(sort!=='new')p.set('sort',sort);
  for(const k of keys)for(const v of filters[k]||[])p.append(k,v);
  if(page>1)p.set('page',page);
  if(currentPaper)p.set('paper',currentPaper);
  try {history.replaceState(null,'',url)}catch{} // Some browsers restrict file: history changes.
}
function filterButton(k,v,cls='pill'){
  const i=objectives.indexOf(v);
  return `<button class="${cls} ${styles[i]||''}" data-key="${k}" data-value="${esc(v)}" title="Filter by ${esc(v)}">${i<0?'':icon(symbols[i])}${esc(v)}</button>`;
}
function filterGroup(k){
  const title=k==='objective'?'Objective':labels[k];
  const list=facets[k].map(v=>{
    const s=objectives.indexOf(v);
    return `<label class="check ${styles[s]||''}"><input type="checkbox" data-key="${k}" value="${esc(v)}">${s>=0?icon(symbols[s]):''}<span>${esc(v)}</span><small></small></label>`;
  }).join('');
  const long=facets[k].length>10;
  const find=long?`<label class="find-option">${icon('search')}<input type="search" autocomplete="off" aria-label="Find a filter in ${title}" placeholder="Find an option…"></label>`:'';
  const expand=long?`<button class="expand-options" aria-expanded="false" aria-controls="choices-${k}"></button><small class="no-options" role="status" hidden></small>`:'';
  const match=k==='objective'?'<label class="check match" hidden><input id="match" type="checkbox"><span>Match all selected objectives</span></label>':'';
  return `<details data-axis="${k}" ${k==='objective'?'open':''}>
    <summary>${title}<span></span>${icon('down')}</summary>
    <div class="choices" id="choices-${k}">${find}${list}${match}${expand}</div>
  </details>`;
}
function setupFilters(){
  $('#facets').innerHTML=primaryFilters.map(filterGroup).join('')+
    `<details id="more-filters"><summary>More filters<span></span>${icon('down')}</summary>${moreFilters.map(filterGroup).join('')}</details>`;
}
// Searching a long list only narrows its options, never the paper results.
function showOptions(group){
  const field=group.querySelector('input[type=search]');
  if(!field)return;
  const term=normalize(field.value);
  const expand=group.querySelector('.expand-options');
  const expanded=expand.getAttribute('aria-expanded')==='true';
  let matches=0,extra=0;
  for(const box of group.querySelectorAll('input[data-key]')){
    const match=!box.disabled&&normalize(box.value).includes(term);
    if(match)matches++;
    const overflow=match&&!term&&!box.checked&&matches>previewLimit;
    if(overflow)extra++;
    box.parentElement.hidden=!match||(!expanded&&overflow);
  }
  expand.hidden=!extra;
  expand.textContent=expanded?'Show fewer':`Show all ${matches}`;
  const empty=group.querySelector('.no-options');
  empty.textContent=term?'No matching options':'No available options';
  empty.hidden=matches>0;
}
function resetOptions(group){
  const field=group.querySelector('input[type=search]');
  if(!field)return;
  field.value='';
  group.querySelector('.expand-options').setAttribute('aria-expanded','false');
  showOptions(group);
}
function updateFacets(counts){
  $('#match').parentElement.hidden=!(filters.objective?.length>1);
  $('#match').checked=requireAll;
  $('#more-filters > summary span').textContent=moreFilters.reduce((n,k)=>n+(filters[k]?.length||0),0)||'';
  for(const k of keys){
    const el=$('[data-axis="'+k+'"]');
    el.querySelector('summary span').textContent=filters[k]?.length||'';
    el.querySelectorAll('input[data-key]').forEach(box=>{
      const count=counts[k][box.value]||0;
      box.checked=selected(k,box.value);
      box.disabled=!count&&!box.checked;
      box.parentElement.querySelector('small').textContent=count;
    });
    showOptions(el);
  }
}
function browsing3D(){
  return filters.task?.length===1&&selected('task',task3D);
}
function showRefinements(counts){
  const bar=$('#refine');
  const three=browsing3D();
  const generation=!filters.task&&filters.objective?.length===1&&selected('objective','Visual generation');
  const search3D=!filters.task&&['3d','3dgeneration','3dediting'].includes(normalize(q));
  const axis=three?'topic':'task';
  const options=three?topics3D:search3D?[task3D]:generation?generationTasks:[];
  const buttons=options.filter(v=>counts[axis][v]||selected(axis,v)).map(v=>
    `<button data-refine="${axis}" data-value="${esc(v)}" aria-pressed="${selected(axis,v)}">${esc(v)} <span>${counts[axis][v]||0}</span></button>`);
  bar.hidden=!buttons.length;
  bar.setAttribute('aria-label',three?'3D research topics':'Generation tasks');
  bar.innerHTML=buttons.join('');
}
function bookmark(d){
  const isSaved=saved.has(d.id);
  return `<button class="icon-only save" data-save="${d.id}" aria-pressed="${isSaved}" title="${isSaved?'Remove from saved':'Save entry'}" aria-label="${isSaved?'Unsave':'Save'} ${esc(describe(d))}">${icon('bookmark')}</button>`;
}
function card(d){
  const extra=[];
  const axes=browsing3D()?['topic','task','domain']:['task','topic','domain'];
  for (const k of axes) for(const v of d[k]||[]){
    if(!extra.some(p=>p[1]===v))extra.push([k,v]);
  }
  const objs=d.objective||[];
  const pills=[...objs.map(v=>filterButton('objective',v)),...extra.slice(0,Math.max(1,3-objs.length)).map(([k,v])=>filterButton(k,v))];
  const title=(d.name && !normalize(d.title).includes(normalize(d.name)))?d.name+' · '+d.title:d.title;
  return `<article class="card" data-id="${d.id}">
    <div class="meta"><time datetime="${d.date}">${fmtDate(d.date)}</time><b></b><span>${esc(d.venue)}</span><b></b><span>${esc(d.type.join(' / '))}</span></div>
    ${bookmark(d)}
    <h3><button data-paper="${d.id}">${esc(title)}</button></h3>
    <div class="card-bottom"><div class="tags">${pills.join('')}</div><div class="links">${sourceLinks(d)}</div></div>
  </article>`
}
function render(){
  if(!(filters.objective?.length>1))requireAll=false;
  latest.parentElement.hidden=view!=='added'||latestBatch===1;
  if(view!=='added')latest.checked=false;
  const terms=q.split(/\s+/).map(normalize).filter(Boolean);
  const counts=Object.fromEntries(keys.map(k=>[k,{}]));
  const tabs={all:0,added:0,multi:0,saved:0};
  const activeKeys=Object.keys(filters);
  shown=[];
  for(const d of records){
    if(!terms.every(part=>d.search.includes(part)))continue;
    const failed=activeKeys.filter(k=>{
      const matches=v=>d[k]?.includes(v);
      return !(k==='objective'&&requireAll?filters[k].every(matches):filters[k].some(matches));
    });
    if(!failed.length){
      for(const v of Object.keys(tabs))if(inCollection(d,v))tabs[v]++;
      if(inCollection(d,view))shown.push(d);
    }
    if(!inCollection(d,view)||failed.length>1)continue;
    for(const k of failed.length?failed:keys){
      if(k==='objective'&&requireAll&&failed.length)continue;
      for(const v of d[k]||[])counts[k][v]=(counts[k][v]||0)+1;
    }
  }
  shown.sort((a,b)=>{
    if(sort==='stars'){
      const delta=(b.githubStars??-1)-(a.githubStars??-1);
      if(delta)return delta;
    }
    const t=a.title.localeCompare(b.title,'en',{sensitivity:'base'});
    const date=a.date.localeCompare(b.date);
    return sort==='az'?t:sort==='za'?-t:(sort==='old'?date:-date)||t;
  });
  const total=shown.length, max=Math.ceil(total/pageSize);
  page=Math.max(1,Math.min(max,page));
  const start=(page-1)*pageSize;
  $('#saved-count').textContent=saved.size;
  $('#clear').hidden=!q;
  $('kbd').hidden=!!q;
  $('nav [data-view=all]').setAttribute('aria-current',view==='saved'?'false':'page');
  $('nav [data-view=saved]').setAttribute('aria-current',view==='saved'?'page':'false');
  $('#collections').innerHTML=(view==='saved'?['saved']:['all','added','multi']).map(v=>`<button data-view="${v}" aria-pressed="${v===view}">${{all:'All entries',added:'New additions',multi:'Multi-objective',saved:'Saved entries'}[v]} <span>${tabs[v]}</span></button>`).join('');
  const chips=activeKeys.flatMap(k=>filters[k].map(v=>`<button data-remove="${k}" data-value="${esc(v)}" aria-label="Remove ${labels[k]} ${esc(v)}">${['inputs','outputs'].includes(k)?labels[k]+' · ':''}${esc(v)}${icon('x')}</button>`));
  $('#chips').innerHTML=chips.join('')+(chips.length?'<button class="reset" data-reset>Clear all</button>':'');
  $('#filter-count').textContent=chips.length||'';
  $('#apply').textContent='Show '+total+(total===1?' entry':' entries');
  $('[data-reset]').disabled=!chips.length&&!q;
  $('#export').disabled=!total;
  $('#status').textContent=total+' matches, page '+page;
  $('#results').className=layout;
  $('#results').innerHTML=shown.slice(start,start+pageSize).map(card).join('')||emptyState();
  $$('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.mode===layout));
  $('#pages').innerHTML=max>1?pagination(max,start,total):'';
  updateFacets(counts);
  showRefinements(counts);
  saveState();
}
function pagination(max,start,total){
  let pages='';
  for(let i=1;i<=max;i++){
    if(i===1||i===max||Math.abs(page-i)<=1)pages+=`<button data-page="${i}" aria-current="${i===page?'page':'false'}">${i}</button>`;
    else if(i===page-2||i===page+2)pages+='<span>…</span>';
  }
  return `<span>${start+1}–${Math.min(total,start+pageSize)} of ${total}</span><div><button data-page="${page-1}" aria-label="Previous page" ${page===1?'disabled':''}>${icon('prev')}</button>${pages}<button data-page="${page+1}" aria-label="Next page" ${page===max?'disabled':''}>${icon('next')}</button></div>`;
}
function emptyState(){
  const blank=view==='saved'&&!saved.size;
  return `<div class="empty">${icon(blank?'bookmark':'search')}<h3>${blank?'Your reading list is empty':'No matching entries'}</h3><p>${blank?'Use the bookmark on any entry to save it in this browser.':'Try a different search or remove a filter.'}</p><button ${blank||(!q&&!Object.keys(filters).length)?'data-view="all">Explore the library':'data-reset>Clear filters'}</button></div>`;
}
let toastTimer;
function notify(text){
  clearTimeout(toastTimer);$('#toast').textContent=text; $('#toast').hidden=false;
  toastTimer=setTimeout(()=>$('#toast').hidden=true,2200);
}
function openDialog(title,html){
  if(!modal.open)lastFocused=document.activeElement;
  modal.querySelector('.modal-body').innerHTML=`<button class="icon-only close" aria-label="Close" data-close>${icon('x')}</button><h2 id="modal-title">${esc(title)}</h2>${html}`;
  if(!modal.open)modal.showModal();
  modal.scrollTop=0;
  modal.querySelector('.close').focus({preventScroll:true});
}
function openPaper(d){
  currentPaper=d.id; saveState();
  const rows=keys.filter(k=>!['resource','year'].includes(k)&&d[k]?.length).map(k=>`<dt>${labels[k]}</dt><dd>${d[k].map(v=>filterButton(k,v)).join('')}</dd>`).join('');
  const provenance=d.digest
    ? `Reviewed addition · <a href="https://github.com/JackYFL/gpt_paper_assistant/blob/${esc(d.digest)}/out/output.json" target="_blank" rel="noopener">Source digest</a>`
    : d.rows?'Original directory · '+d.rows.map(n=>`<a href="https://github.com/JackYFL/awesome-VLLMs/blob/2836f30f9d6959cf84eea166f27ff6ee880f8dee/README.md#L${n}" target="_blank" rel="noopener">row ${n}</a>`).join(', '):'New addition · Selected for this edition';
  const authors=d.authors?.map(esc)||[];
  openDialog(d.title,`<div class="byline">${esc(d.name||'')} ${d.name?'· ':''}${esc(d.venue)} · ${fmtDate(d.date)}</div>
    ${authors.length?'<div class="authors">'+authors.slice(0,8).join(', ')+(authors.length>8?'<details><summary>Show '+(authors.length-8)+' more authors</summary>'+authors.slice(8).join(', ')+'</details>':'')+'</div>':''}
    <div class="actions"><div class="links">${sourceLinks(d)}</div>${bookmark(d)}<button data-copy class="icon-only" title="Copy entry link" aria-label="Copy entry link">${icon('link')}</button></div>
    ${d.githubRepo?`<p class="repo-note">${esc(d.githubRepo)} · ${d.githubStars.toLocaleString('en-US')} repository stars on ${fmtDate(d.starsAsOf)}</p>`:''}
    ${d.note?`<div class="note"><h3>Why it matters</h3>${esc(d.note)}</div>`:''}
    <dl>${rows}</dl><div class="fine">${provenance}</div>`);
}
function taxonomy(){
  const groups=[
    ['General images',['General ability','Grounding (REC)','Segmentation (RES)','OCR & documents','Retrieval','Interface understanding']],
    ['Specialized domains',['Remote sensing','Medical imaging','Affective behavior','Science & math','Financial analysis','Face perception','Anomaly detection']],
    ['Video',['Video understanding','Video conversation','Egocentric understanding','Temporal grounding']],
    ['Images, 3D and video',generationTasks],
    ['Autonomous driving',['Driving perception','Tracking & prediction','Driving planning']],
    ['Embodied AI',['Embodied perception','Manipulation','Navigation','Embodied planning','Game agents']],
    ['Automated tool management',['Control interface','Adaptation & feedback','GUI agents']]
  ];
  let body='<p>Choose a task to explore its papers. Each entry can cover several tasks and objectives.</p>';
  for(const [j,[name,values]] of groups.entries()){
    if([0,3,4].includes(j))body+='<h3 class="tax-head">'+filterButton('objective',objectives[j===0?0:j===3?1:2])+'</h3>';
    body+=' <h4>'+name+'</h4><div class="tags">'+values.map(v=>filterButton('task',v)).join('')+'</div>';
  }
  body+='<h3 class="tax-head">Cross-cutting topics</h3><div class="tags">'+facets.topic.map(v=>filterButton('topic',v)).join('')+'</div>';
  openDialog('Research taxonomy',body+'<p class="fine">The survey also describes composition, inputs and outputs, domain, workflow role, interaction protocol, evidence regime and entry type. Explore these dimensions in Filters.</p>');
}
function about(){
  openDialog('About this collection',`<p>This library accompanies the <a href="https://arxiv.org/abs/2501.02765" target="_blank" rel="noopener">Visual Large Language Models for General-Purpose and Specialized Applications</a>. It combines ${CATALOG.length} entries from the original directory with ${additions.length} selected additions.</p>
    <h3>How to read the labels</h3><p>Each entry appears once. A single system can understand a scene, predict future frames and act. Tag counts overlap. Different filters must all match. Within a filter, any selected value matches by default. Select two or more objectives to enable the option to require all of them.</p>
    <p>Labels describe selected settings. Imported tags include mappings from the old sections. Missing labels mean the setting has not been annotated. Studies, surveys, datasets and resources are additional library types.</p>
    <h3>Dates and sources</h3><p>Dates refer to the first arXiv submission when available. The venue can be a later publication. For other entries we use available publication or directory dates. New additions include both recent work and earlier reference points. Daily ArXiv candidates enter this library after review. Their details link to the original digest.</p>
    <h3>GitHub stars</h3><p>Star counts belong to the entire linked repository, including shared codebases. Open an entry for its snapshot date. The “Most stars” sort places entries with unavailable counts last.</p>
    <h3>Your reading list</h3><p>Saved entries stay in this browser. Export a filtered collection to keep a separate CSV file.</p>`);
}
function exportCsv(){
  const headers=['name','title','authors','date','venue','url','code','githubRepo','githubStars','starsAsOf','project',...keys.filter(k=>k!=='year'&&k!=='resource'),'note','collection'];
  function cell(value){
    let s=Array.isArray(value)?value.join(' | '):String(value??'');
    if(/^[\s]*[=+@-]/.test(s))s="'"+s;
    return '"'+s.replaceAll('"','""')+'"';
  }
  const lines=[headers.join(','),...shown.map(d=>headers.map(k=>cell(k==='collection'?(d.rows?'Original directory':d.digest?'Reviewed digest':'New additions'):d[k])).join(','))];
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\uFEFF',lines.join('\r\n')],{type:'text/csv;charset=utf-8'}));
  a.download=`awesome-vllms-${view}-${shown.length}.csv`;
  a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
function reset(){
  requireAll=false;filters={};q=search.value='';page=1;
  for(const group of $$('#facets details')){
    group.open=group.dataset.axis==='objective';
    if(group.dataset.axis)resetOptions(group);
  }
  $('#filters').scrollTop=0;
}
function goTop(){
  const lib=$('#library');
  if(lib.getBoundingClientRect().top<0)lib.scrollIntoView({block:'start'});
}
function toggleFilter(k,v){
  if(selected(k,v)){
    filters[k]=filters[k].filter(x=>x!==v);
    if(!filters[k].length)delete filters[k];
  }else{
    (filters[k]??=[]).push(v);
  }
  page=1;render();
}
function drawer(open){
  document.body.classList.toggle('filtering',open);
  $('#filter-open').setAttribute('aria-expanded',String(open));
  for(const sel of ['header','.hero','.listing','footer'])$(sel).inert=open;
  if(open)$('#close-filters').focus();else $('#filter-open').focus({preventScroll:true});
}
$('#filters').addEventListener('change',e=>{
  if(e.target.id==='match'){requireAll=e.target.checked;page=1;render();return}
  if(e.target.matches('input[data-key]'))toggleFilter(e.target.dataset.key,e.target.value);
});
$('#facets').addEventListener('input',e=>{
  if(e.target.type==='search')showOptions(e.target.closest('[data-axis]'));
});
$('#facets').addEventListener('toggle',e=>{
  if(e.target.dataset.axis&&!e.target.open)resetOptions(e.target);
},true);
$('#facets').addEventListener('click',e=>{
  const button=e.target.closest('.expand-options');
  if(!button)return;
  const group=button.closest('[data-axis]');
  const expanded=button.getAttribute('aria-expanded')==='true';
  button.setAttribute('aria-expanded',String(!expanded));
  showOptions(group);
  if(expanded)group.querySelector('summary').scrollIntoView({block:'nearest'});
});
search.addEventListener('input',()=>{q=search.value;page=1;render()});
$('#sort').onchange=e=>{sort=e.target.value;page=1;render()};
latest.onchange=()=>{page=1;render()};
$('#clear').onclick=()=>{q=search.value='';page=1;render();search.focus()};
$('#export').onclick=exportCsv;
$('#taxonomy').onclick=taxonomy;
$('[data-info]').onclick=about;
$('#filter-open').onclick=()=>drawer(true);
for(const id of ['#close-filters','#apply','#scrim'])$(id).onclick=()=>{drawer(false);goTop()};
matchMedia('(max-width: 900px)').addEventListener('change',()=>{if(document.body.classList.contains('filtering'))drawer(false)});
modal.addEventListener('click',e=>{if(e.target===modal)modal.close()});
modal.addEventListener('close',()=>{
  currentPaper='';saveState();
  if(lastFocused?.isConnected)lastFocused.focus({preventScroll:true});
});
document.addEventListener('keydown',e=>{
  if(modal.open)return;
  if(e.target.closest('.find-option')&&(e.key!=='Escape'||e.target.value))return;
  if(document.body.classList.contains('filtering')){if(e.key==='Escape')drawer(false);return}
  if(e.key==='/'&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&document.activeElement!==search){
    e.preventDefault(); search.focus(); search.select();
  }
});
document.addEventListener('click',async e=>{
  const b=e.target.closest('button');
  if(!b){
    const item=e.target.closest('article');
    if(item&&!e.target.closest('a')&&!window.getSelection().toString())openPaper(byId.get(item.dataset.id));
    return;
  }
  const x=b.dataset;
  if('close' in x){modal.close();return}
  if('copy' in x){
    try{await navigator.clipboard.writeText(location.href);b.innerHTML=icon('check');setTimeout(()=>b.innerHTML=icon('link'),1600)}
    catch{window.prompt('Copy this entry link',location.href)}
    return;
  }
  if(x.paper){openPaper(byId.get(x.paper));return}
  if(x.save){
    const id=x.save;
    if(saved.has(id))saved.delete(id);else saved.add(id);
    const stored=storage.write('saved',JSON.stringify([...saved]));
    notify(stored?(saved.has(id)?'Saved to your reading list':'Removed from saved'):'Saved for this session only');
    if(modal.open)b.outerHTML=bookmark(byId.get(id));
    render();
    if(!modal.open)document.querySelector('[data-save="'+id+'"]')?.focus({preventScroll:true});
    return;
  }
  if(x.refine){
    toggleFilter(x.refine,x.value);
    const choices=$$('#refine button');
    (choices.find(el=>el.dataset.value===x.value)||choices[0]||search).focus({preventScroll:true});
    return;
  }
  if(x.key){
    if(modal.open){
      if(!currentPaper){reset();view='all'}
      modal.close();
    }
    filters[x.key]=[x.value];
    page=1;render();goTop();return;
  }
  if(x.remove){toggleFilter(x.remove,x.value);goTop();return}
  if('reset'in x){reset();render();goTop();return}
  if(x.mode){layout=x.mode;storage.write('mode',layout);render();return}
  if(x.view){
    if(b.closest('nav')||view==='saved')reset();
    view=x.view;page=1;render();goTop();return;
  }
  if(x.page){page=Number(x.page);render();goTop();$('#results').focus({preventScroll:true})}
});
window.addEventListener('storage',e=>{if(e.key==='vllms-saved'){saved=readSaved();render()}});
$('#stats').innerHTML=[
  ['book',records.length,'entries'],['layers',facets.task.length,'tasks'],
  ['github',records.filter(d=>d.code).length,'code links'],['calendar',facets.year.at(-1)+'–'+facets.year[0],'']
].map(([key,n,t])=>`<span>${icon(key)}<strong>${n}</strong>${t}</span>`).join('');
loadState();setupFilters();render();
if(currentPaper)openPaper(byId.get(currentPaper));
})();
