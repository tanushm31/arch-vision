'use strict'
const $ = id => document.getElementById(id)
const api = '/api/jobs'
const files = new Map()
function error(message) {
  $('error').textContent = message
  $('error').hidden = !message
}
function selection() {
  const size = [...files.values()].reduce((n,f)=>n+f.size,0)
  $('empty').hidden = files.size>0
  $('selection').hidden = $('clear').hidden = $('label').hidden = !files.size
  $('browse').textContent = files.size ? 'Add photos' : 'Choose photos'
  $('count').textContent = files.size+' selected · '+(size/1048576).toFixed(1)+' MB'
  $('start').disabled = files.size<3 || size>=256*1048576
  $('hint').textContent = files.size && files.size<3 ? 'Choose at least three overlapping views.' : 'Aim for 8–16 overlapping views, including corners.'
  error(size>=256*1048576 ? 'Remove some photos to stay under 256 MB.' : '')
}
function add(items) {
  let skipped = false
  for (const file of items) {
    if (!/\.(jpe?g|png|webp|heic|heif)$/i.test(file.name)) { skipped=true; continue }
    const key = JSON.stringify([file.name,file.size,file.lastModified])
    if (files.has(key)) continue
    files.set(key,file)
    const b = document.createElement('button'), img = new Image()
    b.title = 'Remove '+file.name
    b.setAttribute('aria-label',b.title)
    img.src=URL.createObjectURL(file)
    img.alt=''
    img.onload=()=>URL.revokeObjectURL(img.src)
    img.onerror=()=>{
      URL.revokeObjectURL(img.src)
      img.remove()
      b.textContent=file.name.split('.').pop().toUpperCase()
    }
    b.append(img)
    b.onclick=()=>{ files.delete(key); b.remove(); selection() }
    $('thumbs').append(b)
  }
  selection()
  if(skipped) error('Skipped unsupported files. Choose still JPEG, HEIC, PNG or WebP photos.')
}
$('browse').onclick=()=>$('files').click()
$('files').onchange=e=>{add(e.target.files); e.target.value=''}
$('clear').onclick=()=>{files.clear(); $('label').value=''; $('thumbs').replaceChildren(); selection()}
$('empty').onclick=()=>$('files').click()
$('drop').ondragover=e=>{e.preventDefault(); $('drop').classList.add('over')}
$('drop').ondragleave=()=>$('drop').classList.remove('over')
$('drop').ondrop=e=>{e.preventDefault(); $('drop').classList.remove('over'); add(e.dataTransfer.files)}
async function request(url,options) {
  const response=await fetch(url,options)
  const data=await response.json()
  if(!response.ok) throw new Error(data.error)
  return data
}
$('start').onclick=async()=>{
  const body=new FormData()
  const ordered=[...files.values()].sort((a,b)=>a.name<b.name?-1:a.name>b.name?1:0)
  for(const file of ordered) body.append('photos',file)
  $('start').disabled=true
  $('uploadPanel').inert=true
  $('start').textContent='Checking photos…'
  try {
    const job=await request(api,{method:'POST',headers:{'X-Room-Upload':'1'},body})
    // Labels are optional and browser-local. The worker receives photos only.
    const label=$('label').value.trim()
    if(label) {
      try { localStorage.setItem('room.'+job.id,label) } catch { /* Private browsing may block storage. */ }
    }
    location.hash=job.id
  } catch(e) {
    selection()
    error(e.message)
    $('start').textContent='Reconstruct room →'
  } finally {
    $('uploadPanel').inert=false
  }
}

const stages = {
  preflight:'Checking the photo set', intake:'Preparing photos', capture:'Checking coverage',
  align:'Aligning viewpoints', pixels:'Mapping photo coordinates', cameras:'Calibrating cameras',
  planes:'Finding room surfaces', semantic:'Identifying surfaces', detector:'Finding room features',
  mask:'Tracing object boundaries', evidence:'Checking visual evidence', consensus:'Comparing labels',
  outlines:'Fitting doors and windows', walls:'Estimating the floor plan', associate:'Matching features across views',
  fuse:'Combining measurements', handoff:'Checking support', construct:'Building room geometry',
  alignment:'Checking camera alignment', architecture:'Fitting shelves and ceiling',
  media:'Fitting media furniture', integrate:'Combining room features', review:'Rendering interactive views'
}
const date = new Intl.DateTimeFormat(undefined,{day:'numeric',month:'short',year:'numeric',hour:'numeric',minute:'2-digit'})
function roomName(scan) {
  try { return localStorage.getItem('room.'+scan.id) } catch { return null }
}
function renderHistory(history) {
  $('recent').hidden = !history.length
  $('list').replaceChildren()
  for(const scan of history) {
    const link=document.createElement('a')
    link.href='#'+scan.id
    link.className='scan'
    link.innerHTML='<span class="cube"><svg viewBox="0 0 24 24"><path d="m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10"/></svg></span><strong></strong><span class="connections"></span><span class="verdict"></span><span class="arrow" aria-hidden="true">→</span>'
    const label=roomName(scan)
    const stamp=date.format(scan.started*1000)
    const title=link.querySelector('strong')
    title.textContent=label||stamp
    if(label) {
      const time=document.createElement('small')
      time.textContent=stamp
      title.append(time)
    }
    link.querySelector('.connections').textContent = scan.count+' photos · '+scan.connected+' aligned'
    link.querySelector('.verdict').textContent = scan.decision==='revise' ? 'Needs revision' : 'Review required'
    $('list').append(link)
  }
}
function renderLatest(scan) {
  $('latest').hidden=!scan
  $('first').hidden=!!scan
  if(!scan || $('open').hash==='#'+scan.id) return
  $('open').href='#'+scan.id
  const frame=$('cutaway')
  // Reuse the actual reviewer canvas and controls, with only the model visible in this card.
  frame.onload=()=>{
    const doc=frame.contentDocument
    if(!doc.getElementById('room'))return
    const style=doc.createElement('style')
    style.textContent=`
      html,body,main,.grid,#modelCard,figure {padding:0;margin:0;border:0;background:transparent;height:100%;display:block;overflow:hidden}
      main>:not(.grid),#sourceCard,#modelCard>:not(figure),figcaption {display:none}
      figure {height:100%;border-radius:0}
    `
    doc.head.append(style)
    $('poses').onclick=e=>{
      const view=e.target.dataset.view
      if(!view)return
      doc.querySelector('#camera [data-key="'+view+'"]').click()
      for(const b of $('poses').children)b.setAttribute('aria-pressed',String(b===e.target))
    }
  }
  frame.contentWindow.location.replace(api+'/'+scan.id+'/viewer')
}
function review(scan) {
  const url=api+'/'+scan.id+'/'
  $('home').hidden=$('homeTools').hidden=true
  $('tools').hidden=$('review').hidden=false
  // Only the parent hash represents navigation. Back should leave the entire viewer.
  $('cutaway').contentWindow.location.replace('about:blank')
  $('review').contentWindow.location.replace(url+'viewer')
  for(const key of ['geometry','report','offline']) $(key).href=url+key
  document.title='Review · '+(roomName(scan)||date.format(scan.started*1000))+' · ArchVision'
  window.scrollTo(0,0)
}
function running(scan,order) {
  $('uploadPanel').hidden=true
  $('progress').hidden=false
  const index=order.indexOf(scan.current)
  $('step').textContent=index<0?'Starting scan':'Step '+(index+1)+' of '+order.length
  $('stage').textContent=stages[scan.current]||'Preparing scan'
  $('meter').max=order.length
  $('meter').value=scan.done
  $('explanation').textContent=scan.count+' photos · '+scan.done+' stages complete. Alignment and detection can take several minutes each.'
}
function failed(message) {
  $('progress').hidden=true
  $('uploadPanel').hidden=false
  $('start').textContent='Reconstruct room →'
  selection()
  error(message)
  history.replaceState(null,'','/')
}
async function monitor(id,order) {
  if(location.hash!=='#'+id)return
  try {
    const scan=await request(api+'/'+id)
    if(location.hash!=='#'+id)return
    if(scan.status==='completed')return review(scan)
    if(scan.status==='interrupted')return failed('The local worker stopped. Select the photos again to start a fresh scan.')
    if(scan.status!=='running'){
      return failed(scan.error==='coverage' ?
        'Too few views aligned. Include more overlapping photos of corners, walls and the floor.' :
        'Scan stopped during '+(stages[scan.current]||scan.current||'startup')+'. Check the local job log for '+id+'.')
    }
    running(scan,order)
    setTimeout(()=>monitor(id,order),2000)
  } catch(e) {
    if(e instanceof TypeError) {
      $('explanation').textContent='Reconnecting to the local server…'
      setTimeout(()=>monitor(id,order),4000)
    } else failed(e.message)
  }
}
async function load() {
  const id=location.hash.slice(1)
  try {
    const {history,active,stages:order}=await request(api)
    if(location.hash.slice(1)!==id)return
    const complete=history.find(s=>s.id===id)
    if(complete)return review(complete)
    if(!$('review').hidden) return location.reload()
    renderHistory(history)
    renderLatest(history[0])
    if(!id && active) {
      running(active,order)
      window.history.replaceState(null,'','#'+active.id)
      return monitor(active.id,order)
    }
    if(id && /^try5-[0-9a-f]{12}$/.test(id)) return monitor(id,order)
    $('uploadPanel').hidden=false
    $('progress').hidden=true
  } catch(e) {
    failed('Cannot reach the local server. Check that it is running, then reload.')
  }
}
$('guide').append($('tips').cloneNode(true))
$('guide').lastChild.removeAttribute('id')
$('guideBtn').onclick=()=>$('guide').showModal()
$('close').onclick=()=>$('guide').close()
if(location.protocol==='file:') {
  // Local files can display the guide, but uploads need the loopback server.
  $('uploadPanel').hidden = $('latest').hidden = true
  $('launcher').hidden = $('first').hidden = false
  document.querySelector('.brand').href = $('launch').href
} else {
  window.addEventListener('hashchange',load)
  load()
}
