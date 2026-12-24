// Real Edge headless UI smoke test using CDP; no browser downloads or human signatures.
import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {pathToFileURL} from 'node:url';
const root=path.resolve('datasets/v4_final_review_20261214');
const output=path.join(root,'verification');fs.mkdirSync(output,{recursive:true});
const profile=path.join(output,'edge-smoke-profile');fs.mkdirSync(profile,{recursive:true});
const activePort=path.join(profile,'DevToolsActivePort');
if(fs.existsSync(activePort))fs.unlinkSync(activePort); // Only our known, single stale QA port file.
const edge='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const browser=spawn(edge,['--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check',
  '--disable-background-networking','--disable-component-update','--disable-sync','--disable-extensions',
  '--remote-debugging-port=0',`--user-data-dir=${profile}`,'about:blank'],{windowsHide:true,
    env:{...process.env,TMP:profile,TEMP:profile},stdio:['ignore','ignore','pipe']});
let browserLog='';browser.stderr.on('data',data=>{browserLog=(browserLog+String(data)).slice(-4000);});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
let socket;const pending=new Map();let counter=1;const errors=[];
try {
  let port=null;
  for(let i=0;i<80;i++) {
    const file=path.join(profile,'DevToolsActivePort');
    if(fs.existsSync(file)){port=Number(fs.readFileSync(file,'utf8').split('\n')[0]);break;}
    await sleep(250);
  }
  if(!port)throw new Error('Headless Edge did not expose its CDP port. Exit='+browser.exitCode+' '+browserLog);
  const pages=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page=pages.find(p=>p.type==='page');socket=new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
  socket.addEventListener('message',event=>{
    const message=JSON.parse(String(event.data));
    if(message.id&&pending.has(message.id)){
      const {resolve,reject,timer}=pending.get(message.id);clearTimeout(timer);pending.delete(message.id);
      if(message.error)reject(new Error(message.error.message));else resolve(message.result);
    }
    if(message.method==='Runtime.exceptionThrown')errors.push(message.params.exceptionDetails.text+' '+JSON.stringify(message.params.exceptionDetails.exception?.description));
  });
  const cdp=(method,params={})=>new Promise((resolve,reject)=>{
    const id=counter++,timer=setTimeout(()=>{pending.delete(id);reject(new Error('CDP timeout '+method));},20000);
    pending.set(id,{resolve,reject,timer});socket.send(JSON.stringify({id,method,params}));
  });
  const evaluate=async expression=>{
    const r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
    if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value;
  };
  await cdp('Runtime.enable');await cdp('Page.enable');
  await cdp('Emulation.setDeviceMetricsOverride',{width:1500,height:1080,deviceScaleFactor:1,mobile:false});
  await cdp('Page.navigate',{url:pathToFileURL(path.join(root,'index.html')).href});
  let ready=false;
  for(let i=0;i<80;i++){if(await evaluate("Boolean(globalThis.SafeVisionWorkbench && document.getElementById('queueGallery').children.length)")){ready=true;break;}await sleep(250);}
  if(!ready)throw new Error('Workbench did not render. '+errors.join('\n'));
  await sleep(900);
  const initial=await evaluate(`(()=>{const W=globalThis.SafeVisionWorkbench;return {items:W.dataset.items.length,
    title:document.getElementById('imageTitle').textContent,meta:document.getElementById('imageMetadata').textContent,
    cards:document.getElementById('queueGallery').children.length,sourceGroups:document.getElementById('sourceGroup').options.length,
    role:document.getElementById('roleFilter').value,humanSignatures:W.dataset.items.filter(i=>i.annotator||i.reviewer).length,
    originalLoaded:document.getElementById('originalImage').getAttribute('href'),message:document.getElementById('message').textContent};})()`);
  if(initial.items!==1606||initial.role!=='test'||initial.cards!==8||initial.humanSignatures!==0||initial.sourceGroups!==8)throw new Error('Initial state mismatch: '+JSON.stringify(initial));
  const rejected=await evaluate(`(()=>{document.getElementById('batchSubmit').click();return {message:document.getElementById('message').textContent,signatures:SafeVisionWorkbench.dataset.items.filter(i=>i.annotator||i.reviewer).length};})()`);
  if(rejected.signatures!==0||!rejected.message.includes('Cochez'))throw new Error('Unattested batch was not refused.');
  const held=await evaluate(`(()=>{const r=document.getElementById('roleFilter');r.value='held';r.dispatchEvent(new Event('change'));return document.getElementById('queuePage').textContent;})()`);
  if(!held.startsWith('590 images'))throw new Error('Held filter mismatch: '+held);
  const test=await evaluate(`(()=>{const r=document.getElementById('roleFilter');r.value='test';r.dispatchEvent(new Event('change'));const f=document.getElementById('issueFilter');f.value='ignore';f.dispatchEvent(new Event('change'));return document.getElementById('queuePage').textContent;})()`);
  if(!test.startsWith('11 images'))throw new Error('Ambiguity filter mismatch: '+test);
  await evaluate(`document.getElementById('queueGallery').querySelector('button').click()`);
  await sleep(500);
  const coordinates=await evaluate(`(()=>{const i=SafeVisionWorkbench.dataset.items[SafeVisionWorkbench.index];return {width:i.width,height:i.height,viewBox:document.getElementById('canvas').getAttribute('viewBox'),boxes:i.objects.length};})()`);
  if(coordinates.viewBox!==`0 0 ${coordinates.width} ${coordinates.height}`)throw new Error('Native coordinates mismatch.');
  await evaluate(`document.getElementById('issueFilter').value='all';document.getElementById('issueFilter').dispatchEvent(new Event('change'));window.scrollTo(0,0)`);
  await sleep(200);
  const screenshot=await cdp('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
  fs.writeFileSync(path.join(output,'workbench-smoke.png'),Buffer.from(screenshot.data,'base64'));
  if(errors.length)throw new Error('Browser JS errors: '+errors.join('\n'));
  const summary={real_browser:'Microsoft Edge headless CDP',passed:true,initial,empty_batch_refused:rejected,
    held_filter:held,ambiguous_test_filter:test,native_coordinates:coordinates,javascript_errors:errors,
    signatures_generated:0,training_performed:false};
  fs.writeFileSync(path.join(output,'browser-smoke.json'),JSON.stringify(summary,null,2)+'\n');
  console.log(JSON.stringify(summary,null,2));
  await cdp('Browser.close').catch(()=>{});
} catch(e) {
  fs.writeFileSync(path.join(output,'browser-smoke-failure.json'),JSON.stringify({passed:false,error:e.message,errors},null,2)+'\n');
  console.error(e.stack);process.exitCode=1;
} finally {
  if(socket)socket.close();
  // Only the headless child launched above is eligible for termination.
  if(browser.exitCode===null)browser.kill();
}
