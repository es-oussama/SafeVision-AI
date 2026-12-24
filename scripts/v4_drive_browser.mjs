// Dedicated interactive Google sign-in and Drive download context, entirely on D:.
// Never reads cookies, passwords, tokens or browser history.
import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createHash,randomUUID} from 'node:crypto';
const root=path.resolve('D:/SafeVision-AI');
const profile=path.join(root,'.cache/v4-drive-browser');
const cache=path.join(root,'.cache/v4-drive-browser-cache');
const temporary=path.join(root,'.cache/tmp');
const downloads=path.join(root,'downloads/v4-colab-20261215');
const port=9337;
for(const directory of [profile,cache,temporary,downloads])fs.mkdirSync(directory,{recursive:true});
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function pages(){return await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();}
async function send(url,method,params={}){
  const socket=new WebSocket(url);
  await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
  try{return await new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>reject(new Error('CDP command timeout')),15000);
    socket.addEventListener('message',event=>{const message=JSON.parse(String(event.data));
      if(message.id===1){clearTimeout(timer);if(message.error)reject(new Error(message.error.message));else resolve(message.result);}});
    socket.send(JSON.stringify({id:1,method,params}));
  });}finally{socket.close();}
}
async function persistentClient(url,onEvent){
  const socket=new WebSocket(url),pending=new Map();let serial=1;
  await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
  socket.addEventListener('message',event=>{const m=JSON.parse(String(event.data));if(m.method&&onEvent)onEvent(m);if(m.id&&pending.has(m.id)){
    const p=pending.get(m.id);pending.delete(m.id);clearTimeout(p.timer);if(m.error)p.reject(new Error(m.error.message));else p.resolve(m.result);}});
  return {command:(method,params={})=>new Promise((resolve,reject)=>{const id=serial++;
    const timer=setTimeout(()=>{pending.delete(id);reject(new Error('Command timeout '+method));},120000);
    pending.set(id,{resolve,reject,timer});socket.send(JSON.stringify({id,method,params}));}),close:()=>socket.close()};
}
const action=process.argv[2]||'open';
if(action==='open'){
  let running=false;try{await pages();running=true;}catch{}
  if(!running){
    const preferences=path.join(profile,'Default/Preferences');fs.mkdirSync(path.dirname(preferences),{recursive:true});
    let existing={};if(fs.existsSync(preferences))existing=JSON.parse(fs.readFileSync(preferences,'utf8'));
    existing.download={...existing.download,default_directory:downloads,prompt_for_download:false,directory_upgrade:true};
    fs.writeFileSync(preferences,JSON.stringify(existing));
    const browser=spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',[
      `--user-data-dir=${profile}`,`--disk-cache-dir=${cache}`,`--remote-debugging-port=${port}`,
      '--remote-debugging-address=127.0.0.1','--no-first-run','--no-default-browser-check',
      'https://drive.google.com/drive/folders/1teuPmfVvuWDPBD-4CRBU-jjfl2OYiu1i'],
      {detached:true,windowsHide:false,stdio:'ignore',env:{...process.env,TEMP:temporary,TMP:temporary,TMPDIR:temporary}});
    browser.unref();
    for(let i=0;i<60;i++){await sleep(250);try{await pages();running=true;break;}catch{}}
    if(!running)throw new Error('Dedicated interactive browser could not start.');
  }
  const version=await(await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  await send(version.webSocketDebuggerUrl,'Browser.setDownloadBehavior',{behavior:'allow',downloadPath:downloads,eventsEnabled:true});
  const authenticated=(await pages()).some(p=>p.type==='page'&&new URL(p.url).hostname==='drive.google.com'&&p.url.includes('/folders/'));
  console.log(JSON.stringify({ready:true,profile,cache,temporary,downloads,port,interactive_sign_in_required:!authenticated}));
}else if(action==='status'){
  const output=[];
  for(const page of await pages()){
    if(page.type!=='page')continue;
    const host=new URL(page.url).hostname;
    // Return only whether the relevant Drive tab is authenticated, no credentials.
    output.push({id:page.id,host,title:page.title,drive_folder:host==='drive.google.com'&&page.url.includes('/folders/')});
  }
  console.log(JSON.stringify(output));
}else if(action==='navigate'){
  const folders=['1teuPmfVvuWDPBD-4CRBU-jjfl2OYiu1i','17QgbggC5CqouCqP0Btatk--EhUTSfBaW'];
  const index=Number(process.argv[3]||0);if(![0,1].includes(index))throw new Error('Only the two authorized folders may be opened.');
  const openPages=await pages();
  const page=openPages.find(p=>p.type==='page'&&p.url.includes('/folders/'+folders[index]))
    ||openPages.find(p=>p.type==='page'&&p.url.includes('/folders/'))
    ||openPages.find(p=>p.type==='page'&&new URL(p.url).hostname==='accounts.google.com');
  if(!page)throw new Error('Dedicated Drive tab not found.');
  await send(page.webSocketDebuggerUrl,'Page.navigate',{url:'https://drive.google.com/drive/folders/'+folders[index]});
  await send(page.webSocketDebuggerUrl,'Page.bringToFront');
  await sleep(2500);
  const current=(await pages()).find(p=>p.id===page.id);
  console.log(JSON.stringify({id:current.id,host:new URL(current.url).hostname,title:current.title,folder_index:index}));
}else if(action==='auth-state'){
  const page=(await pages()).find(p=>p.type==='page'&&new URL(p.url).hostname==='accounts.google.com');
  if(!page){console.log(JSON.stringify({google_login_page:false}));}
  else{
    const result=await send(page.webSocketDebuggerUrl,'Runtime.evaluate',{expression:`JSON.stringify({google_login_page:true,email_step:Boolean(document.querySelector('input[type=email]')),password_step:Boolean(document.querySelector('input[type=password]')),browser_security_block:/not be secure|pas sécurisé|peut ne pas être sécurisé|couldn't sign you in|impossible de vous connecter/i.test(document.body.innerText),alert_present:Boolean(document.querySelector('[role=alert]'))})`,returnByValue:true});
    console.log(result.result.value);
  }
}else if(action==='list'){
  const page=(await pages()).find(p=>p.type==='page'&&new URL(p.url).hostname==='drive.google.com'&&p.url.includes('/folders/'));
  if(!page)throw new Error('No authenticated Drive page; user sign-in is still required.');
  const result=await send(page.webSocketDebuggerUrl,'Runtime.evaluate',{
    expression:`JSON.stringify({title:document.title,items:[...new Map([...document.querySelectorAll('[data-id]')].filter(e=>/^[A-Za-z0-9_-]{20,}$/.test(e.getAttribute('data-id'))&&e.tagName!=='SCRIPT').map(e=>[e.getAttribute('data-id'),{id:e.getAttribute('data-id'),label:e.getAttribute('aria-label'),text:e.innerText?.slice(0,240)}])).values()].filter(x=>x.text)})`,returnByValue:true});
  console.log(result.result.value);
}else if(action==='download'){
  const id=process.argv[3];if(!id||!/^[A-Za-z0-9_-]{20,}$/.test(id))throw new Error('A previously observed Drive file ID is required.');
  const version=await(await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  await send(version.webSocketDebuggerUrl,'Browser.setDownloadBehavior',{behavior:'allow',downloadPath:downloads,eventsEnabled:true});
  const created=await send(version.webSocketDebuggerUrl,'Target.createTarget',{url:'https://drive.google.com/uc?export=download&id='+id});
  await sleep(2000);
  const page=(await pages()).find(p=>p.id===created.targetId);
  console.log(JSON.stringify({download_tab:created.targetId,host:page?new URL(page.url).hostname:null,title:page?.title,
    files:fs.readdirSync(downloads).map(name=>({name,bytes:fs.statSync(path.join(downloads,name)).size}))}));
}else if(action==='download-wait'){
  const id=process.argv[3];if(!id||!/^[A-Za-z0-9_-]{20,}$/.test(id))throw new Error('Observed authorized file ID required.');
  const version=await(await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  const socket=new WebSocket(version.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
  const pending=new Map();let serial=1,downloadGuid=null,filename=null,last=0;
  let finish,fail;const finished=new Promise((resolve,reject)=>{finish=resolve;fail=reject;});
  const timeout=setTimeout(()=>fail(new Error('No complete download within 240 seconds; inspect Google confirmation.')),240000);
  socket.addEventListener('message',event=>{
    const message=JSON.parse(String(event.data));
    if(message.id&&pending.has(message.id)){
      const item=pending.get(message.id);pending.delete(message.id);
      if(message.error)item.reject(new Error(message.error.message));else item.resolve(message.result);
    }
    if(message.method==='Browser.downloadWillBegin'){
      downloadGuid=message.params.guid;filename=message.params.suggestedFilename;
      console.log(JSON.stringify({event:'download_started',guid:downloadGuid,filename,destination:downloads}));
    }
    if(message.method==='Browser.downloadProgress'&&message.params.guid===downloadGuid){
      const p=message.params;
      if(p.receivedBytes-last>5_000_000||p.state!=='inProgress'){
        console.log(JSON.stringify({event:'download_progress',filename,received_bytes:p.receivedBytes,total_bytes:p.totalBytes,state:p.state}));last=p.receivedBytes;
      }
      if(p.state==='completed')finish({filename,path:path.join(downloads,filename),bytes:p.receivedBytes});
      if(p.state==='canceled')fail(new Error('Browser canceled the authorized download.'));
    }
  });
  const command=(method,params={})=>new Promise((resolve,reject)=>{
    const number=serial++;pending.set(number,{resolve,reject});socket.send(JSON.stringify({id:number,method,params}));
  });
  try{
    const folders=(await pages()).filter(p=>p.type==='page'&&p.url.includes('/folders/'));
    const context=await command('Target.getTargetInfo',{targetId:folders[0].id});
    const browserContextId=context.targetInfo.browserContextId;
    await command('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:downloads,eventsEnabled:true,...(browserContextId?{browserContextId}:{})});
    const created=await command('Target.createTarget',{url:'https://drive.google.com/uc?export=download&id='+id,...(browserContextId?{browserContextId}:{})});
    console.log(JSON.stringify({download_tab:created.targetId,waiting_for_completion:true,destination:downloads}));
    console.log(JSON.stringify({completed:await finished}));
  }finally{clearTimeout(timeout);socket.close();}
}else if(action==='stream'||action==='range-probe'||action==='stream-direct'||action==='stream-fetch'||action==='stream-intercept'){
  const rangeProbe=action==='range-probe';
  const directTransport=action==='stream-direct';
  const id=process.argv[3],filename=process.argv[4];
  if(!id||!/^[A-Za-z0-9_-]{20,}$/.test(id)||!filename||path.basename(filename)!==filename||!/[.](pt|zip|json|yaml|csv)$/.test(filename))throw new Error('Observed file ID and safe data filename required.');
  const page=(await pages()).find(p=>p.type==='page'&&p.url.includes('/folders/')&&new URL(p.url).hostname==='drive.google.com');
  if(!page)throw new Error('Authenticated authorized Drive folder required.');
  const destination=path.join(downloads,filename),temporaryFile=destination+'.streaming-'+randomUUID();
  if(fs.existsSync(destination))throw new Error('Destination already exists; verify it instead of overwriting.');
  const socket=new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
  const pending=new Map();let serial=1;
  socket.addEventListener('message',event=>{const m=JSON.parse(String(event.data));if(m.id&&pending.has(m.id)){
    const p=pending.get(m.id);pending.delete(m.id);clearTimeout(p.timer);if(m.error)p.reject(new Error(m.error.message));else p.resolve(m.result);}});
  const command=(method,params={})=>new Promise((resolve,reject)=>{const number=serial++;
    const timer=setTimeout(()=>{pending.delete(number);reject(new Error('Stream command timeout '+method));},240000);
    pending.set(number,{resolve,reject,timer});socket.send(JSON.stringify({id:number,method,params}));});
  let fd,handle;
  transfer: try{
    const frame=await command('Page.getFrameTree');
    if(rangeProbe){await command('Network.enable');await command('Network.setExtraHTTPHeaders',{headers:{Range:'bytes=0-1048575'}});}
    console.log(JSON.stringify({event:'authenticated_stream_requested',filename,destination,temporary:temporaryFile,cache_disabled:true}));
    let loaded=await command('Network.loadNetworkResource',{frameId:frame.frameTree.frame.id,
      url:'https://drive.google.com/uc?export=download&id='+id,options:{disableCache:true,includeCredentials:true}});
    let resource=loaded.resource;
    let contentType=Object.entries(resource.headers||{}).find(([key])=>key.toLowerCase()==='content-type')?.[1]||'';
    if(resource.success&&resource.httpStatusCode===200&&resource.stream&&/text\/html/i.test(contentType)){
      // Google presents a normal confirmation for files too large to scan.
      // Follow only its exact download form for this user-authorized file;
      // never follow login, CAPTCHA or a positive malware-detection page.
      let html='';const warningHandle=resource.stream;
      while(true){const part=await command('IO.read',{handle:warningHandle,size:65536});
        html+=Buffer.from(part.data,part.base64Encoded?'base64':'utf8').toString('utf8');
        if(html.length>2_000_000)throw new Error('Unexpected oversized confirmation page.');if(part.eof)break;}
      await command('IO.close',{handle:warningHandle});
      const resolved=await command('Runtime.evaluate',{expression:`(()=>{const d=new DOMParser().parseFromString(${JSON.stringify(html)},'text/html');
        const t=d.body.innerText||d.body.textContent||'';
        if(/detected a virus|virus a été détecté|fichier est infecté|captcha|recaptcha/i.test(t))throw new Error('Google requires explicit human/security intervention.');
        const f=d.querySelector('form#download-form');if(!f||f.method.toLowerCase()!=='get')throw new Error('No normal large-file confirmation form.');
        const u=new URL(f.action);if(u.protocol!=='https:'||!['drive.usercontent.google.com','drive.google.com'].includes(u.hostname))throw new Error('Untrusted form destination.');
        const ident=f.querySelector('input[name=id]');if(!ident||ident.value!==${JSON.stringify(id)})throw new Error('Confirmation file ID changed.');
        for(const e of f.querySelectorAll('input[type=hidden]'))if(e.name)u.searchParams.set(e.name,e.value);
        return u.href;})()`,returnByValue:true});
      if(resolved.exceptionDetails||!resolved.result?.value)throw new Error('Google confirmation needs manual intervention.');
      console.log(JSON.stringify({event:'normal_google_large_file_confirmation',filename}));
      if(action==='stream-intercept'){
        // Capture the normal, authenticated navigation response before it enters
        // the download manager. CDP exposes a sequential response-body stream;
        // no cross-origin fetch, credential export or whole-file buffering.
        const version=await(await fetch(`http://127.0.0.1:${port}/json/version`)).json();
        const created=await send(version.webSocketDebuggerUrl,'Target.createTarget',{url:'about:blank'});
        let downloadPage;
        for(let i=0;i<50;i++){downloadPage=(await pages()).find(p=>p.id===created.targetId);if(downloadPage?.webSocketDebuggerUrl)break;await sleep(200);}
        let resolveBody,rejectBody;
        const bodyReady=new Promise((resolve,reject)=>{resolveBody=resolve;rejectBody=reject;});
        const timer=setTimeout(()=>rejectBody(new Error('Google response headers timed out')),120000);
        let intercepted;
        const transport=await persistentClient(downloadPage.webSocketDebuggerUrl,event=>{
          if(event.method!=='Fetch.requestPaused')return;
          (async()=>{
            const p=event.params,u=new URL(p.request.url);
            if(u.protocol!=='https:'||!['google.com','googleusercontent.com'].some(d=>u.hostname===d||u.hostname.endsWith('.'+d))){
              await transport.command('Fetch.failRequest',{requestId:p.requestId,errorReason:'Aborted'});throw new Error('Unexpected non-Google download redirect');}
            const status=p.responseStatusCode,type=p.responseHeaders?.find(h=>h.name.toLowerCase()==='content-type')?.value||'';
            if(status>=300&&status<400){await transport.command('Fetch.continueRequest',{requestId:p.requestId});return;}
            if(status!==200||/text\/html/i.test(type)){
              await transport.command('Fetch.failRequest',{requestId:p.requestId,errorReason:'Aborted'});throw new Error('Google download response requires intervention: '+JSON.stringify({status,type,host:u.hostname}));}
            const stream=await transport.command('Fetch.takeResponseBodyAsStream',{requestId:p.requestId});
            intercepted=p.requestId;resolveBody({handle:stream.stream,type,length:p.responseHeaders?.find(h=>h.name.toLowerCase()==='content-length')?.value});
          })().catch(rejectBody);
        });
        try{
          await transport.command('Fetch.enable',{patterns:[{urlPattern:'*',resourceType:'Document',requestStage:'Response'}]});
          // Page.navigate waits for the paused response; do not await it first.
          const navigation=transport.command('Page.navigate',{url:resolved.result.value}).catch(()=>{});
          const body=await bodyReady;clearTimeout(timer);
          console.log(JSON.stringify({event:'sequential_browser_response',filename,type:body.type,length:body.length}));
          fd=fs.openSync(temporaryFile,'wx');const digest=createHash('sha256');let total=0,last=0;
          while(true){const part=await transport.command('IO.read',{handle:body.handle,size:1048576});
            const data=Buffer.from(part.data,part.base64Encoded?'base64':'utf8');fs.writeSync(fd,data);digest.update(data);total+=data.length;
            if(total-last>=20_000_000){console.log(JSON.stringify({event:'stream_progress',filename,bytes:total}));last=total;}if(part.eof)break;}
          await transport.command('IO.close',{handle:body.handle});
          fs.closeSync(fd);fd=null;if(body.length&&Number(body.length)!==total)throw new Error('Incomplete intercepted response stream.');
          fs.renameSync(temporaryFile,destination);
          console.log(JSON.stringify({completed:true,path:destination,bytes:total,sha256:digest.digest('hex'),browser_cookies_read:false,download_manager_used:false}));
          if(intercepted)await transport.command('Fetch.failRequest',{requestId:intercepted,errorReason:'Aborted'}).catch(()=>{});
          await navigation;
        }finally{clearTimeout(timer);transport.close();await send(version.webSocketDebuggerUrl,'Target.closeTarget',{targetId:created.targetId}).catch(()=>{});}
        break transfer;
      }
      if(action==='stream-fetch'){
        // Let the browser use its own authenticated session normally. Read its
        // response stream in bounded chunks; never inspect/export any cookies.
        const version=await(await fetch(`http://127.0.0.1:${port}/json/version`)).json();
        const created=await send(version.webSocketDebuggerUrl,'Target.createTarget',{url:'https://drive.usercontent.google.com/'});
        let streamPage;
        for(let i=0;i<50;i++){await sleep(200);streamPage=(await pages()).find(p=>p.id===created.targetId);
          if(streamPage?.url?.startsWith('https://drive.usercontent.google.com/'))break;}
        if(!streamPage?.url?.startsWith('https://drive.usercontent.google.com/'))throw new Error('Google content page did not open.');
        const reader=await persistentClient(streamPage.webSocketDebuggerUrl,event=>{
          if(event.method==='Network.loadingFailed')console.log(JSON.stringify({event:'browser_network_error',error:event.params.errorText,blocked:event.params.blockedReason,cors:event.params.corsErrorStatus?.corsError}));
          if(event.method==='Network.responseReceived')console.log(JSON.stringify({event:'browser_response',host:new URL(event.params.response.url).hostname,status:event.params.response.status}));
        });
        try{
          for(let i=0;i<50;i++){
            const ready=await reader.command('Runtime.evaluate',{expression:"location.origin==='https://drive.usercontent.google.com' && document.readyState!=='loading'",returnByValue:true});
            if(ready.result?.value)break;
            await sleep(200);
          }
          await reader.command('Network.enable');
          const init=await reader.command('Runtime.evaluate',{awaitPromise:true,returnByValue:true,expression:`(async()=>{
            if(location.origin!=='https://drive.usercontent.google.com')throw new Error('Wrong Google content origin.');
            const r=await fetch(${JSON.stringify(resolved.result.value)},{credentials:'include',cache:'no-store'});
            const type=r.headers.get('content-type')||'';if(r.status!==200||type.includes('text/html')||!r.body)return {ok:false,status:r.status,type};
            globalThis.__safevisionReader=r.body.getReader();globalThis.__safevisionDone=false;
            return {ok:true,status:r.status,type,length:r.headers.get('content-length')};})()`});
          if(init.exceptionDetails||!init.result?.value?.ok){
            const error=(init.exceptionDetails?.exception?.description||init.exceptionDetails?.text||'').split('\n')[0].replace(/https?:\/\/\S+/g,'[Google URL omitted]');
            throw new Error('Browser stream not authorized: '+JSON.stringify({response:init.result?.value||{},error}));
          }
          const details=init.result.value;console.log(JSON.stringify({event:'browser_readable_stream',filename,...details}));
          fd=fs.openSync(temporaryFile,'wx');let total=0,last=0;const digest=createHash('sha256');
          while(true){
            const r=await reader.command('Runtime.evaluate',{awaitPromise:true,returnByValue:true,expression:`(async()=>{
              const chunks=[];let size=0;while(size<1048576&&!globalThis.__safevisionDone){const p=await globalThis.__safevisionReader.read();
                if(p.done){globalThis.__safevisionDone=true;break;}chunks.push(p.value);size+=p.value.length;}
              const all=new Uint8Array(size);let offset=0;for(const c of chunks){all.set(c,offset);offset+=c.length;}
              let binary='';for(let j=0;j<all.length;j+=32768)binary+=String.fromCharCode(...all.subarray(j,j+32768));
              return {done:globalThis.__safevisionDone,data:btoa(binary),bytes:size};})()`});
            if(r.exceptionDetails||!r.result?.value)throw new Error('Browser stream interrupted.');
            const p=r.result.value,data=Buffer.from(p.data,'base64');if(data.length!==p.bytes)throw new Error('Stream chunk length mismatch.');
            fs.writeSync(fd,data);digest.update(data);total+=data.length;
            if(total-last>=20_000_000){console.log(JSON.stringify({event:'stream_progress',filename,bytes:total}));last=total;}
            if(p.done)break;
          }
          fs.closeSync(fd);fd=null;if(details.length&&Number(details.length)!==total)throw new Error('Incomplete browser stream.');
          fs.renameSync(temporaryFile,destination);
          console.log(JSON.stringify({completed:true,path:destination,bytes:total,sha256:digest.digest('hex'),browser_cookies_read:false,download_manager_used:false}));
        }finally{reader.close();await send(version.webSocketDebuggerUrl,'Target.closeTarget',{targetId:created.targetId}).catch(()=>{});}
        break transfer;
      }
      if(directTransport){
        // This is Google's exact, file-specific download form URL, kept only
        // in memory. No browser cookies or credentials are exported or read.
        const response=await fetch(resolved.result.value,{redirect:'follow',signal:AbortSignal.timeout(900000)});
        const type=response.headers.get('content-type')||'';
        console.log(JSON.stringify({event:'direct_resource_response',status:response.status,type,host:new URL(response.url).hostname,
          expected_bytes:response.headers.get('content-length')}));
        if(!response.ok||/text\/html/i.test(type)||!response.body)throw new Error('Direct file-specific URL still requires browser credentials; no credentials will be extracted.');
        fd=fs.openSync(temporaryFile,'wx');const digest=createHash('sha256');let total=0,lastProgress=0;
        for await(const chunk of response.body){const data=Buffer.from(chunk);fs.writeSync(fd,data);digest.update(data);total+=data.length;
          if(total-lastProgress>=20_000_000){console.log(JSON.stringify({event:'direct_stream_progress',filename,bytes:total}));lastProgress=total;}}
        fs.closeSync(fd);fd=null;const expected=response.headers.get('content-length');
        if(expected&&Number(expected)!==total)throw new Error('Incomplete direct stream.');
        fs.renameSync(temporaryFile,destination);
        console.log(JSON.stringify({completed:true,path:destination,bytes:total,sha256:digest.digest('hex'),download_manager_used:false,browser_cookies_read:false}));
        break transfer;
      }
      loaded=await command('Network.loadNetworkResource',{frameId:frame.frameTree.frame.id,
        url:resolved.result.value,options:{disableCache:true,includeCredentials:true}});
      resource=loaded.resource;contentType=Object.entries(resource.headers||{}).find(([key])=>key.toLowerCase()==='content-type')?.[1]||'';
    }
    const contentRange=Object.entries(resource.headers||{}).find(([key])=>key.toLowerCase()==='content-range')?.[1]||'';
    if(rangeProbe)console.log(JSON.stringify({range_probe:true,status:resource.httpStatusCode,content_range:contentRange}));
    if(!resource.success||resource.httpStatusCode!==(rangeProbe?206:200)||!resource.stream||/text\/html/i.test(contentType))
      throw new Error('Authenticated data resource not available: '+JSON.stringify({success:resource.success,status:resource.httpStatusCode,type:contentType,error:resource.netErrorName}));
    handle=resource.stream;fd=fs.openSync(temporaryFile,'wx');let total=0,lastProgress=0;const digest=createHash('sha256');
    while(true){
      const part=await command('IO.read',{handle,size:1024*1024});
      const data=Buffer.from(part.data,part.base64Encoded?'base64':'utf8');
      fs.writeSync(fd,data);digest.update(data);total+=data.length;
      if(total-lastProgress>=20_000_000){console.log(JSON.stringify({event:'stream_progress',filename,bytes:total}));lastProgress=total;}
      if(part.eof)break;
    }
    fs.closeSync(fd);fd=null;await command('IO.close',{handle});handle=null;
    fs.renameSync(temporaryFile,destination);
    console.log(JSON.stringify({completed:true,path:destination,bytes:total,sha256:digest.digest('hex'),download_manager_used:false}));
  }finally{
    if(fd!==undefined&&fd!==null)fs.closeSync(fd);
    if(handle)await command('IO.close',{handle}).catch(()=>{});
    socket.close();
  }
}else if(action==='downloads-ui'){
  const version=await(await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  const created=await send(version.webSocketDebuggerUrl,'Target.createTarget',{url:'edge://downloads'});await sleep(1500);
  const page=(await pages()).find(p=>p.id===created.targetId);
  const result=await send(page.webSocketDebuggerUrl,'Runtime.evaluate',{expression:`JSON.stringify((()=>{const texts=[];function walk(root){const t=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);while(t.nextNode()){const p=t.currentNode.parentElement;if(p&&!p.closest('style,script,template')&&t.currentNode.textContent.trim())texts.push(t.currentNode.textContent.trim());}for(const e of root.querySelectorAll('*'))if(e.shadowRoot)walk(e.shadowRoot);}walk(document);return {title:document.title,text:texts.join(String.fromCharCode(10)).slice(0,12000)};})())`,returnByValue:true});
  console.log(result.result.value);
}else if(action==='controls'){
  const page=(await pages()).find(p=>p.type==='page'&&new URL(p.url).hostname==='drive.google.com'&&p.url.includes('/folders/'));
  if(!page)throw new Error('Authorized Drive folder tab required.');
  const result=await send(page.webSocketDebuggerUrl,'Runtime.evaluate',{expression:`JSON.stringify([...document.querySelectorAll('[role=button],button,[role=menuitem]')].map(e=>({role:e.getAttribute('role'),label:e.getAttribute('aria-label'),text:e.innerText?.slice(0,100)})).filter(e=>e.label||e.text))`,returnByValue:true});
  console.log(result.result.value);
}else if(action==='download-info'){
  const id=process.argv[3];const page=(await pages()).find(p=>p.id===id);
  if(!page)throw new Error('Download tab not found.');
  const host=new URL(page.url).hostname;
  if(host==='accounts.google.com'){console.log(JSON.stringify({host,authentication_required:true}));}
  else{
    const result=await send(page.webSocketDebuggerUrl,'Runtime.evaluate',{
      expression:`JSON.stringify({title:document.title,text:document.body.innerText.slice(0,2500),buttons:[...document.querySelectorAll('button,input[type=submit],a[id]')].map(e=>({id:e.id,text:e.innerText||e.getAttribute('value'),aria:e.getAttribute('aria-label')})).filter(x=>x.text||x.aria)})`,returnByValue:true});
    console.log(result.result.value);
  }
}else if(action==='files'){
  console.log(JSON.stringify(fs.readdirSync(downloads).map(name=>({name,bytes:fs.statSync(path.join(downloads,name)).size}))));
}else{throw new Error('Unknown action.');}
