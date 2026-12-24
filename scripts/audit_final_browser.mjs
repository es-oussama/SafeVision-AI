// Real local Edge checks. The physical camera is never opened by this audit.
import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {pathToFileURL} from 'node:url';

const root = process.cwd();
const out = path.resolve(root, process.env.SAFEVISION_AUDIT_OUTPUT ?? 'outputs/final-audit-20261220/browser');
const profile = path.resolve(root, process.env.SAFEVISION_EDGE_PROFILE ?? '.cache/final-audit-edge-20261220');
fs.mkdirSync(out, {recursive: true});
fs.mkdirSync(profile, {recursive: true});
const portFile = path.join(profile, 'DevToolsActivePort');
if (fs.existsSync(portFile)) fs.unlinkSync(portFile);
const downloads = path.join(out, 'downloads');
fs.mkdirSync(downloads, {recursive: true});
const edge = spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', [
  '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  '--disable-background-networking', '--disable-component-update', '--disable-sync', '--disable-extensions',
  '--remote-debugging-port=0', `--user-data-dir=${profile}`, `--disk-cache-dir=${profile}/cache`, 'about:blank',
], {windowsHide: true, env: {...process.env, TEMP: profile, TMP: profile}, stdio: ['ignore', 'ignore', 'pipe']});
let browserLog = '';
edge.stderr.on('data', chunk => {browserLog = (browserLog+String(chunk)).slice(-4000);});
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
let socket;
let nextId = 1;
const pending = new Map();
const errors = [];
const observations = [];
const report = {browser: 'Microsoft Edge headless, actual Streamlit/WebRTC idle UI', physical_camera_opened: false,
  camera_physical_validation: 'manual_pending', human_signatures_created: 0, observations};

try {
  let port;
  for (let index=0; index<100; index++) {
    const active = path.join(profile, 'DevToolsActivePort');
    if (fs.existsSync(active)) {port = Number(fs.readFileSync(active, 'utf8').split('\n')[0]); break;}
    await pause(200);
  }
  if (!port) throw new Error('Edge did not expose CDP '+browserLog);
  const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  socket = new WebSocket(pages.find(page => page.type==='page').webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {socket.addEventListener('open', resolve, {once: true}); socket.addEventListener('error', reject, {once: true});});
  socket.addEventListener('message', event => {
    const message = JSON.parse(String(event.data));
    const request = pending.get(message.id);
    if (request) {
      clearTimeout(request.timer);
      pending.delete(message.id);
      if (message.error) request.reject(new Error(message.error.message));
      else request.resolve(message.result);
    }
    if (message.method==='Runtime.exceptionThrown') errors.push(message.params.exceptionDetails);
  });
  const cdp = (method, params={}) => new Promise((resolve, reject) => {
    const id = nextId++;
    const timer = setTimeout(() => {pending.delete(id); reject(new Error('CDP timeout '+method));}, 30000);
    pending.set(id, {resolve, reject, timer});
    socket.send(JSON.stringify({id, method, params}));
  });
  const evaluate = async expression => {
    const result = await cdp('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result.value;
  };
  const waitFor = async (expression, description) => {
    for (let index=0; index<160; index++) {
      if (await evaluate(`Boolean(${expression})`)) return;
      await pause(250);
    }
    throw new Error('UI timeout '+description);
  };
  const settle = async () => {
    await pause(350);
    await waitFor("!document.querySelector('[data-testid=stStatusWidget]') && !document.querySelector('[data-stale=true]') && document.querySelector('[data-testid=stApp]')?.getAttribute('data-test-script-state')!=='running'", 'rerun completion');
    const exceptions = await evaluate("Array.from(document.querySelectorAll('[data-testid=stException]')).map(e=>e.innerText)");
    if (exceptions.length) throw new Error('Streamlit exception '+exceptions.join('\n'));
  };
  const screenshot = async name => {
    const shot = await cdp('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
    fs.writeFileSync(path.join(out, name+'.png'), Buffer.from(shot.data, 'base64'));
  };
  const select = async (index, text) => {
    const clicked = await evaluate(`(()=>{const e=document.querySelectorAll('[data-testid=stSidebar] [data-testid=stSelectbox]')[${index}];if(!e)return false;const control=e.querySelector('button[aria-haspopup="listbox"]')??e.querySelector('[data-baseweb=select]');if(!control)return false;control.click();return true})()`);
    if (!clicked) throw new Error('Sidebar selector absent '+index);
    await waitFor("document.querySelector('[role=option]')", 'select options');
    const chosen = await evaluate(`(()=>{const option=Array.from(document.querySelectorAll('[role=option]')).find(e=>e.innerText.trim()===${JSON.stringify(text)});if(!option)return Array.from(document.querySelectorAll('[role=option]')).map(e=>e.innerText);option.click();return true})()`);
    if (chosen!==true) throw new Error('Missing selection '+text+' '+JSON.stringify(chosen));
    if (index===2) {
      const version = /V([1234])/.exec(text)[1];
      await waitFor(`document.body.innerText.includes('best_v${version}.pt')`, 'checkpoint loaded '+text);
    } else if (index===0) {
      const expected = text==='English' ? 'Overview' : 'Accueil';
      await waitFor(`Array.from(document.querySelectorAll('[data-testid=stSidebar] [data-testid=stRadio] label')).some(e=>e.innerText.trim()===${JSON.stringify(expected)})`, 'language rendered '+text);
    } else if (index===1) {
      const expected = ['Sombre','Dark'].includes(text) ? 'dark' : 'light';
      await waitFor(`document.querySelector('#sv-theme-state')?.dataset.theme===${JSON.stringify(expected)}`, 'theme applied '+text);
    }
    await settle();
  };
  const navigate = async text => {
    const found = await evaluate(`(()=>{const label=Array.from(document.querySelectorAll('[data-testid=stSidebar] [data-testid=stRadio] label')).find(e=>e.innerText.trim()===${JSON.stringify(text)});if(!label)return false;label.click();return true})()`);
    if (!found) throw new Error('Navigation missing '+text);
    const heading = {'Accueil':'Identifier les risques.', 'Overview':'See risks.',
      'Performances du modèle':'Analyse du modèle', 'Model Performance':'Model Analytics'}[text] ?? text;
    await waitFor(`Array.from(document.querySelectorAll('h1')).some(e=>e.innerText.startsWith(${JSON.stringify(heading)}))`, 'page heading '+text);
    await settle();
  };
  const button = async text => {
    const found = await evaluate(`(()=>{const e=Array.from(document.querySelectorAll('button,[role=tab]')).find(e=>e.innerText.trim()===${JSON.stringify(text)});if(!e)return Array.from(document.querySelectorAll('button,[role=tab]')).map(e=>e.innerText);e.click();return true})()`);
    if (found!==true) throw new Error('Button missing '+text+' '+JSON.stringify(found));
    await settle();
  };
  await cdp('Runtime.enable');
  await cdp('Page.enable');
  await cdp('Emulation.setDeviceMetricsOverride', {width: 1500, height: 1080, deviceScaleFactor: 1, mobile: false});
  await cdp('Browser.setDownloadBehavior', {behavior: 'allow', downloadPath: downloads});
  await cdp('Page.navigate', {url: 'http://127.0.0.1:8501'});
  await waitFor("document.querySelectorAll('[data-testid=stSidebar] [data-testid=stSelectbox]').length>=3", 'initial sidebar');
  await settle();
  report.default_sidebar = await evaluate("Array.from(document.querySelectorAll('[data-testid=stSidebar] [data-testid=stSelectbox]')).map(e=>e.innerText)");
  fs.writeFileSync(path.join(out, 'sidebar-dom.json'), JSON.stringify(await evaluate("Array.from(document.querySelectorAll('[data-testid=stSidebar] [data-testid=stSelectbox]')).map(e=>e.outerHTML)"), null, 2));
  await screenshot('initial');
  for (const mode of ['Fast · V1', 'Detailed · V3', 'Balanced · V2', 'Expérimental · V4']) {
    await select(2, mode);
    observations.push({kind: 'actual_checkpoint_selection', mode, exceptions: 0});
  }
  for (const [language, pages] of [
    ['Français', ['Accueil', 'Analyse d’image', 'Analyse vidéo', 'Surveillance en direct', 'Performances du modèle', 'À propos du projet']],
    ['English', ['Overview', 'Image Analysis', 'Video Analysis', 'Live Monitoring', 'Model Performance', 'About Project']],
  ]) {
    await select(0, language);
    for (const theme of language==='Français' ? ['Clair', 'Sombre'] : ['Light', 'Dark']) {
      await select(1, theme);
      const rendered = [];
      for (const [index, title] of pages.entries()) {
        await navigate(title);
        const state = await evaluate("({headings:Array.from(document.querySelectorAll('h1')).map(e=>e.innerText),horizontalOverflow:document.documentElement.scrollWidth>window.innerWidth,iframes:document.querySelectorAll('iframe').length,mediaDevicesAvailable:Boolean(navigator.mediaDevices)})");
        observations.push({kind:'page_render', language, theme, page:title, ...state});
        rendered.push(title);
        if (index===3 || index===4) await screenshot(`${language==='Français'?'fr':'en'}-${theme.toLowerCase()}-${index}`);
      }
      console.log(language+' '+theme+' pages '+rendered.length);
    }
  }
  await select(0, 'Français');
  await select(1, 'Clair');
  await navigate('Performances du modèle');
  const measured = JSON.parse(fs.readFileSync(path.join(root,'docs/final_model_validation.json'),'utf8'));
  const metrics = measured.independent28.global_metrics.find(row=>row.mode==='experimental_v4');
  report.published_reference_sha256 = measured.reference_sha256;
  report.actual_performance_cards = await evaluate("Array.from(document.querySelectorAll('[data-testid=stMetricValue]')).slice(0,4).map(e=>e.innerText.trim())");
  const expectedCards = ['precision','recall','f1','map50_95'].map(key=>(100*metrics[key]).toFixed(2).replace('.',',')+' %');
  if(JSON.stringify(report.actual_performance_cards)!==JSON.stringify(expectedCards)) throw new Error('Performance cards do not show current measured scores');
  report.ai_reference_counts_visible = await evaluate(`document.body.innerText.includes('${metrics.support} objets évalués')&&document.body.innerText.includes('${metrics.ignored_gt} zones ambiguës')`);
  if(measured.reference_review?.pass_count===2&&!report.ai_reference_counts_visible) throw new Error('Revised AI reference counts are missing');
  await button('Vidéos');
  await waitFor("document.body.innerText.includes('V4 avec ByteTrack')", 'measured V4 tracking results');
  await screenshot('v4-videos-with-tracking');
  report.actual_v4_tracking_results_visible = true;
  await navigate('Analyse d’image');
  const dom = await cdp('DOM.getDocument');
  const input = await cdp('DOM.querySelector', {nodeId:dom.root.nodeId, selector:'input[type=file]'});
  await cdp('DOM.setFileInputFiles', {nodeId:input.nodeId, files:[path.join(root,'outputs/v4-preparation-20261213/annotation-pack/images/video3-frame-000576.png')]});
  await settle();
  await button('Analyser l’image');
  await waitFor("document.body.innerText.includes('Résultats')", 'image analysis result');
  await screenshot('v4-image-analysis');
  report.image_buttons = await evaluate("Array.from(document.querySelectorAll('button')).map(e=>e.innerText.trim())");
  fs.writeFileSync(path.join(out, 'browser-state.json'), JSON.stringify(report, null, 2));
  // Export controls are identified by the application's own labels, after analysis.
  await button('Préparer les téléchargements');
  await waitFor("document.querySelectorAll('[data-testid=stDownloadButton] button').length===4", 'export generation');
  report.export_labels = await evaluate("Array.from(document.querySelectorAll('[data-testid=stDownloadButton] button')).map(e=>e.innerText.trim())");
  for (const label of report.export_labels) await button(label);
  for (let index=0; index<80; index++) {
    if (fs.readdirSync(downloads).filter(name=>!name.endsWith('.crdownload')).length===4) break;
    await pause(250);
  }
  report.downloaded_files = fs.readdirSync(downloads);
  if (report.export_labels.length!==4 || !['csv','json','pdf','png'].every(ext=>report.downloaded_files.includes('safevision-analysis.'+ext))) throw new Error('Expected four image report downloads');
  await cdp('Page.navigate', {url:pathToFileURL(path.resolve(root,process.env.SAFEVISION_REVIEW_TOOL ?? 'outputs/final-audit-20261220/human-review-28/annotation.html')).href});
  await waitFor("document.querySelector('#imageSelect')?.options.length===28", '28-image review');
  report.human_review_options = await evaluate("document.querySelector('#imageSelect').options.length");
  report.human_review_unchanged_drafts = await evaluate("JSON.parse(document.getElementById('annotationTemplate').textContent).items.every(i=>i.annotation_status==='draft'&&i.annotator===null&&i.reviewer===null)");
  report.human_review_images = [];
  for (let index=0; index<28; index++) {
    await evaluate(`(()=>{const e=document.querySelector('#imageSelect');e.value='${index}';e.dispatchEvent(new Event('change'))})()`);
    const state = await evaluate("({title:document.querySelector('#imageTitle').textContent,viewBox:document.querySelector('#canvas').getAttribute('viewBox'),image:document.querySelector('#originalImage').getAttribute('href'),metadata:document.querySelector('#imageMetadata').textContent})");
    if (!state.image || !state.viewBox || state.metadata.includes('null')) throw new Error('Incomplete photo review view '+index);
    report.human_review_images.push(state);
  }
  await screenshot('human-review-28');
  report.javascript_errors = errors;
  if (errors.length) throw new Error('Browser JavaScript exceptions');
  report.passed = true;
  fs.writeFileSync(path.join(out,'browser-report.json'), JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify({passed:true, observations:observations.length, downloads:report.downloaded_files}));
  await cdp('Browser.close').catch(()=>{});
} catch (error) {
  report.passed = false;
  report.error = error.stack;
  report.javascript_errors = errors;
  fs.writeFileSync(path.join(out,'browser-report.json'), JSON.stringify(report,null,2)+'\n');
  console.error(error.stack);
  process.exitCode = 1;
} finally {
  socket?.close();
  if (edge.exitCode===null) edge.kill();
}
