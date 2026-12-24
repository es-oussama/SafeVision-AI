function(config) {
  window.__svNativeLocale?.observer?.disconnect();
  if (!document.getElementById('sv-camera-permission') && window.__svCameraPermission) {
    const previous = window.__svCameraPermission;
    previous.permission.removeEventListener('change', previous.update);
    delete window.__svCameraPermission;
  }
  const sources = window.__svLocaleTextSources || new WeakMap();
  window.__svLocaleTextSources = sources;
  const groups = {
    browse_files: ['Upload', 'Browse files', 'Browse file', 'Choose files', 'Choose file', 'Choisir un fichier'],
    drop_file: ['Drag and drop file here', 'Drag and drop files here', 'Drag and drop a file here', 'Drop files here', 'Déposez votre fichier ici']
  };
  const attribute = (element, name, value) => {
    if (element && element.getAttribute(name) !== value) element.setAttribute(name, value);
  };
  const themeFrame = frame => {
    try {
      const doc = frame.contentDocument;
      if (!doc?.head) return;
      let style = doc.getElementById('sv-rtc-theme');
      if (!style) { style = doc.createElement('style'); style.id = 'sv-rtc-theme'; doc.head.append(style); }
      const t = window.__svNativeLocale.theme;
      const css = `@font-face{font-family:Inter;src:url('/app/static/fonts/InterVariable.woff2') format('woff2');font-weight:100 900;font-display:swap}
        :root{color-scheme:${t.name}}body{background:transparent!important;color:${t.text}!important;font-family:Inter,'Segoe UI',sans-serif!important}
        button,select{font-family:Inter,'Segoe UI',sans-serif!important;font-size:14px!important;min-height:40px;border-radius:8px!important;text-transform:none!important}
        button{background:${t.surface}!important;color:${t.text}!important;border:1px solid ${t.border}!important;padding:8px 14px!important}
        button:hover{border-color:${t.blue}!important}button:disabled{opacity:.5}select,input{background:${t.surface}!important;color:${t.text}!important}
        .MuiButton-containedPrimary{background:#2563EB!important;border-color:#2563EB!important;color:white!important}
        video{background:#090F1C;border-radius:10px;max-width:100%}label,p{color:inherit}
        .MuiPaper-root:has(>[data-testid="VideoLabelIcon"]){background:${t.surface}!important;color:${t.muted}!important;border:1px solid ${t.border}}
        .MuiSvgIcon-root{color:inherit}`;
      if (style.textContent !== css) style.textContent = css;
      const errors = () => doc.querySelectorAll('[role="alert"] .MuiAlert-message').forEach(message => {
        if (/NotAllowedError|Permission denied/.test(message.textContent)) message.dataset.svCameraError = 'camera_permission_denied';
        else if (/NotFoundError|Requested device not found/.test(message.textContent)) message.dataset.svCameraError = 'camera_not_found';
        else if (/NotReadableError|Could not start video source/.test(message.textContent)) message.dataset.svCameraError = 'camera_read_error';
        if (message.dataset.svCameraError) {
          const target = window.__svNativeLocale.text[message.dataset.svCameraError];
          if (message.textContent !== target) message.textContent = target;
        }
      });
      errors();
      if (!frame.__svErrorObserver) {
        frame.__svErrorObserver = new MutationObserver(errors);
        frame.__svErrorObserver.observe(doc.body, {childList:true, characterData:true, subtree:true});
      }
    } catch (_) { /* A future cross-origin component keeps its own theme. */ }
  };
  const translate = () => {
    if (window.__svNativeLocale.language !== config.language) return;
    document.querySelectorAll('[data-testid="stFileUploader"]').forEach(upload => {
      const walker = document.createTreeWalker(upload, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const value = node.nodeValue.trim();
        const previous = sources.get(node);
        const key = (previous && groups[previous] ? previous : null) || Object.keys(groups).find(k => groups[k].includes(value));
        if (key) {
          sources.set(node, key);
          if (value !== config.text[key]) node.nodeValue = config.text[key];
        } else if (config.language === 'fr' && (/^Limit\s+\d+/.test(value) || /^\d+\s*(?:MB|MiB) per file/.test(value))) {
          const amount = value.match(/\d+/)?.[0];
          node.nodeValue = config.text.file_limit_native.replace('{amount}', amount);
          sources.set(node, 'limit:' + amount);
        } else if (sources.get(node)?.startsWith('limit:')) {
          const amount = sources.get(node).split(':')[1];
          const target = config.text.file_limit_native.replace('{amount}', amount);
          if (value !== target) node.nodeValue = target;
        }
      }
      upload.querySelectorAll('input[type=file]').forEach(input => attribute(input, 'aria-label', config.text.browse_files));
      upload.querySelectorAll('button[aria-label*="Remove"],button[aria-label*="Delete"]').forEach(button => {
        button.dataset.svRemove = 'true';
        attribute(button, 'aria-label', config.text.remove_file);
      });
      upload.querySelectorAll('button[data-sv-remove]').forEach(button => attribute(button, 'aria-label', config.text.remove_file));
    });
    const controls = [
      ['[data-testid="stExpandSidebarButton"]', 'expand_sidebar'],
      ['[data-testid="stSidebarCollapseButton"] button', 'collapse_sidebar'],
      ['[role="dialog"] button[aria-label="Close"],[role="dialog"] button[data-sv-close]', 'close_dialog']
    ];
    controls.forEach(([selector, key]) => document.querySelectorAll(selector).forEach(button => {
      if (key === 'close_dialog') button.dataset.svClose = 'true';
      attribute(button, 'aria-label', config.text[key]);
      attribute(button, 'title', config.text[key]);
    }));
    document.querySelectorAll('[data-testid="stElementToolbar"] button[aria-label="Fullscreen"],[data-testid="stElementToolbar"] button[aria-label="Close fullscreen"],button[data-sv-fullscreen]').forEach(button => {
      const raw = button.getAttribute('aria-label');
      if (raw === 'Close fullscreen') button.dataset.svFullscreen = 'exit_fullscreen';
      else if (raw === 'Fullscreen') button.dataset.svFullscreen = 'fullscreen';
      const key = button.dataset.svFullscreen || 'fullscreen';
      attribute(button, 'aria-label', config.text[key]);
      attribute(button, 'title', config.text[key]);
    });
    document.querySelectorAll('[data-testid="stSidebar"] button[aria-label="Open"],[data-testid="stSidebar"] button[aria-label="Close"],button[data-sv-menu]').forEach(button => {
      const raw = button.getAttribute('aria-label');
      if (raw === 'Open') button.dataset.svMenu = 'open_menu';
      else if (raw === 'Close') button.dataset.svMenu = 'close_menu';
      attribute(button, 'aria-label', config.text[button.dataset.svMenu]);
    });
    document.querySelectorAll('iframe[title*="webrtc"]').forEach(frame => {
      themeFrame(frame);
      if (!frame.dataset.svThemeBound) {
        frame.addEventListener('load', () => themeFrame(frame));
        frame.dataset.svThemeBound = 'true';
      }
    });
  };
  let scheduled = false;
  const observer = new MutationObserver(() => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => { scheduled = false; translate(); });
  });
  window.__svNativeLocale = {language: config.language, theme: config.theme, text: config.text, observer};
  observer.observe(document.body, {childList: true, characterData: true, attributes: true, attributeFilter: ['aria-label'], subtree: true});
  translate();
}
