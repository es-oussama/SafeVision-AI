"""Optional maintainer helper; runtime uses vendored assets without Internet."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ICONS = ['layout-dashboard','image','video','cctv','chart-no-axes-combined','info','upload',
         'scan-eye','cpu','arrow-right','hard-hat','person-standing','shirt','clock-3',
         'circle-check','triangle-alert','download','settings-2','sun','moon','lock-keyhole',
         'maximize-2','zoom-in','eye','activity','folder-open','shield-check','file-text','layers',
         'sliders-horizontal','circle-help','arrow-up-right','camera','x','rotate-ccw']


def main():
    sources = {f'assets/icons/{name}.svg': f'https://raw.githubusercontent.com/lucide-icons/lucide/0.468.0/icons/{name}.svg' for name in ICONS}
    sources.update({
        'assets/licenses/Lucide-LICENSE.txt': 'https://raw.githubusercontent.com/lucide-icons/lucide/0.468.0/LICENSE',
        'static/fonts/InterVariable.woff2': 'https://raw.githubusercontent.com/rsms/inter/v4.1/docs/font-files/InterVariable.woff2',
        'assets/licenses/Inter-LICENSE.txt': 'https://raw.githubusercontent.com/rsms/inter/v4.1/LICENSE.txt',
    })
    def fetch(item):
        name, url = item
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(url, timeout=30).read()
        target.write_bytes(data)
        return {'file': name, 'source': url, 'sha256': hashlib.sha256(data).hexdigest()}
    with ThreadPoolExecutor(max_workers=6) as pool:
        receipt = list(pool.map(fetch, sources.items()))
    (ROOT / 'assets' / 'sources.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(f'{len(receipt)} official assets stored locally.')


if __name__ == '__main__':
    main()
