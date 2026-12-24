"""Keep images in HTML and boxes in inline SVG, avoiding SVG-as-image restrictions."""
import html
import json
import os
from pathlib import Path
import re
from stage_v4_dataset import BASE,dump

def repair(page):
 text=page.read_text(encoding='utf-8')
 pattern=r'<a href="([^"]+\.svg)"><img\b[^>]*></a>'
 count=0
 def replace(match):
  nonlocal count
  href=html.unescape(match.group(1));svgfile=(page.parent/href).resolve()
  assert svgfile.is_relative_to(BASE.resolve()) and svgfile.is_file()
  svg=svgfile.read_text(encoding='utf-8')
  raster=html.unescape(re.search(r'<image href="([^"]+)"',svg).group(1))
  imagefile=(svgfile.parent/raster).resolve();assert imagefile.is_file() and imagefile.is_relative_to(BASE.resolve())
  imagehref=Path(os.path.relpath(imagefile,page.parent)).as_posix()
  svg=re.sub(r'<image\b[^>]*\s*/>','',svg)
  count+=1
  return f'<a class="annotated" href="{html.escape(href)}"><img loading="lazy" src="{html.escape(imagehref)}" alt="Image et annotations provisoires">{svg}</a>'
 text=re.sub(pattern,replace,text)
 assert count>0
 text=text.replace('</style>','.annotated{display:block;position:relative;height:300px}.annotated img{display:block;width:100%;height:300px;object-fit:contain}.annotated svg{position:absolute;inset:0;width:100%;height:300px;pointer-events:none}</style>')
 page.write_text(text,encoding='utf-8')
 return {'page':str(page),'inline_annotation_views':count,'local_raster_references_verified':True}

if __name__=='__main__':
 results=[repair(BASE/'candidate/gallery.html'),repair(BASE/'review/index.html')]
 dump(BASE/'analysis/gallery-embedding-checks.json',results)
 print(json.dumps(results,indent=2))
