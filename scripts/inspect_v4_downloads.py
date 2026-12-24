"""Read complete CRC-verified entries from an unfinished results download.

Never repairs/renames originals, deserializes a model or pretends the ZIP is
complete. Only bounded data/image entries are recovered from local ZIP headers.
"""
from pathlib import Path,PurePosixPath
import argparse
from datetime import datetime,timezone
import hashlib,json,struct,sys,zlib,zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/v4-comparison-20261215'

def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def inspect(path,output):
    raw=path.read_bytes();info={'source':str(path.resolve()),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
        'modified_utc':datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),
        'complete_archive':False,'source_preserved':True,'recovered_entries':[],'model_loaded':False}
    try:
        with zipfile.ZipFile(path) as z:info.update(complete_archive=z.testzip() is None,archive_members=len(z.infolist()))
    except zipfile.BadZipFile:pass
    cursor=0
    while cursor+30<=len(raw) and raw[cursor:cursor+4]==b'PK\x03\x04':
        fields=struct.unpack_from('<IHHHHHIIIHH',raw,cursor)
        _,version,flags,method,_,_,crc,compressed,uncompressed,name_n,extra_n=fields
        name=raw[cursor+30:cursor+30+name_n].decode('utf-8' if flags&0x800 else 'cp437',errors='strict')
        rel=PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or ':' in name or chr(92) in name:raise ValueError('Unsafe partial ZIP path')
        if not info.get('first_entry'):info['first_entry']=name
        start=cursor+30+name_n+extra_n
        # Do not parse any PyTorch pickle/storage, even when the first local entry is complete.
        if rel.suffix.lower() not in {'.csv','.yaml','.yml','.json','.txt','.png','.jpg','.jpeg'}:
            info['stopped_at']=name;info['stop_reason']='Non-data/image entry; model binaries are never recovered or loaded from an incomplete ZIP.';break
        if method==8:
            dec=zlib.decompressobj(-15);data=dec.decompress(raw[start:],32*1024*1024)
            if not dec.eof:
                info.update(stopped_at=name,stop_reason='Truncated or over-limit compressed stream');break
            used=len(raw)-start-len(dec.unused_data);end=start+used
        elif method==0 and not flags&8:
            if start+compressed>len(raw):info.update(stopped_at=name,stop_reason='Truncated stored entry');break
            data=raw[start:start+compressed];used=compressed;end=start+compressed
        else:
            info.update(stopped_at=name,stop_reason='Unsupported partial entry encoding');break
        if flags&8:
            pos=end+4 if raw[end:end+4]==b'PK\x07\x08' else end
            if pos+12>len(raw):info.update(stopped_at=name,stop_reason='Incomplete CRC descriptor');break
            crc,recorded_size,recorded_plain=struct.unpack_from('<III',raw,pos);end=pos+12
        else:recorded_size,recorded_plain=compressed,uncompressed
        if (zlib.crc32(data)&0xffffffff)!=crc or recorded_size!=used or recorded_plain!=len(data):
            info.update(stopped_at=name,stop_reason='CRC or length mismatch, not recovered');break
        target=output.joinpath(*rel.parts).resolve()
        if output.resolve() not in target.parents:raise ValueError('Partial recovery escaped output')
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=data:raise ValueError('Existing recovered entry differs')
        target.write_bytes(data)
        info['recovered_entries'].append({'member':name,'output':str(target),'bytes':len(data),
            'sha256':hashlib.sha256(data).hexdigest(),'crc_valid':True,'complete_individual_entry':True})
        cursor=end
    return info

def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    results=[]
    for source in sorted(ROOT.glob('*.crdownload')):
        results.append(inspect(source,OUT/'partial-results-recovery'/source.stem))
    dump(OUT/'intake/download-inspection.json',{'status':'blocked_incomplete_model_and_results_downloads',
        'files':results,'training_performed':False,'weights_modified':False,
        'note':'Recovered data are individually CRC-verified, not a certified complete ZIP. No model metrics are inferred.'})
    for r in results:print(json.dumps(r,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
