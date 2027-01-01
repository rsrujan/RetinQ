"""RetinQ Challenge 1 preflight. Run from D:/RetinQ. Read-only, no inference."""
import csv
import hashlib
import re
from pathlib import Path
from collections import defaultdict
from PIL import Image
from openpyxl import load_workbook

PAT = re.compile(r'(\d+)_([lr])([12])')


def check(ok, message):
    if not ok:
        raise ValueError(message)


RAW_PATTERN = re.compile(r'(\d+)_([lr])([1-4])')


def image_id(value, raw_training=False):
    text = str(value).strip().lower().replace(chr(92), '/').split('/')[-1]
    text = re.sub(r'\.(jpe?g|png)$', '', text)
    check((RAW_PATTERN if raw_training else PAT).fullmatch(text), f'Unexpected image ID format: {text!r}')
    return text


def read_csv(path, count, split=None, raw_training=False):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if split is None or r['split']==split]
    ids = [image_id(r['image_id'], raw_training) for r in rows]
    check(len(ids)==len(set(ids))==count, f'{path.name} {split}: {len(ids)} rows, {len(set(ids))} unique IDs')
    for key, row in zip(ids, rows):
        if 'patient_id' in row:
            check(float(row['patient_id'])==int(key.split('_')[0]), 'Patient ID differs from image prefix')
    return set(ids)


def files(folder, expected, raw_training=False):
    images = [p for p in folder.rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png'}]
    mapping = {image_id(p.name, raw_training):p for p in images}
    check(len(images)==len(mapping) and set(mapping)==expected,
          f'{folder.name}: {len(images)} files, {len(expected-set(mapping))} missing and {len(set(mapping)-expected)} unexpected IDs')
    return mapping


def labels(path, expected):
    book = load_workbook(path, read_only=True, data_only=True)
    tables = []
    try:
        for sheet in book:
            rows = [r for r in sheet.values if any(x is not None for x in r)]
            if not rows:
                continue
            print('Sheet:',sheet.title,'nonempty rows:',len(rows),'first row:',str(rows[0][:10])[:180])
            for n,row in enumerate(rows[:10]):
                names = [re.sub('[^a-z0-9]', '', str(x).lower()) for x in row]
                i = [j for j,k in enumerate(names) if k in {'imageid','imagename','image','filename'}]
                g = [j for j,k in enumerate(names) if k in {'drlevel','drlevels','drgrade','drgrading','grade','drseverity'}]
                if len(i)==len(g)==1:
                    tables.append((rows[n+1:],i[0],g[0]))
                    break
    finally:
        book.close()
    check(len(tables)==1,'Expected one unambiguous image ID and DR grade table. Review sheet headers.')
    rows,i,g = tables[0]
    grades = {}
    for row in rows:
        key = image_id(row[i])
        check(key not in grades, 'Repeated label ID')
        check(re.fullmatch(r'[0-4](?:\.0+)?',str(row[g]).strip()),'Blank or invalid DR grade')
        grades[key] = int(float(row[g]))
    check(set(grades)==expected,'Workbook IDs differ from the upload template')
    return grades


def fingerprint(path):
    with Image.open(path) as im:
        rgb = im.convert('RGB')
        h = hashlib.sha256(str(rgb.size).encode())
        h.update(rgb.tobytes())
        return h.digest()


def audit(root):
    raw = root/'data/raw/DeepDRiD'
    dirs = list(raw.rglob('Online-Challenge1&2-Evaluation'))
    check(len(dirs)==1,'Expected exactly one regular-fundus evaluation folder')
    folder = dirs[0]
    test = read_csv(folder/'Challenge1_upload.csv',400)
    grades = labels(folder/'Challenge1_labels.xlsx',test)
    images = files(folder/'Images',test)
    people = {int(k.split('_')[0]) for k in test}
    check(len(people)==100,'Expected 100 patients')
    for k in test:
        for side in 'lr':
            prefix = k.split('_')[0]+'_'+side
            check(prefix+'1' in test and prefix+'2' in test,'Incomplete eye pair')
            check(grades[prefix+'1']==grades[prefix+'2'],'Conflicting grades within an eye')
    print('Verified 400 labeled images / 200 paired eyes / 100 patient IDs')
    prior = {}
    for split,n,used in [('training',1200,1184),('validation',400,400)]:
        stem = 'regular-fundus-'+split
        base = folder.parent/stem
        ids = read_csv(base/(stem+'.csv'),n,raw_training=(split=='training'))
        cache = read_csv(root/'data/processed/retinq256/index.csv',used,split)
        check(cache <= ids,'Cached IDs differ from original split')
        overlap = people & {int(k.split('_')[0]) for k in ids}
        print(split, 'shared patient IDs:',len(overlap),'shared image IDs:',len(ids & test))
        check(not overlap and not ids & test,'Split overlap requires investigation')
        check(not prior.keys() & ids,'Duplicate development ID')
        prior.update(files(base,ids,raw_training=(split=='training')))
    print('Checking exact RGB pixel matches across all 2,000 files...',flush=True)
    test_hash = defaultdict(int)
    for path in images.values():
        test_hash[fingerprint(path)] += 1
    hits = set()
    for n,path in enumerate(prior.values(),1):
        key = fingerprint(path)
        if key in test_hash:
            hits.add(key)
        if n%400==0:
            print('Development images checked:',n,flush=True)
    shared = sum(test_hash[k] for k in hits)
    print('Evaluation images matching development pixels:',shared)
    print('Repeated pixel groups within evaluation:',sum(v>1 for v in test_hash.values()))
    check(not shared and len(test_hash)==400,'Review exact duplicates before scoring')
    print('PASS - ID, pairing, label and exact RGB checks. Near duplicates remain unchecked.')


if __name__ == '__main__':
    audit(Path.cwd())
