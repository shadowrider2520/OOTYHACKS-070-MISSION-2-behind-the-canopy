# === 7. DEMO: run the trained pipeline on NEW photos / videos and export a dashboard bundle ===
# 1) Upload your demo photos/videos as a new Kaggle dataset named demo-media and attach it (Add Input)
# 2) Set REGION to where the camera was deployed (used only for the GBIF range check)
# 3) Run this cell, then download detection_bundle.zip and import it in the dashboard
#    (Image & video > Run or import > Import a Kaggle detection bundle)
DEMO_INPUTS = [str(p) for p in __import__('pathlib').Path('/kaggle/input').rglob('*') if p.is_dir() and p.name.lower().startswith('demo')] + ['/kaggle/working/demo_in']  # folders searched for demo mediaDEMO_SKIP = ['ctp-checkpoint', 'ooty-hacks03', 'ooty_hacks03', 'fusion_datasets', 'fusion-datasets']  # project inputs, not demo media
REGION = 'ASIA'          # AFRICA, ASIA, EUROPE, NORTH_AMERICA, SOUTH_AMERICA, OCEANIA or None (skip range check)
SITE_NAME = 'demo-site'  # your own label for the camera location (becomes a DET-SITE id)
CONF = 0.2               # MegaDetector box threshold, same as training
VIDEO_STEP_S = 1.0       # sample one video frame per second
MAX_FILES = 40

import csv, datetime as dt, hashlib, io, json, shutil, zipfile
from pathlib import Path
import numpy as np, torch
from PIL import Image as PILImage, ImageDraw, ImageFont, ImageOps
from ctpipe.model import load_trained, softmax_np
from ctpipe.layer4_openset import knn_similarity
from ctpipe.layer5_explain import GradCAM, overlay
from ctpipe.layer4b_plausibility import GbifRange, band, CONTINENT_NAME, DOMESTIC
from IPython.display import Image, display
W = globals().get('W', Path('/kaggle/working')); WORK = globals().get('WORK', str(W / 'work'))

LOG_COLS = ('detection_id,event_id,site_id,survey_id,captured_at_utc,processed_at_utc,modality,region,habitat,season,device_id,'
            'active_minutes,noise_index,obstruction_index,rain_index,species_id,common_name,scientific_name,taxonomy_id,'
            'reported_detection,event_count,track_id,camera_top_species,audio_top_species,box_score,camera_score,audio_score,'
            'ecology_score,camera_weight,audio_weight,ecology_weight,camera_contribution,audio_contribution,ecology_contribution,'
            'fusion_method,contribution_method,final_score,decision_threshold,review_status,media_id,frame_time_s,bbox_xyxy_px,'
            'audio_start_s,audio_end_s,low_hz,high_hz,annotated_image_path,crop_path,spectrum_path,spectrogram_path,'
            'attribution_path,model_versions,explanation,explanation_source').split(',')
# Same DET-SP ids as the shipped log, so a species keeps its id across sessions
SPECIES_IDS = {'aepyceros_melampus': 'DET-SP-0001', 'loxodonta_africana': 'DET-SP-0002', 'madoqua_guentheri': 'DET-SP-0003', 'agouti_paca': 'DET-SP-0004', 'cricetomys_gambianus': 'DET-SP-0005', 'syncerus_caffer': 'DET-SP-0006', 'equus_quagga': 'DET-SP-0007', 'meleagris_ocellata': 'DET-SP-0008', 'tayassu_pecari': 'DET-SP-0009', 'dasyprocta_punctata': 'DET-SP-0010', 'puma_concolor': 'DET-SP-0011', 'mazama_temama': 'DET-SP-0012', 'tapirus_bairdii': 'DET-SP-0013', 'crax_rubra': 'DET-SP-0014', 'leopardus_pardalis': 'DET-SP-0015', 'panthera_onca': 'DET-SP-0016', 'urocyon_cinereoargenteus': 'DET-SP-0017'}
COMMON = {'aepyceros_melampus': 'Impala', 'agouti_paca': 'Lowland paca', 'crax_rubra': 'Great curassow',
          'cricetomys_gambianus': 'Gambian pouched rat', 'dasyprocta_punctata': 'Central American agouti',
          'equus_quagga': 'Plains zebra', 'leopardus_pardalis': 'Ocelot', 'loxodonta_africana': 'African bush elephant',
          'madoqua_guentheri': "Guenther's dik-dik", 'mazama_temama': 'Central American red brocket',
          'meleagris_ocellata': 'Ocellated turkey', 'panthera_onca': 'Jaguar', 'puma_concolor': 'Puma',
          'syncerus_caffer': 'African buffalo', 'tapirus_bairdii': "Baird's tapir", 'tayassu_pecari': 'White-lipped peccary',
          'urocyon_cinereoargenteus': 'Gray fox'}
IMG_EXT, VID_EXT = {'.jpg', '.jpeg', '.png', '.webp'}, {'.mp4', '.mov', '.avi', '.mkv'}

device = 'cuda' if torch.cuda.is_available() else 'cpu'
work = Path(WORK)
model, meta = load_trained(work / 'model', device)
classes, T = meta['classes'], meta['temperature']
gate = json.load(open(work / 'openset/gate.json'))
G = np.load(work / 'model/gallery.npz', allow_pickle=True)['feats'].astype(np.float32)
G /= np.linalg.norm(G, axis=1, keepdims=True)
cam = GradCAM(model)
tf = model.backbone.eval_tf
(work / 'plausibility').mkdir(parents=True, exist_ok=True)
assert (work / 'openset/gate.json').exists(), 'Run cell 4 (open-set) first: it creates openset/gate.json'
gr = GbifRange(work / 'plausibility/gbif_cache.json', since=2015, until=dt.date.today().year) if REGION else None
if 'DETECTOR' not in globals():
    from ctpipe.layer1_detect import UltralyticsMD
    DETECTOR = UltralyticsMD('MDV6-yolov10-e', device)
MODELS = ('MegaDetector v6 (MDV6-yolov10-e, conf %.2f); DINOv2 ViT-B/14 LP-FT, %d classes, temperature %.3f; '
          'kNN open-set gate k=%d, threshold %.3f; GBIF range check (records since 2015)') % (CONF, len(classes), T, gate['k'], gate['threshold'])

def did(*p): return 'DET-' + hashlib.sha1('|'.join(map(str, p)).encode()).hexdigest()[:12].upper()
def sha(path): return hashlib.sha1(Path(path).read_bytes()).hexdigest()

def range_check(label):
    if not REGION: return None, 'no deployment region given: range not checked'
    if label in DOMESTIC: return None, f'{label} is domestic: range not checked'
    try:
        n = gr.count(label, REGION)
    except Exception as e:
        return None, f'GBIF unavailable ({e.__class__.__name__}): range not checked'
    if n is None: return None, f'{label}: not found in GBIF: range not checked'
    where = CONTINENT_NAME[REGION]
    if n == 0:
        old = gr.count(label, REGION, since=2000) or 0
        if old: return 'unusual', f'{label}: no wild records in {where} since 2015, only older ones ({band(old)} since 2000)'
        return 'implausible', f'{label}: no wild records in {where} (checked back to 2000): outside its known range'
    return ('unusual' if n < 10 else 'ok'), f'{label}: {band(n)} of wild sightings in {where} since 2015'

def frames_of(path):
    """-> list of (frame_time_s or None, PIL image)."""
    if path.suffix.lower() in IMG_EXT:
        return [(None, ImageOps.exif_transpose(PILImage.open(path)).convert('RGB'))]
    import cv2
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 25; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out, step = [], max(1, int(round(fps * VIDEO_STEP_S)))
    for i in range(0, max(n, 1), step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
        if not ok: break
        out.append((round(i / fps, 2), PILImage.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))))
    cap.release()
    return out

def iou(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u else 0

def captured_at(path):
    try:
        ex = PILImage.open(path).getexif().get_ifd(0x8769)
        v = ex.get(36867) or PILImage.open(path).getexif().get(306)
        off = ex.get(36881)  # OffsetTimeOriginal, needed to convert to UTC
        if v and off:
            t = dt.datetime.strptime(v + off.replace(':', ''), '%Y:%m:%d %H:%M:%S%z')
            return t.astimezone(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    except Exception:
        pass
    return ''  # no time zone in the file -> unknown UTC time, left blank

files = []
for d in map(Path, DEMO_INPUTS):
    if d.exists():
        files += [p for p in sorted(d.rglob('*')) if p.suffix.lower() in IMG_EXT | VID_EXT
                  and not any(s in p.parts for s in DEMO_SKIP) and '/work/' not in str(p)]
files = files[:MAX_FILES]
print(f'{len(files)} demo files, region={REGION}, device={device}')

OUT = W / 'demo'
shutil.rmtree(OUT, ignore_errors=True); (OUT / 'evidence').mkdir(parents=True)
rows, now = [], dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
except Exception:
    font = ImageFont.load_default()
for path in files:
    h = sha(path); is_vid = path.suffix.lower() in VID_EXT
    event = 'EVT-DEMO-' + h[:10].upper()
    ev = OUT / 'evidence' / event; ev.mkdir(parents=True, exist_ok=True)
    frames = frames_of(path)
    tracks, results = [], []          # tracks: list of last boxes; results per (frame, box)
    for fi, (t, img) in enumerate(frames):
        tmp = OUT / f'_frame.jpg'; img.save(tmp, quality=95)
        boxes = [b for b in next(DETECTOR.batch([tmp], CONF)) if b.get('class_id', 0) == 0]  # class 0 = animal
        for bi, b in enumerate(boxes):
            box = [round(v, 1) for v in b['bbox_xyxy']]
            if is_vid:   # simple IoU tracker: same animal in consecutive sampled frames keeps its track id
                tid = next((k for k, last in enumerate(tracks) if iou(last, box) > 0.3), None)
                if tid is None: tracks.append(box); tid = len(tracks) - 1
                else: tracks[tid] = box
            else:
                tid = bi
            from ctpipe.layer1_detect import square_crop
            crop = square_crop(img, box)
            x = tf(crop).unsqueeze(0).to(device)
            heat, logits = cam(x)
            with torch.no_grad():
                lg, f = model(x, return_features=True)
            p = softmax_np((lg / T).float().cpu().numpy())[0]
            feat = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()
            sim = float(knn_similarity(feat, G, gate['k'])[0])
            results.append(dict(fi=fi, t=t, img=img, box=box, det=b['conf'], tid=tid, crop=crop, heat=heat, p=p, sim=sim))
    if not results:
        row = dict.fromkeys(LOG_COLS, '')
        row.update(detection_id=did(h, 'none'), event_id=event, site_id='DET-SITE-D' + hashlib.sha1(SITE_NAME.encode()).hexdigest()[:4].upper(),
                   processed_at_utc=now, captured_at_utc='' if is_vid else captured_at(path), modality='camera',
                   region=CONTINENT_NAME.get(REGION, ''), reported_detection='0', event_count='0', review_status='no_detection',
                   media_id=path.name, model_versions=MODELS, fusion_method='camera only (no paired recording)',
                   explanation=f'MegaDetector found no animal box above {CONF} in this file. This is a measured no-detection, not a sensor failure.',
                   explanation_source='template from recorded fields')
        rows.append(row); continue
    # one row per distinct box (photo) or per track (video, best frame of the track)
    best = {}
    for r in results:
        if r['tid'] not in best or r['p'].max() > best[r['tid']]['p'].max(): best[r['tid']] = r
    # annotated copy of the exact input frame(s) used
    for fi in sorted({r['fi'] for r in best.values()}):
        im = frames[fi][1].copy(); dr = ImageDraw.Draw(im)
        for r in [r for r in best.values() if r['fi'] == fi]:
            lab = classes[int(r['p'].argmax())] if r['sim'] >= gate['threshold'] else 'unknown'
            dr.rectangle(r['box'], outline=(255, 200, 0), width=4)
            dr.text((r['box'][0] + 4, max(0, r['box'][1] - 26)), f"#{r['tid']} {lab}  box {r['det']:.2f} / species {r['p'].max():.2f}",
                    fill=(255, 200, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        im.save(ev / f'annotated_f{fi}.jpg', quality=90)
    for tid, r in sorted(best.items()):
        k = int(r['p'].argmax()); pred, conf = classes[k], float(r['p'][k])
        known = r['sim'] >= gate['threshold']
        st, rtext = range_check(pred) if known else (None, 'range not checked for an unknown animal')
        review = 'needs_review' if (not known or st == 'implausible') else 'accepted'
        r['crop'].save(ev / f'crop_{tid}.jpg', quality=92)
        PILImage.fromarray((overlay(r['crop'], r['heat'], r['heat'].shape[0]) * 255).astype(np.uint8)).save(ev / f'gradcam_{tid}.jpg', quality=90)
        text = [f'MegaDetector box score {r["det"]:.2f} locates an animal; the species classifier favours {pred} (calibrated probability {conf:.2f}).',
                (f'Similarity to the 5 nearest training crops {r["sim"]:.2f} is above the {gate["threshold"]:.2f} gate, so it is treated as a known species.' if known else
                 f'Similarity to the 5 nearest training crops {r["sim"]:.2f} is below the {gate["threshold"]:.2f} gate: unlike the training photos, so it is held as Unknown / Needs review.'),
                'Range check: ' + rtext + '.']
        if st == 'implausible': text.append('The name conflicts with the known range: review the photo before accepting it.')
        if is_vid: text.append(f'Video track #{tid}: best of {sum(x["tid"] == tid for x in results)} sampled frames, shown at {r["t"]} s.')
        row = dict.fromkeys(LOG_COLS, '')
        row.update(detection_id=did(h, tid, r['fi']), event_id=event,
                   site_id='DET-SITE-D' + hashlib.sha1(SITE_NAME.encode()).hexdigest()[:4].upper(),
                   captured_at_utc='' if is_vid else captured_at(path), processed_at_utc=now, modality='camera',
                   region=CONTINENT_NAME.get(REGION, ''), species_id=(SPECIES_IDS.get(pred) or '') if known else '',
                   common_name=COMMON.get(pred, '') if known else 'Unknown', scientific_name=pred.replace('_', ' ').capitalize() if known else '',
                   taxonomy_id=('gbif:%s' % gr.cache.get('key|' + pred)) if known and gr and gr.cache.get('key|' + pred) else '',
                   reported_detection='1', event_count=str(len(best)), track_id=str(tid) if is_vid else '',
                   camera_top_species=pred, box_score='%.4f' % r['det'], camera_score='%.4f' % conf,
                   fusion_method='camera only (no paired recording)', final_score='%.4f' % conf, review_status=review,
                   media_id=path.name, frame_time_s='' if r['t'] is None else str(r['t']), bbox_xyxy_px=json.dumps(r['box']),
                   annotated_image_path=f'evidence/{event}/annotated_f{r["fi"]}.jpg', crop_path=f'evidence/{event}/crop_{tid}.jpg',
                   attribution_path=f'evidence/{event}/gradcam_{tid}.jpg', model_versions=MODELS,
                   explanation=' '.join(text), explanation_source='template from recorded fields')
        rows.append(row)
    print(f'{path.name}: {len(best)} animal(s) -> ' + ', '.join(r2["common_name"] or r2["review_status"] for r2 in rows[-len(best):]))
(OUT / '_frame.jpg').unlink(missing_ok=True)

with open(OUT / 'rows.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=LOG_COLS); w.writeheader(); w.writerows(rows)
bundle = W / 'detection_bundle.zip'
with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob('*'):
        if p.is_file(): z.write(p, p.relative_to(OUT).as_posix())
print(f'{len(rows)} rows -> {bundle} ({bundle.stat().st_size/1e6:.1f} MB)')
for p in sorted((OUT / 'evidence').rglob('annotated_*.jpg'))[:6]:
    display(Image(str(p), width=700))
print('Download: right panel > Output > detection_bundle.zip (or the link below)')
if 'download_link' in globals(): download_link(bundle)
