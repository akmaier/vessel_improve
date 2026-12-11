#!/usr/bin/env python3
"""Download the approved open vessel datasets to /cluster/shared_dataset/vessels.

Approved by Andreas (2026-11-22): plan.md section 5, items 3-12 (plus 1-2 handled elsewhere).
For each archive: download (curl, TLS verified, resumable), check the source checksum where
the source publishes one, record sha256, test the archive, extract, count files, write README.md.
Archives are kept in <dataset>/archive/ so they can be re-verified. Permissions: dirs 755, files 644.
Usage: vessel_dl.py [DATASET ...]   (default: all)
"""
import hashlib, json, os, subprocess, sys, datetime, shutil

ROOT = "/cluster/shared_dataset/vessels"
CA = os.path.expanduser("~/.vessel_dl/ca-plus-sslcom.pem")  # system roots + SSL.com intermediate (STARE serves an incomplete chain)
TODAY = datetime.date.today().isoformat()
UA = "Mozilla/5.0 (X11; Linux x86_64) LME-research-download"
RESTRICTED = ("**Use restriction (group policy):** use is restricted to non-commercial research within the "
              "group (i5mit); the data are **not to be redistributed**.")

def log(*a):
    print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)

def run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw)

def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def fetch(url, dest, md5=None, cacert=None):
    if os.path.exists(dest) and md5 and digest(dest, "md5") == md5:
        log("  already present, md5 OK:", os.path.basename(dest)); return
    part = dest + ".part"
    cmd = ["curl", "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "15", "-C", "-",
           "-A", UA, "-o", part, url]
    if cacert:
        cmd[1:1] = ["--cacert", cacert]
    for attempt in range(3):
        try:
            run(cmd); break
        except subprocess.CalledProcessError as e:
            log("  curl failed (attempt", attempt + 1, "):", e.stderr.strip()[:300])
            if attempt == 2: raise
    if md5:
        got = digest(part, "md5")
        if got != md5:
            os.remove(part)
            raise RuntimeError(f"md5 mismatch for {url}: got {got}, expected {md5}")
    os.replace(part, dest)

def test_and_extract(archive, outdir):
    name = archive.lower()
    os.makedirs(outdir, exist_ok=True)
    if name.endswith(".zip"):
        r = run(["unzip", "-tq", archive]); assert "No errors detected" in r.stdout, r.stdout; test = "unzip -t: no errors"
        run(["unzip", "-q", "-o", archive, "-d", outdir])
    elif name.endswith(".tar"):
        run(["tar", "-tf", archive]); test = "tar -tf OK"
        run(["tar", "-xf", archive, "-C", outdir])
    else:
        raise ValueError(archive)
    return test

def tree_stats(path, exclude=("archive",)):
    n, size = 0, 0
    for dp, dn, fn in os.walk(path):
        rel = os.path.relpath(dp, path).split(os.sep)[0]
        if rel in exclude: continue
        if ".git" in dp.split(os.sep): continue
        for f in fn:
            if f == "README.md" and dp == path: continue
            n += 1; size += os.path.getsize(os.path.join(dp, f))
    return n, size

def fix_perms(path):
    for dp, dn, fn in os.walk(path):
        os.chmod(dp, 0o755)
        for f in fn:
            p = os.path.join(dp, f)
            if not os.path.islink(p): os.chmod(p, 0o644)

def human(b):
    for u in ["B", "KB", "MB", "GB"]:
        if b < 1024 or u == "GB": return f"{b:.1f} {u}" if u != "B" else f"{b} B"
        b /= 1024

def write_readme(d, spec, archives, extra_lines=()):
    n, size = tree_stats(d)
    lines = [f"# {spec['title']}", "",
             f"- **Modality:** {spec['modality']}",
             f"- **Labels:** {spec['labels']}",
             f"- **Official source:** {spec['source']}",
             f"- **Licence:** {spec['licence']}"]
    if spec.get("restricted"): lines.append(f"- {RESTRICTED}")
    lines += [f"- **Downloaded:** {TODAY}, directly on the LME cluster (lme242) by Andreas Maier's request "
              f"(vessel_improve project, git5.cs.fau.de/maier/vessel_improve).",
              f"- **Contents after extraction (excluding `archive/` and this README):** {n} files, {human(size)} "
              f"({size} bytes).", "", "## Archives", "",
              "| file | bytes | sha256 | source checksum | archive test |", "|---|---|---|---|---|"]
    for a in archives:
        lines.append(f"| `{a['name']}` | {a['bytes']} | `{a['sha256']}` | {a.get('srcsum','none published')} | {a.get('test','-')} |")
    lines += ["", "Original archives are kept in `archive/` for re-verification "
              "(`sha256sum -c` against the table above).", ""]
    lines += list(extra_lines)
    lines += ["## Citation", "", spec["citation"], ""]
    with open(os.path.join(d, "README.md"), "w") as f:
        f.write("\n".join(lines))
    return n, size

def do_archives(key, spec):
    d = os.path.join(ROOT, key); arch = os.path.join(d, "archive"); os.makedirs(arch, exist_ok=True)
    recs = []
    for f in spec["files"]:
        dest = os.path.join(arch, f["name"])
        log(" fetch", f["name"])
        fetch(f["url"], dest, md5=f.get("md5"), cacert=f.get("cacert"))
        rec = {"name": f["name"], "bytes": os.path.getsize(dest), "sha256": digest(dest, "sha256"),
               "srcsum": f"md5 `{f['md5']}` OK" if f.get("md5") else "none published"}
        rec["test"] = test_and_extract(dest, os.path.join(d, "data"))
        log("  ", rec["name"], rec["bytes"], rec["sha256"][:16], rec["test"])
        recs.append(rec)
    return d, recs

# ---------------------------------------------------------------- dataset specs
STARE_BASE = "https://cecas.clemson.edu/~ahoover/stare/probing/"
SPECS = {
 "HRF": dict(
   title="HRF — High-Resolution Fundus Image Database (segmentation set)",
   modality="colour fundus photography, 3504 × 2336",
   labels="binary manual vessel segmentation for all 45 images (15 healthy, 15 diabetic retinopathy, 15 glaucoma); FOV masks",
   source="https://www5.cs.fau.de/research/data/fundus-images/",
   licence='"The database can be used freely for research purposes. We release it under Creative Commons 4.0 '
           'Attribution License." (official page) — https://creativecommons.org/licenses/by/4.0/',
   citation="Budai A, Bock R, Maier A, Hornegger J, Michelson G. Robust Vessel Segmentation in Fundus Images. "
            "International Journal of Biomedical Imaging 2013:1–11. doi:10.1155/2013/154860",
   files=[dict(name="all.zip", url="https://www5.cs.fau.de/fileadmin/research/datasets/fundus-images/all.zip")]),
 "STARE": dict(
   title="STARE — vessel network segmentation subset",
   modality="colour fundus photography, 20 images, PPM (gzip-compressed inside the tars)",
   labels="two manual vessel labelings of all 20 images (Adam Hoover: labels-ah; Valentina Kouznetsova: labels-vk)",
   source="https://cecas.clemson.edu/~ahoover/stare/probing/index.html (project page https://cecas.clemson.edu/~ahoover/stare/)",
   licence="**No licence stated** on the official pages.", restricted=True,
   citation="Hoover A, Kouznetsova V, Goldbaum M. Locating blood vessels in retinal images by piecewise threshold "
            "probing of a matched filter response. IEEE Transactions on Medical Imaging 19(3):203–210, 2000. "
            "doi:10.1109/42.845178",
   files=[dict(name=n, url=STARE_BASE + n, cacert=CA) for n in ("stare-images.tar", "labels-ah.tar", "labels-vk.tar")]),
 "Giarratano_OCTA": dict(
   title="OCTA retinal scans and segmentations (Giarratano et al., PREVENT study)",
   modality="OCT angiography, superficial layer en face, Optovue RTVue-XR Avanti, 3 × 3 mm",
   labels="manual pixel-wise vessel segmentation (rater A)",
   source="https://doi.org/10.7488/ds/2729 (Edinburgh DataShare, https://datashare.ed.ac.uk/handle/10283/3528)",
   licence='"Creative Commons Attribution 4.0 International Public License" (DataCite record) — https://creativecommons.org/licenses/by/4.0/',
   citation="Giarratano Y, Bianchi E, Gray C, Morris A, MacGillivray T, Dhillon B, Bernabeu MO. Automated "
            "Segmentation of Optical Coherence Tomography Angiography Images: Benchmark Data and Clinically "
            "Relevant Metrics. Translational Vision Science & Technology 9(13):5, 2020. doi:10.1167/tvst.9.13.5. "
            "Dataset: doi:10.7488/ds/2729",
   files=[dict(name="original_images.zip", md5="5820408c8fdacfa8266196ca8d67b6b6",
               url="https://datashare.ed.ac.uk/server/api/core/bitstreams/e701f9e4-7d3d-4a21-9dce-51430034c060/content"),
          dict(name="segmented_images.zip", md5="5bf299deba53eec98c77b666ef7007ad",
               url="https://datashare.ed.ac.uk/server/api/core/bitstreams/cdcd75ed-9cb4-4012-9a2a-89d4e2b893a4/content")]),
 "ARCADE": dict(
   title="ARCADE — Automatic Region-based Coronary Artery Disease diagnostics using X-ray angiography imagEs",
   modality="X-ray coronary angiography (Philips Azurion 3, Siemens Artis Zee), 512 × 512 PNG",
   labels="COCO-style polygons: 'syntax' task = coronary segments in 26 SYNTAX classes; 'stenosis' task = stenotic regions",
   source="https://doi.org/10.5281/zenodo.10390295",
   licence="CC0 1.0 (Zenodo record licence `cc-zero`; the data paper: \"All related project data are freely available under a CC0 license.\") — https://creativecommons.org/publicdomain/zero/1.0/",
   citation="Popov M, Amanturdieva A, Zhaksylyk N, Alkanov A, Saniyazbekov A, Aimyshev T, et al. Dataset for "
            "Automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray Angiography Images. "
            "Scientific Data 11:20, 2024. doi:10.1038/s41597-023-02871-z. Dataset: doi:10.5281/zenodo.10390295",
   files=[dict(name="arcade.zip", md5="c5b1973ade06f7dff210f878161e1a76",
               url="https://zenodo.org/api/records/10390295/files/arcade.zip/content")]),
 "DCA1": dict(
   title="DCA1 — Database of X-ray Coronary Angiograms",
   modality="X-ray coronary angiography, 300 × 300 grey-scale PGM",
   labels="expert (cardiologist) vessel ground truth per angiogram (the page says 130 angiograms; the archive is named 134)",
   source="http://personal.cimat.mx:8181/~ivan.cruz/DB_Angiograms.html (plain HTTP only)",
   licence='**No licence stated.** The page says the database was "made accessible for scientific community for '
           'research and comparison purposes" and asks to cite the paper below.', restricted=True,
   citation="Cervantes-Sanchez F, Cruz-Aceves I, Hernandez-Aguirre A, Hernandez-Gonzalez MA, Solorio-Meza SE. "
            "Automatic Segmentation of Coronary Arteries in X-ray Angiograms using Multiscale Analysis and "
            "Artificial Neural Networks. Applied Sciences 9(24):5507, 2019. doi:10.3390/app9245507",
   files=[dict(name="DB_Angiograms_134.zip",
               url="http://personal.cimat.mx:8181/~ivan.cruz/DB_Angiograms_files/DB_Angiograms_134.zip")]),
 "CCM-Seg": dict(
   title="CCM-Seg — Corneal Confocal Microscopy Segmentation Dataset",
   modality="in vivo corneal confocal microscopy, sub-basal nerve plexus; 410 PNG images, 88 participants, 2 sets",
   labels="expert-reviewed pixel-level nerve masks for all 410 images; demographic/clinical data in data.xlsx",
   source="https://doi.org/10.5281/zenodo.18779434",
   licence="CC BY 4.0 (Zenodo record licence `cc-by-4.0`) — https://creativecommons.org/licenses/by/4.0/. "
           "Note: the accompanying article is published under CC BY-NC-ND 4.0; the dataset record says CC BY 4.0.",
   citation="Qiao Q, Cao J, Hou X. An Annotated Corneal Confocal Microscopy Dataset for Nerve Segmentation and "
            "Clinical Characterization. Scientific Data 13:1051, 2026. doi:10.1038/s41597-026-07418-6. "
            "Dataset: doi:10.5281/zenodo.18779434",
   files=[dict(name="Dataset.zip", md5="f486e486ed066e714eb0ecc4e0cd1ae3",
               url="https://zenodo.org/api/records/18779434/files/Dataset.zip/content")]),
 "RAVIR": dict(
   title="RAVIR — Retinal Arteries and Veins in Infrared Reflectance imaging",
   modality="infrared (815 nm) scanning laser ophthalmoscopy, Heidelberg Spectralis, 30°, 768 × 768 PNG",
   labels="artery / vein semantic labels on the training set; test-set labels are held by the challenge server",
   source="https://ravir.grand-challenge.org/data/ (download link on that page: Google Drive file 1ZlZoSStvE9VCRq3bJiGhQH931EF0h3hh)",
   licence='"RAVIR dataset is distributed under Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0) '
           'Licence and may only be used for non-commercial purposes." (official data page) — '
           "https://creativecommons.org/licenses/by-nc-sa/4.0/. The page also requires citing both works below.",
   restricted=True,
   citation="[1] Hatamizadeh A, Hosseini H, Patel N, Choi J, Pole C, Hoeferlin C, Schwartz S, Terzopoulos D. RAVIR: "
            "A Dataset and Methodology for the Semantic Segmentation and Quantitative Analysis of Retinal Arteries "
            "and Veins in Infrared Reflectance Imaging. IEEE Journal of Biomedical and Health Informatics "
            "26(7):3272–3283, 2022. doi:10.1109/JBHI.2022.3163352. [2] Hatamizadeh A. An Artificial Intelligence "
            "Framework for the Automated Segmentation and Quantitative Analysis of Retinal Vasculature. "
            "University of California, Los Angeles, 2020.",
   files=[dict(name="RAVIR_Dataset.zip",
               url="https://drive.usercontent.google.com/download?id=1ZlZoSStvE9VCRq3bJiGhQH931EF0h3hh&export=download&confirm=t")]),
}

def do_rossa():
    key = "ROSSA"; d = os.path.join(ROOT, key); os.makedirs(d, exist_ok=True)
    repo = os.path.join(d, "OCTA-FRNet")
    if not os.path.isdir(os.path.join(repo, ".git")):
        log(" git clone OCTA-FRNet")
        run(["git", "clone", "-q", "https://github.com/nhjydywd/OCTA-FRNet.git", repo])
    commit = run(["git", "-C", repo, "rev-parse", "HEAD"]).stdout.strip()
    fsck = run(["git", "-C", repo, "fsck", "--full"]).returncode == 0
    ds = os.path.join(repo, "dataset", "ROSSA")
    counts = {sub: sum(len(fn) for _, _, fn in os.walk(os.path.join(ds, sub)))
              for sub in sorted(os.listdir(ds)) if os.path.isdir(os.path.join(ds, sub))}
    n, size = tree_stats(ds)
    spec = dict(title="ROSSA — Retinal OCTA Segmentation dataset with Semi-automatic Annotations",
        modality="OCT angiography en face images, 320 × 320 PNG (acquisition device not stated in the paper)",
        labels="vessel masks: 300 manual (train_manual 100, val 100, test 100), 618 semi-automatic with a fine-tuned SAM (train_sam)",
        source="https://github.com/nhjydywd/OCTA-FRNet (dataset in `dataset/ROSSA` of the code repository)",
        licence="The repository carries the MIT License (GitHub licence detection; see `OCTA-FRNet/LICENSE`). "
                "No separate licence is stated for the images and labels.",
        citation="Ning H, Wang C, Chen X, Li S. An Accurate and Efficient Neural Network for OCTA Vessel "
                 "Segmentation and a New Dataset. ICASSP 2024, pp. 1966–1970. doi:10.1109/ICASSP48485.2024.10447708")
    lines = [f"# {spec['title']}", "",
             f"- **Modality:** {spec['modality']}", f"- **Labels:** {spec['labels']}",
             f"- **Official source:** {spec['source']}", f"- **Licence:** {spec['licence']}",
             f"- **Downloaded:** {TODAY}, `git clone` directly on the LME cluster (lme242).",
             f"- **Archive:** none; obtained as a git clone. Commit `{commit}`; `git fsck --full` OK = {fsck} "
             f"(the git object hashes are the integrity check).",
             f"- **Dataset folder** `OCTA-FRNet/dataset/ROSSA`: {n} files, {human(size)} ({size} bytes); "
             f"per subfolder: {json.dumps(counts)}.", "", "## Citation", "", spec["citation"], ""]
    open(os.path.join(d, "README.md"), "w").write("\n".join(lines))
    fix_perms(d)
    return dict(key=key, path=d, files=n, bytes=size, note=f"git commit {commit}")

LAGALI = [("mosaics", 5548315), ("tracings", 5705968), ("key", 5547985)]
def do_lagali():
    key = "Lagali_SBP_mosaics"; d = os.path.join(ROOT, key); os.makedirs(d, exist_ok=True)
    manifest = []
    for sub, art in LAGALI:
        meta = json.loads(run(["curl", "-sS", "--fail", f"https://api.figshare.com/v2/articles/{art}"]).stdout)
        assert meta["license"]["name"] == "CC BY 4.0", meta["license"]
        od = os.path.join(d, "data", sub); os.makedirs(od, exist_ok=True)
        log(f" figshare {art} ({sub}): {len(meta['files'])} files")
        for f in meta["files"]:
            dest = os.path.join(od, f["name"])
            fetch(f["download_url"], dest, md5=f.get("computed_md5") or None)
            manifest.append(f"{f.get('computed_md5')}  data/{sub}/{f['name']}")
    open(os.path.join(d, "MD5SUMS"), "w").write("\n".join(manifest) + "\n")
    msum = hashlib.sha256(open(os.path.join(d, "MD5SUMS"), "rb").read()).hexdigest()
    n, size = tree_stats(d)
    lines = ["# Wide-field corneal sub-basal nerve plexus mosaics (Lagali et al.)", "",
      "- **Modality:** in vivo laser-scanning corneal confocal microscopy, wide-field mosaics, TIFF; healthy subjects and age-matched type 2 diabetes",
      "- **Labels:** manual nerve tracings (NeuronJ `.ndf` files = centrelines, not pixel masks) for a subset of mosaics, in `data/tracings/`",
      "- **Official source:** figshare collection https://doi.org/10.6084/m9.figshare.c.3950197 — items used: "
      "\"Wide field SBP mosaics\" (doi:10.6084/m9.figshare.5548315.v1) → `data/mosaics/`, "
      "\"Manual nerve tracing files\" (doi:10.6084/m9.figshare.5705968.v1) → `data/tracings/`, "
      "\"Key to Mosaic Dataset\" (figshare 5547985) → `data/key/` (29 KB descriptor). "
      "Not downloaded: \"Raw nerve plexus images\" (10.28 GB) and \"Clinical Neuropathy Data\".",
      "- **Licence:** CC BY 4.0 (each figshare item) — https://creativecommons.org/licenses/by/4.0/",
      f"- **Downloaded:** {TODAY}, directly on the LME cluster (lme242).",
      "- **Archives:** none — figshare serves single files. Every file was checked against the md5 that figshare "
      f"publishes (`computed_md5`); all {len(manifest)} matched. The list is in `MD5SUMS` "
      f"(sha256 of MD5SUMS: `{msum}`); re-check with `md5sum -c MD5SUMS`.",
      f"- **Contents:** {n} files, {human(size)} ({size} bytes) including MD5SUMS.", "",
      "## Citation", "",
      "Lagali NS, Allgeier S, Guimarães P, Badian RA, Ruggeri A, Köhler B, et al. Wide-field corneal subbasal nerve "
      "plexus mosaics in age-controlled healthy and type 2 diabetes populations. Scientific Data 5:180075, 2018. "
      "doi:10.1038/sdata.2018.75. Data: doi:10.6084/m9.figshare.c.3950197", ""]
    open(os.path.join(d, "README.md"), "w").write("\n".join(lines))
    fix_perms(d)
    return dict(key=key, path=d, files=n, bytes=size, note=f"{len(manifest)} files md5 OK")

def main(keys):
    os.umask(0o022); os.makedirs(ROOT, exist_ok=True); os.chmod(ROOT, 0o755)
    results = []
    for key in keys:
        log("==", key)
        try:
            if key == "ROSSA": results.append(do_rossa()); continue
            if key == "Lagali_SBP_mosaics": results.append(do_lagali()); continue
            spec = SPECS[key]
            d, recs = do_archives(key, spec)
            n, size = write_readme(d, spec, recs)
            fix_perms(d)
            results.append(dict(key=key, path=d, files=n, bytes=size,
                                note="; ".join(f"{r['name']} sha256 {r['sha256']} ({r['srcsum']}; {r['test']})" for r in recs)))
        except Exception as e:
            log("  FAILED", key, repr(e)[:500])
            results.append(dict(key=key, error=repr(e)[:500]))
    json.dump(results, open(os.path.expanduser(f"~/.vessel_dl/results_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"), "w"), indent=1)
    for r in results: log("RESULT", json.dumps(r))

if __name__ == "__main__":
    allkeys = list(SPECS) + ["ROSSA", "Lagali_SBP_mosaics"]
    main(sys.argv[1:] or allkeys)
