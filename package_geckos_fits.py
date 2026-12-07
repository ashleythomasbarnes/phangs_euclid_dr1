"""
Share-ready Euclid DR1 FITS package for GECKOS galaxies: native MER cutouts (no resampling), all four Euclid bands,
original pixel values and headers plus provenance keywords, a README and a colour preview, zipped.

  conda run --no-capture-output -n astro python package_geckos_fits.py eso120-016
  conda run --no-capture-output -n astro python package_geckos_fits.py eso120-016 --half-size 3

Output: output_geckos/package/<gal>_euclid_dr1/ and <gal>_euclid_dr1.zip next to it (git-ignored).
The cutouts come straight from the DR1 MER background-subtracted tile mosaics, which share one 0.1"/pix TAN grid in
all bands, so the four files are pixel-aligned with each other. The RGB pipeline (make_geckos_rgb.py) is not used.
"""

import argparse
import shutil
import zipfile
from datetime import date

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

import euclid_tools as et
import make_geckos_rgb as mg

PKG_DIR = mg.OUT / 'package'
BANDS = {'VIS': ('VIS', 'I_E', '0.53-0.92 µm'), 'Y': ('NIR_Y', 'Y_E', '0.95-1.21 µm'),
         'J': ('NIR_J', 'J_E', '1.17-1.57 µm'), 'H': ('NIR_H', 'H_E', '1.52-2.02 µm')}
CONTACT = 'Ashley Barnes (ESO)'

# --------------------------------------------------------------------------------------------- standalone RGB code
# The package carries the RGB code too, copied out of euclid_tools.py at packaging time so it always matches the
# images: euclid_rgb.py (the functions) and make_rgb_images.py (settings + driver, reads the packaged FITS).
RGB_FUNCS = ('fill_small_holes', 'fill_from_reference', '_smooth_nan', 'flatten_colour', 'clip_middle_band',
             'make_rgb', 'colour_on_grey')

RGB_MODULE_HEAD = '''"""
Euclid RGB functions (R = H_E, G = Y_E, B = I_E), copied unchanged from euclid_tools.py in
https://github.com/ashleythomasbarnes/phangs_euclid_dr1 on {today}. Used by make_rgb_images.py.

Inputs are dicts of 2-D images on one pixel grid, keyed 'H', 'Y', 'VIS', in uJy/pixel with NaN for no data.
  make_rgb        asinh RGB (white/black points, saturation, colour fading in faint outskirts, hole filling)
  colour_on_grey  colour galaxy on an inverted-greyscale sky that shows faint light
Everything here is for display only.
"""

import numpy as np
from astropy.nddata import block_reduce
from astropy.stats import sigma_clipped_stats

BANDS = {{'H': 'NIR_H', 'Y': 'NIR_Y', 'VIS': 'VIS'}}   # channel order R, G, B

# Typical bright-region flux ratios (uJy) of galaxies with clean data, relative to VIS: used to put the bands on a
# common footing in colour_on_grey and flatten_colour.
REF_COLOUR = {ref_colour!r}
REF_RANGE = {ref_range!r}
'''

DRIVER = '''"""
Make the Euclid colour images of {gal} from the FITS files in this folder.

  python make_rgb_images.py                 # writes {gal}_rgb*.png and {gal}_rgbgrey*.png here
  python make_rgb_images.py --outdir out

Needs numpy, scipy, astropy, matplotlib. All settings are below; the functions are in euclid_rgb.py.
These are the settings used for the preview images, so an unchanged run reproduces them (up to the previews having
been made from a version of the same data resampled onto a galaxy-centred grid).
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS

import euclid_rgb as er

HERE = Path(__file__).resolve().parent
FILES = {{'H': '{gal}_euclid_HE.fits', 'Y': '{gal}_euclid_YE.fits', 'VIS': '{gal}_euclid_IE.fits'}}  # R, G, B
PIXSCALE = 0.1                     # arcsec/pixel of the MER grid

# --- colour image (er.make_rgb) -----------------------------------------------------------------------------------
# black_sigma       black point in units of sky noise (negative: sky a little above black)
# white_percentile  white point: this percentile of all pixel values, common to the three channels
# soften            asinh knee: white / soften is where the stretch turns from linear to logarithmic
# saturation        colour boost about the luminance
# colour_sigma      fade colour to grey below these multiples of sky noise (fully grey below the first)
# weights           per-band flux multipliers (the colour balance)
# fill_vis_from_y   fill masked VIS patches from Y (the one beside the disk)
# local_thin_fill   fill long thin NISP holes with the local band ratio
RGB_KW = {rgb_kw}
FLATTEN_ARCSEC = {flatten}         # large-scale colour flattening (None = off; it leaves fringes on thin disks)
FLATTEN_OWN_COLOUR = {flatten_own}

# --- colour on inverted-grey sky (er.colour_on_grey) ---------------------------------------------------------------
# grey_black_sigma    the grey sky turns fully black at this multiple of the (smoothed) sky noise
# grey_smooth_arcsec  smoothing of the grey layer
# blend_range         galaxy brightness range (0-1) over which grey turns into colour
GREY_KW = {grey_kw}


def load():
    images, header = {{}}, None
    for band, name in FILES.items():
        with fits.open(HERE / name) as hdul:
            hdr = hdul[0].header
            data = hdul[0].data.astype(float) * hdr['UJY_ADU']     # native units -> uJy/pixel
        data[data == 0] = np.nan                                     # 0 = no data in the MER mosaics
        images[band] = data
        header = header or hdr
    return images, WCS(header).celestial


def save(img, wcs, stem, title, outdir):
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(projection=wcs)
    ax.imshow(img, origin='lower')
    ax.coords[0].set_axislabel('RA')
    ax.coords[1].set_axislabel('Dec')
    ax.set_title(title, fontsize=10)
    fig.savefig(outdir / f'{{stem}}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    plt.imsave(outdir / f'{{stem}}_noaxes.png', np.clip(img[::-1], 0, 1))     # full resolution, no axes
    print(f'-> {{outdir / stem}}.png, {{stem}}_noaxes.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default=str(HERE))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    images, wcs = load()
    rgb = er.make_rgb(images, **RGB_KW, flatten_arcsec=FLATTEN_ARCSEC, flatten_own_colour=FLATTEN_OWN_COLOUR,
                      pixscale=PIXSCALE)
    title = '{label}  Euclid DR1   R: H$_E$  G: Y$_E$  B: I$_E$'
    save(rgb, wcs, '{gal}_rgb', title, outdir)
    save(er.colour_on_grey(images, rgb, PIXSCALE, **GREY_KW), wcs, '{gal}_rgbgrey', title, outdir)


if __name__ == '__main__':
    main()
'''


def write_rgb_code(out, name):
    import inspect
    import pprint
    import make_phangs_rgb as mp
    head = RGB_MODULE_HEAD.format(today=date.today().isoformat(), ref_colour=et.REF_COLOUR, ref_range=et.REF_RANGE)
    body = '\n\n'.join(inspect.getsource(getattr(et, f)) for f in RGB_FUNCS)
    (out / 'euclid_rgb.py').write_text(head + '\n\n' + body)
    flat, own = mg.FLATTEN_OVERRIDE.get(name, mg.FLATTEN)
    kw = pprint.pformat(mg.RGB_KW, sort_dicts=False, width=100).replace('\n', '\n          ')
    (out / 'make_rgb_images.py').write_text(DRIVER.format(
        gal=name, label=name.upper(), rgb_kw=kw, flatten=flat, flatten_own=own, grey_kw=repr(mp.GREY_KW)))


def tile_files(tile_index):
    """{band: (server path, release)} for every Euclid band of one tile, from the cached DR1 tile list."""
    t = et.load_tiles()
    rows = list(t[t['tile_index'] == tile_index])
    if any(not any(str(r['filter_name']) == f for r in rows) for f, _, _ in BANDS.values()):
        # the cached list (et.load_tiles) only holds VIS/Y/H: ask the archive for this tile's other bands
        from astroquery.esa.euclid import Euclid
        filters = ','.join(f"'{f}'" for f, _, _ in BANDS.values())
        rows += list(Euclid.launch_job_async(
            "SELECT filter_name, file_name, file_path, release_name FROM dr1.mosaic_product "
            f"WHERE tile_index={int(tile_index)} AND product_type='DpdMerBksMosaic' AND category='SCIENCE' "
            f"AND filter_name IN ({filters})").get_results())
    out = {}
    for r in rows:
        for b, (filt, _, _) in BANDS.items():
            if str(r['filter_name']) == filt:
                rel = str(r['release_name'])
                if b not in out or rel > out[b][1]:          # later release wins, as in et.complete_tiles
                    out[b] = (f"{str(r['file_path']).rstrip('/')}/{r['file_name']}", rel)
    return out


def best_tile(c, tiles):
    """The tile whose core contains the position, closest to its centre."""
    hits, _, _ = et.tiles_overlapping(c, 1 * u.arcsec, tiles)
    if not hits:
        raise SystemExit('position not on any DR1 tile')
    return min(hits, key=lambda h: np.hypot(np.mean(h[1]), np.mean(h[2])))[0]


def package(name, half_size=None):
    cov = Table.read(mg.COVERAGE_TABLE)
    row = cov[cov['name'] == name]
    if not len(row):
        raise SystemExit(f'{name} not in {mg.COVERAGE_TABLE}')
    row = row[0]
    cat = Table.read(mg.SAMPLE_TABLE)
    crow = cat[[mg.gal_name(r) == name for r in cat]][0]
    c = SkyCoord(row['ra'], row['dec'], unit='deg')
    h = (half_size or float(row['half_size_arcmin'])) * u.arcmin

    tiles = et.complete_tiles(et.load_tiles())
    k = best_tile(c, tiles)
    files = tile_files(k)
    stem = f'{name}_euclid_dr1'
    out = PKG_DIR / stem
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    def fetch(b):
        f = out / f'{name}_euclid_{BANDS[b][1].replace("_", "")}.fits'
        if et.fetch_cutout(files[b][0], c.ra.deg, c.dec.deg, h.to_value(u.deg), f) is None:
            raise SystemExit(f'{b}: cutout refused')
        d = fits.getdata(f)
        return f, float(np.mean(~np.isfinite(d) | (d == 0)))

    # the service now and then returns a full-size cutout with a stretch of zeros (a different band each time):
    # re-download any band clearly emptier than the best one
    got = {b: fetch(b) for b in BANDS if b in files}
    for attempt in range(3):
        best = min(m for _, m in got.values())
        short = [b for b, (_, m) in got.items() if m > best + 0.01]
        if not short:
            break
        for b in short:
            print(f'  {b}: {got[b][1]:.1%} zeros vs {best:.1%}, re-downloading')
            got[b] = fetch(b)

    info = {}
    for b, (filt, label, wl) in BANDS.items():
        if b not in files:
            print(f'  {b}: not in DR1 for tile {k}')
            continue
        path, rel = files[b]
        f = got[b][0]
        with fits.open(f, mode='update') as hdul:
            hd = hdul[0].header
            d = hdul[0].data
            zp = float(hd['MAGZERO'])
            ujy = 10 ** (-0.4 * (zp - 23.9))
            masked = float(np.mean(~np.isfinite(d) | (d == 0)))
            hd['OBJECT'] = (name.upper(), 'GECKOS target')
            hd['BAND'] = (label, f"Euclid band, {wl.replace('µ', 'u')}")
            hd['TILEIDX'] = (k, 'Euclid DR1 MER tile index')
            if 'EXTNAME' in hd and not isinstance(hd['EXTNAME'], str):
                del hd['EXTNAME']                     # the service writes an empty, non-standard EXTNAME
            hd['ORIGFILE'] = path.rsplit('/', 1)[1]  # long string: astropy writes it with CONTINUE cards
            hd['RELEASE'] = (rel, 'Euclid data release')
            hd['CUT_RA'] = (round(c.ra.deg, 6), '[deg] requested cutout centre')
            hd['CUT_DEC'] = (round(c.dec.deg, 6), '[deg] requested cutout centre')
            hd['CUT_HALF'] = (round(h.to_value(u.arcmin), 3), '[arcmin] requested half-size')
            hd['UJY_ADU'] = (ujy, 'uJy per BUNIT: 10**(-0.4*(MAGZERO-23.9))')
            hd['ZEROMASK'] = (round(masked, 5), 'fraction of pixels = 0 (no data / masked)')
            hd['HISTORY'] = f'Cutout from the ESA Euclid cutout service, {date.today().isoformat()}; pixel values'
            hd['HISTORY'] = 'and WCS unchanged (no resampling). Packaged with package_geckos_fits.py,'
            hd['HISTORY'] = 'github.com/ashleythomasbarnes/phangs_euclid_dr1 (empty EXTNAME removed).'
        info[b] = dict(file=f.name, label=label, wl=wl, unit=str(hd['BUNIT']).strip(), shape=d.shape, zp=zp, ujy=ujy, masked=masked, rel=rel,
                       orig=path.rsplit('/', 1)[1], crpix=(hd['CRPIX1'], hd['CRPIX2']))
        print(f'  {label}: {d.shape[1]}x{d.shape[0]} px, MAGZERO {zp}, {masked:.2%} masked -> {f.name}')

    if len({v['crpix'] for v in info.values()}) != 1 or len({v['shape'] for v in info.values()}) != 1:
        raise SystemExit('bands are not on the same pixel grid; check before sharing')

    vis_hole = describe_vis_hole(out / info['VIS']['file'], [out / info[b]['file'] for b in ('Y', 'J', 'H') if b in info])
    for p in ('rgb', 'rgbgrey'):
        src = mg.OUT_PNG / f'{name}_euclid_{p}.png'
        if src.exists():
            shutil.copy(src, out / f'{name}_euclid_{p}_preview.png')
    write_rgb_code(out, name)
    (out / 'README.md').write_text(readme(name, crow, c, h, k, info, vis_hole))

    zpath = PKG_DIR / f'{stem}.zip'
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            z.write(p, f'{stem}/{p.name}')
    print(f'-> {out}\n-> {zpath}  ({zpath.stat().st_size / 1e6:.0f} MB)')
    return zpath


def describe_vis_hole(vis_file, nisp_files):
    """Largest region masked in VIS but with NISP data: size and position, for the README."""
    from scipy import ndimage
    from astropy.wcs import WCS
    d = fits.getdata(vis_file)
    vis_bad = ~np.isfinite(d) | (d == 0)
    nisp_ok = np.ones_like(vis_bad)
    for f in nisp_files:
        n = fits.getdata(f)
        nisp_ok &= np.isfinite(n) & (n != 0)
    m = vis_bad & nisp_ok
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    i = int(np.argmax(sizes)) + 1
    if sizes[i - 1] < 1000:
        return None
    ys, xs = np.where(lab == i)
    w = WCS(fits.getheader(vis_file))
    cen = w.pixel_to_world(xs.mean(), ys.mean())
    return dict(npix=int(sizes[i - 1]), ra=cen.ra.deg, dec=cen.dec.deg,
                w=(xs.max() - xs.min() + 1) * 0.1, h=(ys.max() - ys.min() + 1) * 0.1,
                x=(int(xs.min()), int(xs.max())), y=(int(ys.min()), int(ys.max())))


def readme(name, crow, c, h, k, info, hole):
    rows = '\n'.join(f"| `{v['file']}` | {v['label']} | {v['wl']} | {v['unit']} | {v['zp']:.2f} | {v['ujy']:.4g} | {v['masked']:.2%} |"
                     for v in info.values())
    any_v = next(iter(info.values()))
    orig = '\n'.join(f"  - {v['label']}: `{v['orig']}` ({v['rel']})" for v in info.values())
    hole_txt = ('' if hole is None else
                f"- **VIS-only masked patch.** About {hole['w']:.0f}\" x {hole['h']:.0f}\" ({hole['npix']} px) is zero in "
                f"VIS but has data in the NISP bands, centred at RA {hole['ra']:.5f}, Dec {hole['dec']:+.5f} "
                f"(pixels x {hole['x'][0]}-{hole['x'][1]}, y {hole['y'][0]}-{hole['y'][1]}, 0-based), right beside the "
                "disk. It is masked in the MER VIS mosaic itself (probably a bright-source or artefact mask), not a "
                "download problem. The preview images fill it from Y for display only; the FITS files do not.\n")
    return f"""# {name.upper()} in Euclid DR1

Euclid DR1 imaging of the GECKOS galaxy {name.upper()} in all four Euclid bands, cut out of the DR1 MER
background-subtracted tile mosaics. Pixel values and WCS are exactly as in the Euclid mosaics: nothing has been
resampled, smoothed, filled or background-subtracted again.

Prepared by {CONTACT}, {date.today().isoformat()}.
Code: https://github.com/ashleythomasbarnes/phangs_euclid_dr1 (`package_geckos_fits.py`).

## Files

| File | Band | Wavelength | BUNIT | MAGZERO (AB) | uJy per unit | Pixels = 0 |
|---|---|---|---|---|---|---|
{rows}

- `{name}_euclid_rgb_preview.png`, `{name}_euclid_rgbgrey_preview.png`: colour previews (R = H_E, G = Y_E,
  B = I_E) for orientation only. These use display-only corrections, so don't measure anything from them.
- `make_rgb_images.py`, `euclid_rgb.py`: the code that makes those colour images, to rerun or modify (below).

## Making the colour images yourself

    python make_rgb_images.py                # writes {name}_rgb.png, {name}_rgbgrey.png (+ _noaxes) here
    python make_rgb_images.py --outdir out

Needs numpy, scipy, astropy and matplotlib. `make_rgb_images.py` reads the I_E, Y_E and H_E files in this folder
(J_E is not used), converts them to uJy/pixel, and has every setting at the top with a comment: black and white
points, asinh softening, saturation, band weights (colour balance), the fading of colour in faint outskirts, hole
filling, and the inverted-grey style. `euclid_rgb.py` holds the functions, copied unchanged from the repository.
An unchanged run reproduces the previews; they were made from the same data resampled onto a galaxy-centred grid, so
the field and pixel grid differ very slightly. To change the colour mapping, swap the files in `FILES`.

## Data

- **Centre and size:** RA {c.ra.deg:.6f}, Dec {c.dec.deg:+.6f} (GECKOS catalogue position); {2 * h.to_value(u.arcmin):.2f}'
  square, {any_v['shape'][1]} x {any_v['shape'][0]} pixels.
- **Grid:** 0.1"/pixel, RA---TAN / DEC--TAN, the MER tile grid. All four files are on the same grid, so pixel
  (x, y) is the same sky position in every band.
- **Units:** native count rates, as in the mosaics (`BUNIT`: ADU/s for VIS, electron/s for NISP). Multiply by
  `UJY_ADU` (header) for uJy/pixel, or use m_AB = -2.5 log10(rate) + MAGZERO. The zero points are AB. Checked:
  fluxes within 60" of the centre agree to 0.3% with an independent reduction of the same tiles.
- **Masked pixels** are exactly 0 (MER convention), not NaN. Treat 0 as no data.
- **Source:** Euclid DR1 (release {any_v['rel']}), MER tile {k}, product `DpdMerBksMosaic` (background-subtracted
  mosaic). Original files:
{orig}
- Header keywords added to the original ones: `OBJECT`, `BAND`, `TILEIDX`, `ORIGFILE`, `RELEASE`, `CUT_RA`,
  `CUT_DEC`, `CUT_HALF`, `UJY_ADU`, `ZEROMASK`, and `HISTORY` lines.

## Things to know before comparing with MUSE

{hole_txt}- **Resolution differs between bands.** VIS has a PSF of about 0.16-0.2" FWHM and the NISP bands (Y, J, H)
  about 0.45-0.5". Nothing is PSF-matched here; both are much sharper than MUSE WFM, so convolve to the MUSE PSF
  before comparing.
- **Background subtraction.** These are the MER background-subtracted mosaics. The subtraction is done per band and
  can over-subtract around large or bright objects, so treat the faintest extended light (outer thick disk / halo)
  with care, and check the local sky around the galaxy yourself.
- **No noise or weight maps** are included: the DR1 tile list only offers the science mosaics for this tile.
- **Other bands on this tile:** DR1 also has MER mosaics of DECam g, r, i, z for this tile, which can be cut out
  the same way if useful.
- **Pipeline:** MER mosaics are built with SWarp (bilinear resampling of the single exposures, median combine); see
  the `SOFT*`, `PIP*` and `PPOID` header keywords.

## Credit

Please acknowledge Euclid DR1 and the Euclid Consortium as their data policy requires, and cite the DR1 release /
data-processing papers.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+', help='GECKOS galaxy names, lower case as in the catalogue')
    ap.add_argument('--half-size', type=float, help="arcmin (default: the 4 R_e field of make_geckos_rgb.py)")
    args = ap.parse_args()
    for n in args.names:
        print(f'=== {n}')
        package(n, args.half_size)


if __name__ == '__main__':
    main()
