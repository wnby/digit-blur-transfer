"""Render prespecified mixed-condition KMNIST examples at a common grayscale."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kmnist_data import load_dataset
from local_calibration import WIDTHS, split, views, focus, nearest_indices, local_correct
from spectral import power, calibrated_gain, correct, noise_variance


def gallery(output, cache):
    train, _, test, _ = load_dataset(cache)
    source = power(train, "dct")
    ref, ids = split(len(test))
    cw = WIDTHS[np.arange(len(ref))%5]
    ew = WIDTHS[np.arange(len(ids))%5]
    selected = np.array([np.flatnonzero(ew == w)[0] for w in (5,10,15)])
    clean = test[ids[selected]]
    observed = views(clean, ew[selected])
    calibration = views(test[ref], cw)
    near = nearest_indices(focus(calibration),focus(observed),64)
    global_images = correct(observed,"dct",calibrated_gain(source,power(calibration,"dct"),noise_variance(8)))
    local = local_correct(source,calibration,observed,near)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.4,"pdf.fonttype":42})
    fig, axes = plt.subplots(3,4,figsize=(3.3,1.94))
    fig.subplots_adjust(left=.17,right=.995,bottom=.015,top=.87,wspace=.06,hspace=.075)
    for c,(images,title) in enumerate(zip((clean,observed,global_images,local),
                                          ("Clean","Observed","Global","Local"))):
        for r,ax in enumerate(axes[:,c]):
            # Native 28x28 arrays, fixed [0,1] scale, no interpolation or display contrast adjustment.
            ax.imshow(images[r],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(title,pad=2.8,fontsize=7.45)
            if c == 0:
                ax.set_ylabel(f"{ew[selected[r]]}%",labelpad=3,rotation=0,va="center",ha="right")
    fig.savefig(output/"stage2_gallery.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    note = ("# Gallery provenance\n\n"
            "The illustration adapts images from Kuzushiji-MNIST, created by the ROIS-DS Center for "
            "Open Data in the Humanities (CODH) from the Kuzushiji Dataset created by the "
            "National Institute of Japanese Literature and others. The source and this adapted "
            "figure are licensed under [Creative Commons Attribution-ShareAlike 4.0 International]"
            "(https://creativecommons.org/licenses/by-sa/4.0/). [Dataset DOI](https://doi.org/10.20676/00000341).\n\n"
            "The first eligible evaluation image at each of the 5%, 10%, and 15% assigned widths "
            "is shown in row order. Zero-based official test row IDs are "
            + ", ".join(str(int(i)) for i in ids[selected]) + ". The four columns show the original, "
            "reflected heat blur followed by 8-bit rounding, full mixed-pool calibration, and "
            "64-neighbor focus-conditioned calibration. All panels share the native orientation and "
            "fixed grayscale range [0,1]. Rebuild with 'python extension/local_calibration.py gallery'.\n")
    (output/"GALLERY_LICENSE.md").write_text(note,encoding="utf-8")
    print("Gallery official test IDs (5%, 10%, 15%):", ", ".join(str(v) for v in ids[selected]))
