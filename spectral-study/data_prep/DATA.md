# Dataset provenance

The loader preserves the original row order and training/test membership. All inputs have shape `(n, height, width)`, dtype `float32`, and greater values for stronger foreground ink. Labels are the integers 0 through 9. Each source file is checked against a pinned SHA-256 and byte length before parsing. A missing or damaged file can be fetched again. The `SOURCES` mapping in `benchmark_data.py` is the complete machine-readable manifest.

| Dataset | Training rows | Test rows | Shape | Transformation |
| --- | ---: | ---: | --- | --- |
| MNIST | 60,000 | 10,000 | 28 × 28 | Divide the unsigned 8-bit image by 255. |
| USPS | 7,291 | 2,007 | 16 × 16 | Map the LIBSVM floating-point intensities by `(x + 1) / 2`. Subtract 1 from each source class code. |
| OptDigits | 3,823 | 1,797 | 8 × 8 | Divide each integer block count by 16. |

## MNIST

The Google CVDF mirror supplies the four gzip-compressed IDX files used by TensorFlow Datasets. Both the SHA-256 values in TensorFlow Datasets and the MD5 digests listed in torchvision match these downloads. The loader reads the big-endian IDX header, checks the count and image shape, and preserves unsigned pixel values before rescaling. [TFDS dataset catalog](https://www.tensorflow.org/datasets/catalog/mnist) · [TFDS file manifest](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/mnist.txt) · [Torchvision checksums](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)

The Keras documentation credits Yann LeCun and Corinna Cortes and lists CC BY-SA 3.0. For the paper, cite Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, *Gradient-Based Learning Applied to Document Recognition*, Proceedings of the IEEE 86(11), 2278–2324 (1998). [License description](https://keras.io/api/datasets/mnist/) · [Paper](https://doi.org/10.1109/5.726791)

## USPS

The LIBSVM archive distributes separate bzip2 training and test files. Its class codes are 1 through 10. After subtracting one, the per-class counts of both splits agree exactly with the independently published Stanford table. Ordered LIBSVM feature indices are interpreted in row-major order. Intensities remain floating point after the linear mapping. Stanford describes these digits as scanned from envelopes, deslanted and size-normalized. The LIBSVM distribution page does not specify a data license. The loader retrieves the two source files directly. [LIBSVM split and files](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps) · [Stanford data notes and class counts](https://hastie.su.domains/ElemStatLearn/datasets/zip.info.txt) · [Torchvision format and MD5 values](https://github.com/pytorch/vision/blob/main/torchvision/datasets/usps.py)

LIBSVM cites J. J. Hull, *A Database for Handwritten Text Recognition Research*, IEEE Transactions on Pattern Analysis and Machine Intelligence 16(5), 550–554 (1994). Cite the LIBSVM distribution alongside the paper to identify the exact split. [Dataset bibliography](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/ref.html#JJH94a) · [Paper](https://doi.org/10.1109/34.291440)

## OptDigits

The UCI distribution provides the official writer-disjoint split, with 30 training writers and 13 different test writers. Each cell is the foreground pixel count in a nonoverlapping 4 × 4 block of a normalized 32 × 32 binary bitmap. The experiments use the resulting 8 × 8 block-count arrays. UCI lists the data under CC BY 4.0. Cite E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository (1998). [UCI entry, citation, and license](https://doi.org/10.24432/C50P49) · [Original data notes](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.names)
