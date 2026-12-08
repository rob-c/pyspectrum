# pyspectrum

Miroslav Morhac's spectrum processing — the algorithms of CERN-ROOT's
`TSpectrum` family — over NumPy arrays, step for step, with no ROOT and no
class layer.

- **Backgrounds** under peaks by iterated clipping (SNIP), 1-D and 2-D:
  `pyspectrum.background`, `pyspectrum.background2`, `pyspectrum.clipping`,
  `pyspectrum.edges`.
- **Smoothing** by a Markov chain over channels: `pyspectrum.markov`,
  `pyspectrum.markov2`.
- **Deconvolution** by Gold's ratio algorithm and Richardson-Lucy, and
  unfolding: `pyspectrum.gold`, `pyspectrum.lucy`, `pyspectrum.unfolding`,
  `pyspectrum.gold2`.
- **Peak search** — the 2-D search with centroiding, and the padding and
  high-resolution passes around it: `pyspectrum.search`,
  `pyspectrum.search2`, `pyspectrum.extend`, `pyspectrum.highres`,
  `pyspectrum.prepare2`.
- **Peak fitting** by Stiefel's oversolvable system and by its 2-D ridge
  variant: `pyspectrum.fit`, `pyspectrum.fit2`, `pyspectrum.fitengine`, and
  the fitting passes around them.
- **Transforms** into the Haar, Walsh, cosine, sine, Fourier and mixed bases,
  with zonal filtering and enhancement: `pyspectrum.transform`,
  `pyspectrum.transform2`, and the passes they are built of.

Every loop the original C++ runs element by element is run here over the whole
array at once, but with every element's arithmetic done in the order the
original does it — a sum added term by term from the same first term, a `/ 6`
where the C++ divides by six — so what comes out is the original's to the last
bit, quirks and all. Where a loop feeds on its own results, it is a Python
loop over Python floats, which are C doubles.

The 1-D engines take and return `float64` arrays. Where the original answers a
bad argument with a message rather than a number, that message is returned as
a `str` for a class layer to pass on. The Landau and Bessel work routes
through `pyrandom`'s `libm` — the C library to the last bit — exactly as the
original's does.

The reference numbers in the tests are what ROOT 6.40.04 printed for the same
spectra, read back to the last bit it wrote.

## Dependencies

NumPy (>= 1.22) and `pyrandom`.

## Install

```bash
pip install -e .          # from this checkout, with the tests
pytest                    # no ROOT needed
```

GPL-3.0-or-later.
