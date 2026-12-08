"""Miroslav Morhac's spectrum processing - the ``TSpectrum`` family's algorithms - step for step.

Backgrounds under peaks are estimated by clipping (SNIP), spectra are smoothed
by a Markov chain, peaks sharpened by Gold's and Richardson-Lucy's
deconvolution, found in what that leaves and fitted, and spectra transformed
into Haar, Walsh, cosine, Fourier and the other bases. These modules are those
algorithms over NumPy arrays of ``float64``, the C++'s ``Double_t``: each loop
the original runs element by element is run here over the whole array at once,
but with every element's arithmetic done in the order the original does it - a
sum added term by term from the same first term, a ``/ 6`` where the C++
divides by six - so that what comes out is the original's to the last bit,
quirks and all. Where a loop feeds on its own results, it is a Python loop over
Python floats, which are C doubles.

The 1-D algorithms are in :mod:`pyspectrum.background`, :mod:`pyspectrum.gold`,
:mod:`pyspectrum.lucy`, :mod:`pyspectrum.markov`, :mod:`pyspectrum.search`,
:mod:`pyspectrum.fit` and :mod:`pyspectrum.transform`; the 2-D ones, marked
``2``, in :mod:`pyspectrum.background2`, :mod:`pyspectrum.gold2`,
:mod:`pyspectrum.markov2` and :mod:`pyspectrum.search2`. There is no class
layer here: an engine takes arrays and returns arrays, and where the original
answers a bad argument with a message rather than a number, that message is
returned as a ``str`` for the class layer to pass on.
"""
