jetsam: efficient summation of arbitrary masks on GPUs
======================================================

Searches for faint signals in radio astronomy data often sum the data under many template shapes: the tracks of drifting tones, or
the curves of dispersed pulses. ESAM, published by `Gupta et al. (2024) <https://arxiv.org/abs/2412.10678>`_, computes the partial sums that
such templates share only once. It works for masks of any shape.

``jetsam`` evaluates ESAM on NVIDIA GPUs through CuPy. Its interface follows FFTW: describe the problem, make a plan, and execute the
plan on each block of data.

.. code-block:: python

   import jetsam

   bank = jetsam.MaskBank.from_tracks(starts, widths)     # what to sum
   plan = jetsam.plan_masks(bank, n_shift=65536)          # how to sum it
   y = plan(x)                                            # sum it, for each block of data

.. mermaid::

   flowchart TD
       nb(["<b>NarrowbandConfig</b><br/>drift · acceleration · pulses · lines"])
       frb(["<b>FRBConfig</b><br/>band · DM range · S/N loss"])
       own(["<b>Your own masks</b>"])
       bank["<b>MaskBank</b><br/>starts and 1-D kernels"]
       tree["<b>EsamTree</b><br/>shared partial sums"]
       plan["<b>EsamPlan</b><br/>steps · kernels · tiles"]
       out(["<b>Plane or best mask</b>"])
       nb --> bank
       frb --> bank
       own --> bank
       bank --> tree --> plan
       plan -->|"for each block of data"| out

Two configurations build the masks for common searches:

* :doc:`Narrowband searches <usage/narrowband>` for technosignatures, with straight and curved drift, pulsed beacons and signals with
  several lines. They can :doc:`replace the dedoppler stage of hyperseti <usage/hyperseti>`.
* :doc:`Dispersed pulse searches <usage/frb>` for fast radio bursts and single pulses, with a planner that chooses DM trials from the
  observing band.

The :doc:`quickstart <usage/quickstart>` shows how to install the package and runs an example of each.

.. toctree::
   :maxdepth: 2
   :caption: Usage

   usage/quickstart
   usage/mask_banks
   usage/plans
   usage/narrowband
   usage/frb
   usage/hyperseti
   usage/test_vectors
   usage/benchmarks

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   tutorials/01_drifting_tones
   tutorials/02_fast_radio_bursts

.. toctree::
   :maxdepth: 2
   :caption: Theory of operation

   theory/algorithm
   theory/kernels
   theory/paper_figures

.. toctree::
   :maxdepth: 1
   :caption: Reference

   api
   changelog

Indices
=======

* :ref:`genindex`
* :ref:`search`
