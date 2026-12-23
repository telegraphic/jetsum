API reference
=============

Mask banks and trees
--------------------

.. autoclass:: jetsam.MaskBank
   :members:

.. autoclass:: jetsam.EsamTree
   :members:

.. automodule:: jetsam.reference
   :members:

Plans
-----

.. autofunction:: jetsam.plan_masks

.. autoclass:: jetsam.EsamPlan
   :members:

.. autoclass:: jetsam.SearchResult

.. autofunction:: jetsam.plan.boxcar_norms

.. autofunction:: jetsam.kurtosis_at

.. autofunction:: jetsam.export_wisdom

.. autofunction:: jetsam.import_wisdom

.. autofunction:: jetsam.forget_wisdom

.. autoclass:: jetsam.kernels.gather.Tuning

Narrowband searches
-------------------

.. autoclass:: jetsam.NarrowbandConfig
   :members:
   :inherited-members:
   :exclude-members: n_time, tsamp, foff, max_drift, min_drift, max_accel, smearing, plan, step, threshold, n_boxcar, rank, kurtosis, pulse_period, pulse_duty, pulse_phases, lines

.. autofunction:: jetsam.narrowband_preset

.. autoclass:: jetsam.NarrowbandSearch
   :members:

.. autofunction:: jetsam.find_hits

hyperseti
---------

.. automodule:: jetsam.hyperseti
   :members:

Dispersed pulse searches
------------------------

.. autoclass:: jetsam.FRBConfig
   :members:
   :inherited-members:
   :exclude-members: n_chan, fch1, foff, tsamp, dm_min, dm_max, max_delay, method, threshold, delay_step, tolerance, pulse_width, quantise, n_boxcar, downsample, k_dm

.. autofunction:: jetsam.frb_preset

.. autoclass:: jetsam.DMPlan
   :members:

.. autoclass:: jetsam.frb.DMStage

.. autoclass:: jetsam.FRBSearch
   :members:

.. autofunction:: jetsam.frb.merge_candidates

.. autofunction:: jetsam.frb.downsample

.. autofunction:: jetsam.normalize_channels

.. autofunction:: jetsam.dispersion_delay

.. autofunction:: jetsam.frb.pulse_sweeps

.. autofunction:: jetsam.frb.tolerance_dms

Signal model and thinning
-------------------------

.. autoclass:: jetsam.Sweeps
   :members:
   :exclude-members: lo, hi, active

.. autofunction:: jetsam.greedy_prune

.. autofunction:: jetsam.greedy_prune_ordered

.. autofunction:: jetsam.snr_recovery

.. autofunction:: jetsam.narrowband.tone_sweeps

Test vectors and benchmarks
---------------------------

.. automodule:: jetsam.testvectors
   :members:

.. automodule:: jetsam.bench
   :members:
   :exclude-members: Case, title, bank, n_shift, output, widths
