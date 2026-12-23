API reference
=============

Mask banks and trees
--------------------

.. autoclass:: cuesam.MaskBank
   :members:

.. autoclass:: cuesam.EsamTree
   :members:

.. automodule:: cuesam.reference
   :members:

Plans
-----

.. autofunction:: cuesam.plan_masks

.. autoclass:: cuesam.EsamPlan
   :members:

.. autoclass:: cuesam.SearchResult

.. autofunction:: cuesam.plan.boxcar_norms

.. autofunction:: cuesam.kurtosis_at

.. autofunction:: cuesam.export_wisdom

.. autofunction:: cuesam.import_wisdom

.. autofunction:: cuesam.forget_wisdom

.. autoclass:: cuesam.kernels.gather.Tuning

Narrowband searches
-------------------

.. autoclass:: cuesam.NarrowbandConfig
   :members:
   :inherited-members:
   :exclude-members: n_time, tsamp, foff, max_drift, min_drift, max_accel, smearing, plan, step, threshold, n_boxcar, rank, kurtosis, pulse_period, pulse_duty, pulse_phases, lines

.. autofunction:: cuesam.narrowband_preset

.. autoclass:: cuesam.NarrowbandSearch
   :members:

.. autofunction:: cuesam.find_hits

hyperseti
---------

.. automodule:: cuesam.hyperseti
   :members:

Dispersed pulse searches
------------------------

.. autoclass:: cuesam.FRBConfig
   :members:
   :inherited-members:
   :exclude-members: n_chan, fch1, foff, tsamp, dm_min, dm_max, max_delay, method, threshold, delay_step, tolerance, pulse_width, quantise, n_boxcar, downsample, k_dm

.. autofunction:: cuesam.frb_preset

.. autoclass:: cuesam.DMPlan
   :members:

.. autoclass:: cuesam.frb.DMStage

.. autoclass:: cuesam.FRBSearch
   :members:

.. autofunction:: cuesam.frb.merge_candidates

.. autofunction:: cuesam.frb.downsample

.. autofunction:: cuesam.normalize_channels

.. autofunction:: cuesam.dispersion_delay

.. autofunction:: cuesam.frb.pulse_sweeps

.. autofunction:: cuesam.frb.tolerance_dms

Signal model and thinning
-------------------------

.. autoclass:: cuesam.Sweeps
   :members:
   :exclude-members: lo, hi, active

.. autofunction:: cuesam.greedy_prune

.. autofunction:: cuesam.greedy_prune_ordered

.. autofunction:: cuesam.snr_recovery

.. autofunction:: cuesam.narrowband.tone_sweeps

Test vectors and benchmarks
---------------------------

.. automodule:: cuesam.testvectors
   :members:

.. automodule:: cuesam.bench
   :members:
   :exclude-members: Case, title, bank, n_shift, output, widths
