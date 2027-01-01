"""The contract a forward simulator must satisfy to be driven by the base ensemble."""

from typing import Protocol, runtime_checkable

__all__ = ["ForwardSimulator"]


@runtime_checkable
class ForwardSimulator(Protocol):
    """What :meth:`ensemble.ensemble.BaseEnsemble.calc_prediction` requires of a simulator.

    Two members are required, and they are all that ``isinstance(sim,
    ForwardSimulator)`` checks:

    ``input_dict``
        The parsed simulator section of the config. The ensemble reads
        ``parallel`` (local workers, default 1) and ``hpc`` from it.
    ``run_fwd_sim(state, member_index)``
        Run one realisation. ``state`` maps each state variable to that
        member's values; ``member_index`` is the member's position in the
        ensemble. Return one of

        - a list with one dict per report point, keyed by data type,
        - a ``pandas.DataFrame`` with report points as index and data types
          as columns,
        - ``False`` when the run failed, so the member can be replaced, or
        - ``(output, adjoint)`` when ``compute_adjoints`` is true. The adjoint
          is a frame with the sensitivity of each observed value to the
          state, or, from a simulator in weighted-adjoint mode, a
          ``pandas.Series`` with one gradient per parameter name.

    Members the ensemble looks for with ``hasattr``/``getattr`` and uses only
    when present:

    ``setup_fwd_run(level=...)``
        Called once before each prediction, with the fidelity level.
    ``true_order``
        ``[index_name, index_values]`` used to index the returned records.
    ``datatype``
        Fallback column filter when the observed data has no columns yet.
    ``compute_adjoints``
        Whether ``run_fwd_sim`` returns ``(output, adjoint)``. Default False.
    ``adjoint_weights``
        Weighted-adjoint mode only: a callable ``(output, member_index)``
        that the simulator calls with each member's output to get the
        weights :math:`w`, as a frame laid out like the output. It then
        returns the gradient of :math:`\\sum_i w_i d_i` per parameter. The
        caller sets it; :class:`pipt.ensembles.DataMisfitWeights` gives the
        weights of the data misfit.

    One more is called by a scheme, not by the ensemble; ``lowrankgn`` and ``inla`` require it:

    ``run_vjp(state, weights)``
        Weighted sums of the data's sensitivities to ``state``, at one
        backward sweep each. ``weights`` is a frame of the observed report
        points by data types, each cell the ``(k,)`` weights of that datum in
        the ``k`` sums, or ``None``. Returns ``{variable: (k, n)}``, the
        gradients of the sums with respect to each state variable.

    ``lowrankcg`` requires its transpose as well:

    ``run_jvp(state, directions)``
        The data's first-order change along ``k`` directions of ``state``, at
        one forward (tangent) sweep each. ``directions`` is
        ``{variable: (k, n)}``. Returns a frame of the report points by data
        types, each cell the ``(k,)`` changes of that datum.

    ``inla`` uses one more if the simulator has it:

    ``run_moments(states, weights)``
        For data that are linear in some of the state variables, whose
        Gaussian priors the simulator knows, once the other variables are
        given. ``states`` is a list with the values of those others only, and
        ``weights`` is as in ``run_vjp``. Returns, in the same order, an
        iterable with the mean ``(k,)`` and the covariance ``(k, k)`` of the
        ``k`` weighted sums under those priors, or ``None`` for a state that
        is not possible.

    The ensemble also *assigns* ``redund_sim`` (a backup simulator, or
    ``None``) onto the simulator when it is constructed. The analytical models
    in :mod:`simulator` are the smallest complete examples.
    """

    input_dict: dict

    def run_fwd_sim(self, state, member_index, *args, **kwargs):
        """Run one member; the class docstring lists the accepted return values."""
