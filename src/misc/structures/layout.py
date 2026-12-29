"""The two layouts every PET array follows: rows of the data vector, rows of the state.

Observed data arrive as a frame with one row per report label (a time, a
date, an index) and one column per data type; a cell holds a scalar or a
vector, or nothing when that type was not observed at that label. Every
matrix the analyses work on -- the observation vector, its variance, the
predicted-data ensemble, the adjoints -- lists those cells in one fixed
order, label-major then type, skipping the empty ones. :class:`DataLayout`
is that order, computed once from the observed frame. Anything built from it
is aligned with anything else built from it by construction, which is what
the frame filters used to promise and could not keep once a cell was empty.

The state is a plain ``(nx, ne)`` array. Its ``{variable: (start, stop)}``
row map used to ride on an ``ndarray`` subclass, copied onto every slice and
view (wrongly) and lost on unpickling. It now lives once, as the ensemble's
``idX`` dictionary, and :class:`StateLayout` gives it the conversions the
boundary needs: one dictionary per variable for saving and QA/QC, one
dictionary per member for the simulator, clipping to the prior's limits, and
the two constructors that build a state, from a dictionary of arrays or from
the prior description.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from misc.sampling import gen_real, random_stream
from misc.structures.structures import PETDataFrame

__all__ = ["DataLayout", "LayoutRow", "StateLayout"]

#: What the prior of a field may take from another state variable, by naming it in place of a number.
LINKABLE = ("variance", "corr_length", "aniso", "angle")


def is_missing(cell) -> bool:
    """Whether a frame cell holds no observation: ``None`` or nothing but NaN."""
    if cell is None:
        return True
    return not np.any(pd.notna(np.atleast_1d(cell)))


@dataclass(frozen=True)
class LayoutRow:
    """One observed cell and the rows it owns: ``[start, stop)``."""

    label: object
    datatype: str
    start: int
    stop: int

    @property
    def size(self) -> int:
        """Number of rows this cell owns."""
        return self.stop - self.start

    @property
    def rows(self) -> slice:
        """The slice of the data vector this cell owns."""
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class DataLayout:
    """The order of the data vector, derived once from the observed frame."""

    rows: tuple
    labels: tuple
    datatypes: tuple
    label_name: object = None

    @classmethod
    def from_frame(cls, frame) -> "DataLayout":
        """Walk ``frame`` label-major then type, as the frame flatten did, skipping empty cells."""
        rows, start = [], 0
        for label in frame.index:
            for datatype in frame.columns:
                cell = frame.loc[label, datatype]
                if is_missing(cell):
                    continue
                size = int(np.size(cell))
                rows.append(LayoutRow(label, datatype, start, start + size))
                start += size
        return cls(tuple(rows), tuple(frame.index), tuple(frame.columns), frame.index.name)

    @property
    def nd(self) -> int:
        """Length of the data vector."""
        return self.rows[-1].stop if self.rows else 0

    def row(self, label, datatype) -> LayoutRow:
        """The row of ``(label, datatype)``; ``KeyError`` when that cell was not observed."""
        for row in self.rows:
            if row.label == label and row.datatype == datatype:
                return row
        raise KeyError(f"no observed cell at ({label!r}, {datatype!r})")

    def row_datatypes(self) -> np.ndarray:
        """The data type of every row of the vector, ``(nd,)``."""
        return np.array([row.datatype for row in self.rows for _ in range(row.size)], dtype=object)

    # ------------------------------------------------------------------
    # Frame -> array
    # ------------------------------------------------------------------
    def vector(self, frame) -> np.ndarray:
        """The observed cells of ``frame`` as an ``(nd,)`` vector, in layout order."""
        out = np.empty(self.nd)
        for row in self.rows:
            out[row.rows] = np.ravel(np.asarray(frame.loc[row.label, row.datatype], dtype=float))
        return out

    def matrix(self, frame, ne) -> np.ndarray:
        """The cells of an ensemble ``frame`` -- ``(ne,)`` or ``(size, ne)`` each -- as ``(nd, ne)``."""
        out = np.empty((self.nd, ne))
        for row in self.rows:
            out[row.rows, :] = np.asarray(frame.loc[row.label, row.datatype], dtype=float).reshape(row.size, ne)
        return out

    # ------------------------------------------------------------------
    # Array -> frame (the view)
    # ------------------------------------------------------------------
    def to_frame(self, values, name=None) -> PETDataFrame:
        """A frame view of ``values`` -- ``(nd,)`` or ``(nd, ne)`` -- with empty cells ``None``.

        Cells come out as the flatten expects them back: a scalar for a
        one-row observation, a vector or an ``(size, ne)`` block otherwise.
        """
        values = np.asarray(values)
        # Assemble cells before constructing the frame: pandas scalar assignment
        # squeezes a one-direction weight vector to a zero-dimensional array.
        columns = {datatype: dict.fromkeys(self.labels) for datatype in self.datatypes}
        for row in self.rows:
            block = values[row.rows]
            if row.size == 1:
                block = float(block[0]) if values.ndim == 1 else block[0]   # a scalar, or its (ne,) ensemble
            columns[row.datatype][row.label] = block
        frame = pd.DataFrame(columns, index=pd.Index(self.labels, name=self.label_name), dtype=object)
        return PETDataFrame.from_pandas(frame, name=name, is_ensemble=values.ndim == 2)


def _named(info):
    """The state variables that the prior description ``info`` names in place of numbers."""
    return {entry for key in LINKABLE for entry in info.get(key, ()) if isinstance(entry, str)}


def prior_links(prior_info) -> dict:
    """The hyperparameters of each prior, ``{variable: {state variables it names}}``."""
    links = {name: _named(info) for name, info in prior_info.items()}
    for name, named in links.items():
        for other in named:
            if other not in prior_info:
                raise ValueError(f"prior_{name} has {other!r} where a number or the name of a state variable belongs.")
            if links[other] or np.size(prior_info[other].get("mean")) > 1:
                raise ValueError(f"prior_{name} names {other!r}, which must be a single number with a prior of its own numbers.")
    return links


def prior_given(info, values) -> dict:
    """The prior description ``info`` with the numbers ``values`` in place of the state variables it names."""
    given = {key: [values[entry] if isinstance(entry, str) else entry for entry in info[key]]
             for key in LINKABLE if key in info}
    bad = {key: entries for key, entries in given.items() if key != "angle" and not np.all(np.asarray(entries) > 0)}
    if bad:
        raise ValueError(f"A prior needs positive numbers, not {bad}: give the hyperparameter `limits` above zero.")
    return {**info, **given}


def _draw_prior(info, ne, rng):
    """``ne`` draws of one variable from its prior."""
    if "values" in info:
        weights = np.ravel(info.get("weights", np.ones(np.size(info["values"]))))
        return rng.choice(np.ravel(info["values"]), size=(1, ne), p=weights / weights.sum())
    limits = info.get("limits")
    if limits is not None and "variance" not in info:
        ends = _gen_real_limits(limits, 0)
        return rng.uniform(ends["lower"], ends["upper"], size=(1, ne))
    return np.vstack([gen_real(mean, cov, ne, rng=rng, limits=None if limits is None else _gen_real_limits(limits, z))
                      for z, (mean, cov) in enumerate(prior_layers(info))])


def prior_layers(info):
    """Yield the mean and (co)variance used to draw each independent PET layer."""
    from geostat.decomp import Cholesky

    if _named(info):
        raise ValueError(f"A prior that names the state variable(s) {sorted(_named(info))} needs the scheme `inla`.")
    mean, var = info['mean'], info['variance']
    nx, ny, nz = info.get('nx', 0), info.get('ny', 0), info.get('nz', 0)
    gridded = bool(nx or ny)
    if not gridded:
        nz = 1
    for z in range(nz):
        if not gridded and len(mean) > 1:
            cov = np.full(len(mean), var[z])
        elif gridded and len(mean) > 1:
            cov = Cholesky().gen_cov2d(
                x_size=nx, y_size=ny, variance=var[z], var_range=info['corr_length'][z],
                aspect=info['aniso'][z], angle=info['angle'][z], var_type=info['vario'][z],
            )
        else:
            cov = np.array(var[z])
        yield mean[int(z * (len(mean) / nz)):int((z + 1) * (len(mean) / nz))], cov


def _gen_real_limits(limits, layer):
    """Translate a prior's ``limits`` entry into what ``gen_real`` expects.

    Configs give ``limits`` as a single ``[lower, upper]`` pair -- the form
    the update-step clipping and :func:`limit_state` also read -- while
    ``gen_real`` wants a ``{'lower': ..., 'upper': ...}`` mapping. A per-layer
    list of either form is accepted too, for a prior that bounds its layers
    differently.
    """
    if isinstance(limits, dict):
        entry = limits
    elif isinstance(limits[0], (list, tuple, dict)):
        entry = limits[layer]
    else:
        entry = limits
    if isinstance(entry, dict):
        return entry
    lower, upper = entry
    return {'lower': lower, 'upper': upper}


@dataclass(frozen=True)
class StateLayout:
    """Row ranges of the state variables in an ``(nx, ne)`` state matrix, in stacking order."""

    indices: dict

    @property
    def nx(self) -> int:
        """Number of state rows."""
        return max((stop for _, stop in self.indices.values()), default=0)

    @property
    def variables(self) -> tuple:
        """Variable names in stacking order."""
        return tuple(self.indices)

    def rows(self, name) -> slice:
        """The row slice of variable ``name``."""
        start, stop = self.indices[name]
        return slice(start, stop)

    # ------------------------------------------------------------------
    # Constructors: a state matrix and its layout
    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, member, ne=None):
        """Stack ``{variable: (n, ne) array}`` into a state matrix; returns ``(matrix, layout)``.

        With ``ne`` given, only the first ``ne`` columns of each array are used.
        """
        if len(member) == 0:
            raise ValueError('member must not be empty')
        running, indices, parts = 0, {}, []
        for key, values in member.items():
            values = np.asarray(values) if ne is None else np.asarray(values)[:, :int(ne)]
            indices[key] = (running, running + values.shape[0])
            running += values.shape[0]
            parts.append(values)
        return np.concatenate(parts), cls(indices)

    @classmethod
    def from_prior_info(cls, prior_info, ne, rng=None, save=True):
        """Draw a prior ensemble from the prior description; returns ``(matrix, layout)``.

        Parameters
        ----------
        prior_info : dict
            Per variable: ``mean``, ``variance`` (per layer), the grid size
            ``nx``/``ny``/``nz`` and, for fields, the covariance description.
            A variable without a grid is drawn as independent scalars, one per
            entry of its ``mean``, each of the given variance. A number with
            ``limits`` and no variance is uniform between them, and one with
            ``values`` takes one of these, with the probabilities ``weights``.
            Where the covariance description names another variable, each
            member's own draw of that variable is used.
        ne : int
            Number of members.
        rng : RandomState-like, optional
            The stream to draw from; the global one by default.
        save : bool, optional
            Write the prior to ``prior_ensemble.npz`` (default True).
        """
        rng = random_stream() if rng is None else rng
        links, drawn = prior_links(prior_info), {}
        named = set().union(*links.values())
        for name in sorted(prior_info, key=lambda name: name not in named):  # what others need first
            info = prior_info[name]
            if links[name]:
                drawn[name] = np.hstack([
                    _draw_prior(prior_given(info, {other: drawn[other][0, n] for other in links[name]}), 1, rng)
                    for n in range(ne)])
            else:
                drawn[name] = _draw_prior(info, ne, rng)
        enX, layout = cls.from_dict({name: drawn[name] for name in prior_info})
        if save:
            np.savez('prior_ensemble.npz', **layout.to_dict(enX))
        return enX, layout

    # ------------------------------------------------------------------
    # Conversions at the boundary
    # ------------------------------------------------------------------
    def to_dict(self, matrix) -> dict:
        """``{variable: rows}`` views of ``matrix``."""
        array = np.asarray(matrix)
        return {key: array[start:stop] for key, (start, stop) in self.indices.items()}

    def member_dicts(self, matrix) -> list:
        """One ``{variable: values}`` per member -- what a simulator takes."""
        array = np.asarray(matrix)
        if array.ndim == 1:
            array = array[:, np.newaxis]
        slices = {key: array[start:stop] for key, (start, stop) in self.indices.items()}
        return [{key: slices[key][:, n] for key in slices} for n in range(array.shape[1])]

    def clip(self, matrix, limits) -> None:
        """Clip ``matrix`` in place to ``limits``.

        ``limits`` is a ``(lower, upper)`` pair for every variable, a
        ``{variable: (lower, upper)}`` dict, or a list of pairs in stacking
        order; ``None`` bounds are left open.
        """
        array = np.asarray(matrix)
        if isinstance(limits, tuple):
            lb, ub = limits
            if not (lb is None and ub is None):
                np.clip(array, lb, ub, out=array)
        elif isinstance(limits, dict):
            for key, (i, j) in self.indices.items():
                if key in limits:
                    lb, ub = limits[key]
                    if not (lb is None and ub is None):
                        np.clip(array[i:j], lb, ub, out=array[i:j])
        elif isinstance(limits, list):
            for (key, (i, j)), (lb, ub) in zip(self.indices.items(), limits):
                if not (lb is None and ub is None):
                    np.clip(array[i:j], lb, ub, out=array[i:j])
        else:
            raise ValueError("limits must be a tuple, dict, or list")
