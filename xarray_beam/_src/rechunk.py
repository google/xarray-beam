# Copyright 2021 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rechunking for xarray.Dataset objets."""
import collections
from collections.abc import Iterable, Iterator, Mapping, Sequence
import dataclasses
import itertools
import logging
import math
import textwrap
from typing import Any

import apache_beam as beam
import numpy as np
import xarray
from xarray_beam._src import core
from xarray_beam._src import rechunker_algorithm as algorithm


# pylint: disable=logging-not-lazy
# pylint: disable=logging-fstring-interpolation


def normalize_chunks(
    chunks: Mapping[str, int | tuple[int, ...]],
    dim_sizes: Mapping[str, int],
) -> dict[str, int]:
  """Normalize a dict of chunks."""
  if not chunks.keys() <= dim_sizes.keys():
    raise ValueError(
        'all dimensions used in chunks must also have an indicated size: '
        f'chunks={chunks} vs dim_sizes={dim_sizes}'
    )
  result = {}
  for dim, size in dim_sizes.items():
    if dim not in chunks or chunks[dim] == -1:
      new_chunk_size = size
    elif isinstance(chunks[dim], tuple):
      unique_chunks = set(chunks[dim])  # pyrefly: ignore[bad-argument-type]
      if len(unique_chunks) != 1:
        raise ValueError(
            f'chunks for dimension {dim} are not constant: {unique_chunks}',
        )
      (new_chunk_size,) = unique_chunks
    else:
      new_chunk_size = chunks[dim]
    result[dim] = new_chunk_size
  return result


def rechunking_plan(
    dim_sizes: Mapping[str, int],
    source_chunks: Mapping[str, int],
    target_chunks: Mapping[str, int],
    itemsize: int,
    min_mem: int,
    max_mem: int,
) -> list[list[dict[str, int]]]:
  """Make a rechunking plan."""
  stages = algorithm.multistage_rechunking_plan(
      shape=tuple(dim_sizes.values()),
      source_chunks=tuple(source_chunks[dim] for dim in dim_sizes),
      target_chunks=tuple(target_chunks[dim] for dim in dim_sizes),
      itemsize=itemsize,
      min_mem=min_mem,
      max_mem=max_mem,
  )
  plan = []
  for stage in stages:
    plan.append([dict(zip(dim_sizes.keys(), shapes)) for shapes in stage])
  return plan


def _validate_chunk_grid(inputs, offsets):
  """Check that observed offsets tile each dimension without gaps."""
  sizes = {dim: {} for dim in offsets}
  for key, ds in inputs:
    if key.offsets.keys() != offsets.keys():
      raise ValueError('inconsistent chunk dimensions')
    for dim, start in key.offsets.items():
      if dim not in ds.sizes:
        raise ValueError(f'missing chunk dimension {dim!r}')
      if sizes[dim].setdefault(start, ds.sizes[dim]) != ds.sizes[dim]:
        raise ValueError(f'inconsistent chunk sizes along {dim!r}')
  for dim, starts in offsets.items():
    for left, right in zip(starts, starts[1:]):
      if left + sizes[dim][left] != right:
        raise ValueError(f'expected contiguous chunks along {dim!r}')
  return sizes


def _fill_missing_chunks(nested, offsets, sizes):
  """Fill holes only where other chunks establish the axis geometry."""
  example = next(ds for ds in nested.flat if ds is not None)
  # A lower-dimensional variable can already be present in a sibling
  # chunk. Index it only by the axes it actually depends on.
  axes = {
      name: tuple(i for i, dim in enumerate(offsets) if dim in var.dims)
      for name, var in example.variables.items()
  }
  siblings = collections.defaultdict(dict)
  for index, ds in np.ndenumerate(nested):
    if ds is None:
      continue
    if (
        ds.variables.keys() != example.variables.keys()
        or set(ds.coords) != set(example.coords)
    ):
      raise ValueError('cannot fill chunks with inconsistent variables')
    for name, var in ds.variables.items():
      ref = example.variables[name]
      if var.dims != ref.dims or var.dtype != ref.dtype:
        raise ValueError(f'inconsistent schema for {name!r}')
      if len(axes[name]) < nested.ndim:
        siblings[name][tuple(index[i] for i in axes[name])] = var

  for index, ds in np.ndenumerate(nested):
    if ds is not None:
      continue
    shape = dict(example.sizes)
    for dim, i in zip(offsets, index):
      shape[dim] = sizes[dim][offsets[dim][i]]
    variables = {}
    for name, var in example.variables.items():
      position = tuple(index[i] for i in axes[name])
      if position in siblings[name]:
        variables[name] = siblings[name][position]
      elif name in example.coords:
        raise ValueError(f'cannot infer missing coordinate {name!r}')
      elif var.dtype.kind not in 'fc':
        raise ValueError(f'cannot fill {name!r} of dtype {var.dtype} with NaN')
      else:
        data = np.full(tuple(shape[d] for d in var.dims), np.nan, var.dtype)
        variables[name] = xarray.Variable(var.dims, data, attrs=var.attrs)
    nested[index] = xarray.Dataset(variables, attrs=example.attrs).set_coords(
        list(example.coords)
    )


def _consolidate_chunks_in_var_group(
    inputs: Sequence[tuple[core.Key, xarray.Dataset]],
    combine_kwargs: Mapping[str, Any] | None,
    fill_missing: bool = False,
) -> tuple[core.Key, xarray.Dataset]:
  """Consolidate chunks across offsets with identical vars."""
  unique_offsets = collections.defaultdict(set)
  unique_var_groups = set()
  for key, chunk in inputs:
    for dim, offset in key.offsets.items():
      unique_offsets[dim].add(offset)
    unique_var_groups.add(key.vars)

  if len(unique_var_groups) != 1:
    raise ValueError(
        f'expected exactly one unique var group, got {unique_var_groups}'
    )
  (cur_vars,) = unique_var_groups

  offsets = {k: sorted(v) for k, v in unique_offsets.items()}
  combined_offsets = {k: v[0] for k, v in offsets.items()}
  combined_key = core.Key(combined_offsets, cur_vars)

  # Consolidate inputs in a single xarray.Dataset.
  # `inputs` is a flat list like `[(k_00, ds_00), (k_01, ds_01), ...]` where
  # `k_ij` is a Key giving the (multi-dimensional) index of `ds_ij` in a
  # virtual larger Dataset.
  # Now we want to actually concatenate along all those dimensions, e.g., the
  # equivalent of building a large matrix out of sub-matrices:
  #       ⌈[x_00 x_01] ...⌉   ⌈x_00 x_01 ...⌉
  #   X = |[x_10 x_11] ...| = |x_10 x_11 ...|
  #       |[x_20 x_21] ...|   |x_20 x_21 ...|
  #       ⌊    ...     ...⌋   ⌊ ...  ... ...⌋
  # In NumPy, this would be done with `np.block()`.
  offset_index = core.compute_offset_index(offsets)
  shape = [len(v) for v in offsets.values()]
  nested_array = np.empty(dtype=object, shape=shape)
  missing = math.prod(shape) != len(inputs)
  if missing and not fill_missing:
    raise ValueError(
        f'some expected chunks are missing for vars={cur_vars} '
        f'shape: {shape} len(inputs): {len(inputs)}'
    )

  if fill_missing:
    sizes = _validate_chunk_grid(inputs, offsets)
  for key, chunk in inputs:
    nested_key = tuple(offset_index[dim][key.offsets[dim]] for dim in offsets)
    assert nested_array[nested_key] is None
    nested_array[nested_key] = chunk

  if fill_missing and missing:
    _fill_missing_chunks(nested_array, offsets, sizes)

  kwargs = dict(
      data_vars='minimal',
      coords='minimal',
      join='exact',
      combine_attrs='override',
  )
  if missing:
    # Verify overlapping lower-dimensional variables even if xarray's
    # default changes to compat='override'.
    kwargs['compat'] = 'no_conflicts'
  if combine_kwargs is not None:
    kwargs.update(combine_kwargs)

  try:
    combined_dataset = xarray.combine_nested(  # pyrefly: ignore[no-matching-overload]
        nested_array.tolist(), concat_dim=list(offsets), **kwargs
    )
    return combined_key, combined_dataset
  except (ValueError, xarray.MergeError) as original_error:
    summaries = []
    for axis, dim in enumerate(offsets):
      repr_string = '\n'.join(
          repr(ds) for ds in nested_array[(0,) * axis + (slice(2),)].tolist()
      )
      if nested_array.shape[axis] > 2:
        repr_string += '\n...'
      repr_string = textwrap.indent(repr_string, prefix='  ')
      summaries.append(
          f'Leading datasets along dimension {dim!r}:\n{repr_string}'
      )
    summaries_str = '\n'.join(summaries)
    raise ValueError(
        f'combining nested dataset chunks for vars={cur_vars} with '
        f'offsets={offsets} failed.\n'
        + summaries_str
    ) from original_error


@core.export
def consolidate_chunks(
    inputs: Iterable[tuple[core.Key, xarray.Dataset]],
    combine_kwargs: Mapping[str, Any] | None = None,
    *,
    fill_missing: bool = False,
) -> Iterable[tuple[core.Key, xarray.Dataset]]:
  """Consolidate chunks across offsets into (Key, Dataset) pairs.

  With fill_missing=True, fill missing combinations of observed offsets
  with NaN for floating-point and complex variables. Each axis offset must
  occur in at least one chunk. Entirely absent outer slices cannot be
  inferred. Coordinates must be available from other chunks.
  """
  inputs = list(inputs)
  keys = [key for key, _ in inputs]
  if len(set(keys)) < len(keys):
    raise ValueError(f'chunk keys are not unique: {keys}')

  # Group chunks by variable groups and combine offsets to validate inputs.
  inputs_by_vars = collections.defaultdict(list)
  combined_offsets_by_dim = collections.defaultdict(set)
  combined_offsets_by_vars = collections.defaultdict(set)
  for key, chunk in inputs:
    inputs_by_vars[key.vars].append((key, chunk))
    for dim, offset in key.offsets.items():
      combined_offsets_by_dim[dim].add(offset)
      combined_offsets_by_vars[(key.vars, dim)].add(offset)

  # All var groups need to have the exact same set of offsets on common
  # dimensions.
  for (cur_vars, dim), offsets in combined_offsets_by_vars.items():
    if offsets != combined_offsets_by_dim[dim]:
      raise ValueError(f'some expected chunks are missing for vars={cur_vars}')

  for cur_vars, cur_inputs in inputs_by_vars.items():
    combined_key, combined_dataset = _consolidate_chunks_in_var_group(
        cur_inputs, combine_kwargs, fill_missing
    )
    yield combined_key, combined_dataset


@core.export
def consolidate_variables(
    inputs: Iterable[tuple[core.Key, xarray.Dataset]],
    merge_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[tuple[core.Key, xarray.Dataset]]:
  """Consolidate chunks across distinct variables into (Key, Dataset) pairs."""
  kwargs = dict(
      compat='equals',
      join='exact',
      combine_attrs='override',
  )
  if merge_kwargs is not None:
    kwargs.update(merge_kwargs)

  chunks_by_offsets = collections.defaultdict(list)
  for key, chunk in inputs:
    chunks_by_offsets[key.offsets].append(chunk)

  for offsets, chunks in chunks_by_offsets.items():
    all_vars = [set(chunk.keys()) for chunk in chunks]
    new_vars = set.union(*all_vars)
    if len(new_vars) != sum(map(len, all_vars)):
      raise ValueError(
          f'cannot merge chunks with overlapping variables: {all_vars}'
      )
    key = core.Key(offsets, new_vars)

    try:
      dataset = xarray.merge(chunks, **kwargs)  # pyrefly: ignore[no-matching-overload]
    except (ValueError, xarray.MergeError) as original_error:
      repr_string = '\n'.join(repr(ds) for ds in chunks[:2])
      if len(chunks) > 2:
        repr_string += '\n...'
      repr_string = textwrap.indent(repr_string, prefix='  ')
      raise ValueError(
          f'merging dataset chunks with variables {all_vars} failed.\n'
          + repr_string
      ) from original_error
    yield key, dataset


@core.export
def consolidate_fully(
    inputs: Iterable[tuple[core.Key, xarray.Dataset]],
    *,
    merge_kwargs: Mapping[str, Any] | None = None,
    combine_kwargs: Mapping[str, Any] | None = None,
) -> tuple[core.Key, xarray.Dataset]:
  """Consolidate chunks via merge/concat into a single (Key, Dataset) pair."""
  concatenated_chunks = []
  combined_offsets = {}
  combined_vars = set()
  for key, chunk in consolidate_chunks(inputs, combine_kwargs):
    # We expect all chunks to be fully combined in all dimensions and all chunks
    # to have the same offset (in each dimension).  The chunks from
    # consolidate_chunks() should already have this property but we explicitly
    # check it here again in case consolidate_chunks changes.
    for dim, offset in key.offsets.items():
      if dim in combined_offsets and combined_offsets[dim] != offset:
        raise ValueError(
            'consolidating chunks fully failed because '
            f'chunk\n{chunk}\n has offsets {key.offsets} '
            f'that differ from {combined_offsets}'
        )
      combined_offsets[dim] = offset
    concatenated_chunks.append(chunk)
    combined_vars.update(chunk.keys())

  # Merge variables, but unlike consolidate_variables, we merge all chunks and
  # not just chunks per unique key.
  kwargs = dict(
      compat='equals',
      join='exact',
      combine_attrs='override',
  )
  if merge_kwargs is not None:
    kwargs.update(merge_kwargs)

  try:
    dataset = xarray.merge(concatenated_chunks, **kwargs)  # pyrefly: ignore[no-matching-overload]
  except (ValueError, xarray.MergeError) as original_error:
    repr_string = '\n'.join(repr(ds) for ds in concatenated_chunks[:2])
    if len(concatenated_chunks) > 2:
      repr_string += '\n...'
    repr_string = textwrap.indent(repr_string, prefix='  ')
    raise ValueError(
        f'merging dataset chunks with variables {combined_vars} failed.\n'
        + repr_string
    ) from original_error
  return core.Key(combined_offsets, combined_vars), dataset


def _round_chunk_key(
    key: core.Key,
    target_chunks: Mapping[str, int],
) -> core.Key:
  """Round down a chunk-key to offsets corresponding to new chunks."""
  new_offsets = {}
  for dim, offset in key.offsets.items():
    chunk_size = target_chunks.get(dim)
    if chunk_size is None:
      new_offsets[dim] = offset
    elif chunk_size == -1:
      new_offsets[dim] = 0
    else:
      new_offsets[dim] = chunk_size * (offset // chunk_size)
  return key.replace(new_offsets)


@core.export
@dataclasses.dataclass
class ConsolidateChunks(beam.PTransform):
  """Consolidate existing chunks across offsets into bigger chunks.

  Set fill_missing=True to fill holes within each observed output group
  as in consolidate_chunks. Fully absent groups are never synthesized.
  """

  target_chunks: Mapping[str, int]
  fill_missing: bool = False

  def _prepend_chunk_key(self, key, chunk):
    core.inc_counter(self.__class__, 'in-chunks')
    core.inc_counter(self.__class__, 'in-bytes', chunk.nbytes)
    rounded_key = _round_chunk_key(key, self.target_chunks)
    return rounded_key, (key, chunk)

  def _consolidate(self, key, inputs):
    with core.inc_timer_msec(self.__class__, 'consolidate-msec'):
      ((consolidated_key, dataset),) = consolidate_chunks(
          inputs, fill_missing=self.fill_missing
      )
    if self.fill_missing and key != consolidated_key:
      raise ValueError(f'cannot infer leading chunks for {key}')
    assert key == consolidated_key, (key, consolidated_key)
    core.inc_counter(self.__class__, 'out-chunks')
    core.inc_counter(self.__class__, 'out-bytes', dataset.nbytes)
    return consolidated_key, dataset

  def expand(self, pcoll):
    return (
        pcoll
        | 'PrependTempKey' >> beam.MapTuple(self._prepend_chunk_key)
        | 'GroupByTempKeys' >> beam.GroupByKey()
        | 'Consolidate' >> beam.MapTuple(self._consolidate)
    )


@core.export
class ConsolidateVariables(beam.PTransform):
  """Consolidate existing chunks across variables into bigger chunks."""

  # TODO(shoyer): add support for partial consolidation into explicit sets
  # of variables.

  def _prepend_chunk_key(self, key, chunk):
    core.inc_counter(self.__class__, 'in-chunks')
    core.inc_counter(self.__class__, 'in-bytes', chunk.nbytes)
    return key.replace(vars=None), (key, chunk)

  def _consolidate(self, key, inputs):
    with core.inc_timer_msec(self.__class__, 'consolidate-msec'):
      ((consolidated_key, dataset),) = consolidate_variables(inputs)
    assert key.offsets == consolidated_key.offsets, (key, consolidated_key)
    assert key.vars is None
    # TODO(shoyer): consider carefully whether it is better to return key or
    # consolidated_key. They are both valid in the xarray-beam data model -- the
    # difference is whether vars=None or is an explicit set of variables.
    # For now, conservatively return the version of key with vars=None so
    # users don't rely on it.
    core.inc_counter(self.__class__, 'out-chunks')
    core.inc_counter(self.__class__, 'out-bytes', dataset.nbytes)
    return key, dataset

  def expand(self, pcoll):
    return (
        pcoll
        | 'PrependTempKey' >> beam.MapTuple(self._prepend_chunk_key)
        | 'GroupByTempKeys' >> beam.GroupByKey()
        | 'Consolidate' >> beam.MapTuple(self._consolidate)
    )


def _split_chunk_bounds(
    start: int,
    stop: int,
    multiple: int,
) -> list[tuple[int, int]]:
  # pylint: disable=g-doc-args
  # pylint: disable=g-doc-return-or-yield
  """Calculate the size of divided chunks along a dimension.

  Example usage:

    >>> _split_chunk_bounds(0, 10, 3)
    [(0, 3), (3, 6), (6, 9), (9, 10)]
    >>> _split_chunk_bounds(5, 10, 3)
    [(5, 6), (6, 9), (9, 10)]
    >>> _split_chunk_bounds(10, 20, 12)
    [(10, 12), (12, 20)]
  """
  if multiple == -1:
    return [(start, stop)]
  assert start >= 0 and stop > start and multiple > 0, (start, stop, multiple)
  first_multiple = (start // multiple + 1) * multiple
  breaks = list(range(first_multiple, stop, multiple))
  return list(zip([start] + breaks, breaks + [stop]))


@core.export
def split_chunks(
    key: core.Key,
    dataset: xarray.Dataset,
    target_chunks: Mapping[str, int],
) -> Iterator[tuple[core.Key, xarray.Dataset]]:
  """Split a single (Key, xarray.Dataset) pair into many chunks."""
  # This function splits consolidated arrays into blocks of new sizes, e.g.,
  #       ⌈x_00 x_01 ...⌉   ⌈⌈x_00⌉ ⌈x_01⌉ ...⌉
  #   X = |x_10 x_11 ...| = ||x_10| |x_11| ...|
  #       |x_20 x_21 ...|   |⌊x_20⌋ ⌊x_21⌋ ...|
  #       ⌊ ... ...  ...⌋   ⌊  ...    ...  ...⌋
  # and emits them as (Key, xarray.Dataset) pairs.
  all_bounds = []
  for dim, chunk_size in target_chunks.items():
    start = key.offsets.get(dim, 0)
    stop = start + dataset.sizes[dim]
    all_bounds.append(_split_chunk_bounds(start, stop, chunk_size))

  for bounds in itertools.product(*all_bounds):
    new_offsets = dict(key.offsets)
    slices = {}
    for dim, (start, stop) in zip(target_chunks, bounds):
      base = key.offsets.get(dim, 0)
      new_offsets[dim] = start
      slices[dim] = slice(start - base, stop - base)

    new_key = key.replace(new_offsets)
    new_chunk = dataset.isel(slices)
    yield new_key, new_chunk


@core.export
@dataclasses.dataclass
class SplitChunks(beam.PTransform):
  """Split existing chunks into smaller chunks."""

  target_chunks: Mapping[str, int]

  def _split_chunks(
      self, key: core.Key, dataset: xarray.Dataset
  ) -> Iterator[tuple[core.Key, xarray.Dataset]]:
    target_chunks = {
        k: v for k, v in self.target_chunks.items() if k in dataset.dims
    }
    core.inc_counter(self.__class__, 'in-chunks')
    core.inc_counter(self.__class__, 'in-bytes', dataset.nbytes)
    with core.inc_timer_msec(self.__class__, 'split-msec'):
      for new_key, new_dataset in split_chunks(key, dataset, target_chunks):
        yield new_key, new_dataset
        core.inc_counter(self.__class__, 'out-chunks')
        core.inc_counter(self.__class__, 'out-bytes', new_dataset.nbytes)

  def expand(self, pcoll):
    return pcoll | beam.FlatMapTuple(self._split_chunks)


@core.export
def split_variables(
    key: core.Key,
    dataset: xarray.Dataset,
) -> Iterator[tuple[core.Key, xarray.Dataset]]:
  """Split a single (Key, xarray.Dataset) pair into separate variables."""
  # TODO(shoyer): add support for partial splitting, into explicitly provided
  # sets of variables
  for var_name in dataset:
    new_dataset = dataset[[var_name]]
    offsets = {k: v for k, v in key.offsets.items() if k in new_dataset.dims}
    new_key = core.Key(offsets, vars={var_name})  # pyrefly: ignore[bad-argument-type]
    yield new_key, new_dataset


@core.export
@dataclasses.dataclass
class SplitVariables(beam.PTransform):
  """Split existing chunks into a separate chunk per data variable."""

  def _split_variables(
      self, key: core.Key, dataset: xarray.Dataset
  ) -> Iterator[tuple[core.Key, xarray.Dataset]]:
    core.inc_counter(self.__class__, 'in-chunks')
    core.inc_counter(self.__class__, 'in-bytes', dataset.nbytes)
    with core.inc_timer_msec(self.__class__, 'split-msec'):
      for new_key, new_dataset in split_variables(key, dataset):
        yield new_key, new_dataset
        core.inc_counter(self.__class__, 'out-chunks')
        core.inc_counter(self.__class__, 'out-bytes', new_dataset.nbytes)

  def expand(self, pcoll):
    return pcoll | beam.FlatMapTuple(self._split_variables)


@core.export
def in_memory_rechunk(
    inputs: list[tuple[core.Key, xarray.Dataset]],
    target_chunks: Mapping[str, int],
) -> Iterator[tuple[core.Key, xarray.Dataset]]:
  """Rechunk in-memory pairs of (Key, xarray.Dataset)."""
  consolidated = consolidate_chunks(inputs)
  for key, dataset in consolidated:
    yield from split_chunks(key, dataset, target_chunks)


@dataclasses.dataclass
class RechunkStage(beam.PTransform):
  """A single stage of a rechunking pipeline."""

  source_chunks: Mapping[str, int]
  target_chunks: Mapping[str, int]

  def expand(self, pcoll):
    source_values = self.source_chunks.values()
    target_values = self.target_chunks.values()
    if any(t % s for s, t in zip(source_values, target_values)):
      pcoll |= 'Split' >> SplitChunks(self.target_chunks)
    if any(s % t for s, t in zip(source_values, target_values)):
      pcoll |= 'Consolidate' >> ConsolidateChunks(self.target_chunks)
    return pcoll


@core.export
class Rechunk(beam.PTransform):
  """Rechunk to an arbitrary new chunking scheme with bounded memory usage.

  The approach taken here builds on Rechunker [1], but differs in two key ways:

  1. It is performed via collective Beam operations, instead of writing
     intermediates arrays to disk.
  2. It is performed collectively on full xarray.Dataset objects, instead of
     NumPy arrays.

  [1] rechunker.readthedocs.io
  """

  def __init__(
      self,
      dim_sizes: Mapping[str, int],
      source_chunks: Mapping[str, int | tuple[int, ...]],
      target_chunks: Mapping[str, int | tuple[int, ...]],
      itemsize: int,
      min_mem: int | None = None,
      max_mem: int = 2**30,  # 1 GB
  ):
    """Initialize Rechunk().

    Args:
      dim_sizes: size of the full (combined) dataset of all chunks.
      source_chunks: sizes of source chunks. Missing keys or values equal to -1
        indicate "non-chunked" dimensions.
      target_chunks: sizes of target chunks, like `source_keys`. Keys must
        exactly match those found in source_chunks.
      itemsize: approximate number of bytes per xarray.Dataset element, after
        indexing out by all dimensions, e.g., `4 * len(dataset)` for float32
        data or roughly `dataset.nbytes / np.prod(dataset.sizes)`.
      min_mem: minimum memory that a single intermediate chunk must consume.
      max_mem: maximum memory that a single intermediate chunk may consume.
    """
    if source_chunks.keys() != target_chunks.keys():
      raise ValueError(
          'source_chunks and target_chunks have different keys: '
          f'{source_chunks} vs {target_chunks}'
      )
    if min_mem is None:
      min_mem = max_mem // 100
    self.dim_sizes = dim_sizes
    self.source_chunks = normalize_chunks(source_chunks, dim_sizes)
    self.target_chunks = normalize_chunks(target_chunks, dim_sizes)

    if self.source_chunks == self.target_chunks:
      self.stage_in = self.stage_out = []
      logging.info(f'Rechunk with chunks {self.source_chunks} is a no-op')
      return

    plan = rechunking_plan(
        dim_sizes,
        self.source_chunks,
        self.target_chunks,
        itemsize=itemsize,
        min_mem=min_mem,
        max_mem=max_mem,
    )
    plan = (
        [[self.source_chunks, self.source_chunks, plan[0][0]]]
        + plan
        + [[plan[-1][-1], self.target_chunks, self.target_chunks]]
    )
    self.stage_in, (_, *intermediates, _), self.stage_out = zip(*plan)

    logging.info(
        'Rechunking plan:\n'
        + '\n'.join(
            f'Stage{i}: {s} -> {t}'
            for i, (s, t) in enumerate(zip(self.stage_in, self.stage_out))
        )
    )
    min_size = min(
        itemsize * math.prod(chunks.values()) for chunks in intermediates
    )
    logging.info(f'Smallest intermediates have size {min_size:1.3e}')

  def expand(self, pcoll):
    for stage, (in_chunks, out_chunks) in enumerate(
        zip(self.stage_in, self.stage_out)
    ):
      pcoll |= f'Stage{stage}' >> RechunkStage(in_chunks, out_chunks)
    return pcoll
