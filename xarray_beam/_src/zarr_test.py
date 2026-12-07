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
import pathlib
import re

from absl.testing import absltest
from absl.testing import parameterized
import apache_beam as beam
import dask.array as da
import numpy as np
import pandas as pd
import xarray
import xarray_beam as xbeam
from xarray_beam._src import test_util
import zarr
from zarr.core import chunk_key_encodings


# pylint: disable=expression-not-assigned
# pylint: disable=pointless-statement


class DatasetToZarrTest(test_util.TestCase):

  def test_open_zarr(self):
    source_ds = xarray.Dataset(
        {'foo': ('x', da.arange(0, 60, 10, chunks=2))},
    )
    temp_dir = self.create_tempdir().full_path
    source_ds.to_zarr(temp_dir)
    roundtripped_ds, chunks = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(roundtripped_ds, source_ds)
    self.assertEqual(roundtripped_ds.chunks, {})
    self.assertEqual(chunks, {'x': 2})

  @parameterized.parameters(dict(zarr_format=2), dict(zarr_format=3))
  def test_open_zarr_unsharded_formats(self, zarr_format):
    """open_zarr infers inner chunk sizes for unsharded Zarr v2 and v3 stores."""
    source_ds = xarray.Dataset(
        {'foo': (('x', 'y'), np.arange(12).reshape(4, 3))},
        coords={'x': np.arange(4), 'y': np.arange(3)},
    )
    temp_dir = self.create_tempdir().full_path
    source_ds.chunk({'x': 2, 'y': 2}).to_zarr(temp_dir, zarr_format=zarr_format)
    roundtripped_ds, chunks = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(roundtripped_ds, source_ds)
    self.assertEqual(roundtripped_ds.chunks, {})
    self.assertEqual(chunks, {'x': 2, 'y': 2})
    self.assertIsNone(roundtripped_ds['foo'].encoding.get('shards'))

  def test_open_zarr_sharded_v3(self):
    """open_zarr infers outer shard sizes while preserving inner chunk encoding."""
    source_ds = xarray.Dataset(
        {
            'foo': (('x', 'y'), np.arange(72).reshape(12, 6)),
            'bar': ('x', np.arange(12)),
        },
        coords={'x': np.arange(12), 'y': np.arange(6)},
        attrs={'title': 'sharded'},
    )
    temp_dir = self.create_tempdir().full_path
    source_ds.to_zarr(
        temp_dir,
        zarr_format=3,
        encoding={
            'foo': {'chunks': (2, 3), 'shards': (6, 6)},
            'bar': {'chunks': (2,), 'shards': (6,)},
        },
    )
    roundtripped_ds, chunks = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(roundtripped_ds, source_ds)
    self.assertEqual(roundtripped_ds.chunks, {})
    self.assertEqual(chunks, {'x': 6, 'y': 6})
    self.assertEqual(roundtripped_ds['foo'].encoding['chunks'], (2, 3))
    self.assertEqual(roundtripped_ds['foo'].encoding['shards'], (6, 6))

    actual_chunks = test_util.EagerPipeline() | xbeam.DatasetToChunks(
        roundtripped_ds, chunks
    )
    expected_chunks = [
        (xbeam.Key({'x': 0, 'y': 0}), source_ds.isel(x=slice(0, 6))),
        (xbeam.Key({'x': 6, 'y': 0}), source_ds.isel(x=slice(6, 12))),
    ]
    self.assertIdenticalChunks(expected_chunks, actual_chunks)

  def test_open_zarr_sharded_v3_partial_end_shard(self):
    """open_zarr handles a trailing partial shard whose length is not a chunk multiple."""
    source_ds = xarray.Dataset(
        {'foo': ('lat', np.arange(721, dtype=np.float32))},
        coords={'lat': np.linspace(-90.0, 90.0, 721)},
    )
    temp_dir = self.create_tempdir().full_path
    source_ds.to_zarr(
        temp_dir,
        zarr_format=3,
        encoding={'foo': {'chunks': (45,), 'shards': (405,)}},
    )
    roundtripped_ds, chunks = xbeam.open_zarr(temp_dir)
    self.assertEqual(chunks, {'lat': 405})
    actual_chunks = test_util.EagerPipeline() | xbeam.DatasetToChunks(
        roundtripped_ds, chunks
    )
    expected_chunks = [
        (xbeam.Key({'lat': 0}), source_ds.isel(lat=slice(0, 405))),
        (xbeam.Key({'lat': 405}), source_ds.isel(lat=slice(405, 721))),
    ]
    self.assertIdenticalChunks(expected_chunks, actual_chunks)
    self.assertEqual(actual_chunks[1][1].sizes['lat'], 316)

  def test_open_zarr_inconsistent_shards(self):
    """open_zarr raises an error when variables have different shard sizes on a dim."""
    source_ds = xarray.Dataset(
        {
            'foo': ('x', np.arange(12)),
            'bar': ('x', np.arange(12)),
        },
    )
    temp_dir = self.create_tempdir().full_path
    source_ds.to_zarr(
        temp_dir,
        zarr_format=3,
        encoding={
            'foo': {'chunks': (2,), 'shards': (4,)},
            'bar': {'chunks': (2,), 'shards': (6,)},
        },
    )
    with self.assertRaisesRegex(
        ValueError,
        "inconsistent chunk sizes on Zarr dataset for dimension 'x': {4, 6}",
    ):
      xbeam.open_zarr(temp_dir)

  def test_open_zarr_mixed_sharded_and_unsharded(self):
    """open_zarr reconciles sharded and unsharded variables with matching outer sizes."""
    source_ds = xarray.Dataset(
        {
            'foo': (('x', 'y'), np.arange(72).reshape(12, 6)),
            'bar': ('x', np.arange(12)),
        },
    )
    temp_dir = self.create_tempdir().full_path
    source_ds.to_zarr(
        temp_dir,
        zarr_format=3,
        encoding={
            'foo': {'chunks': (2, 3), 'shards': (6, 6)},
            'bar': {'chunks': (6,)},
        },
    )
    roundtripped_ds, chunks = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(roundtripped_ds, source_ds)
    self.assertEqual(chunks, {'x': 6, 'y': 6})

  def test_open_zarr_clamps_oversized_shards(self):
    """open_zarr clamps rounded-up shard sizes to dim size for Rechunk."""
    source_ds = xarray.Dataset(
        {
            'foo': ('x', np.arange(19, dtype='int64')),
            'bar': ('x', -np.arange(19, dtype='int64')),
        },
    )
    temp_dir = self.create_tempdir().full_path
    source_ds.to_zarr(
        temp_dir,
        zarr_format=3,
        encoding={
            'foo': {'chunks': (10,), 'shards': (20,)},
            'bar': {'chunks': (15,), 'shards': (30,)},
        },
    )
    roundtripped_ds, chunks = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(roundtripped_ds, source_ds)
    self.assertEqual(chunks, {'x': 19})

    rechunked = (
        test_util.EagerPipeline()
        | xbeam.DatasetToChunks(roundtripped_ds, chunks)
        | xbeam.Rechunk(
            roundtripped_ds.sizes,
            source_chunks=chunks,
            target_chunks={'x': -1},
            itemsize=8,
        )
    )
    self.assertLen(rechunked, 1)
    xarray.testing.assert_identical(rechunked[0][1], source_ds)

  def test_open_zarr_inconsistent(self):
    source_ds = xarray.Dataset(
        {
            'foo': ('x', da.arange(0, 60, 10, chunks=2)),
            'bar': ('x', da.arange(0, 60, 10, chunks=3)),
        },
    )
    temp_dir = self.create_tempdir().full_path
    source_ds.to_zarr(temp_dir)
    with self.assertRaisesRegex(
        ValueError,
        "inconsistent chunk sizes on Zarr dataset for dimension 'x': {2, 3}",
    ):
      xbeam.open_zarr(temp_dir)

  def test_make_template(self):
    source = xarray.Dataset(
        {
            'foo': ('x', np.ones(3)),
            'bar': ('x', np.ones(3)),
        },
    )
    template = xbeam.make_template(source)
    self.assertEqual(list(template.data_vars), ['foo', 'bar'])
    self.assertEqual(template.chunks, {'x': (3,)})
    self.assertEqual(template.sizes, {'x': 3})
    with self.assertRaisesRegex(
        ValueError, 'cannot compute array values of xarray.Dataset objects'
    ):
      template.compute()

  def test_make_template_lazy_vars_on_numpy(self):
    source = xarray.Dataset(
        {
            'foo': ('x', np.ones(3)),
            'bar': ('x', np.ones(3)),
        },
    )
    template = xbeam.make_template(source, lazy_vars={'foo'})
    self.assertEqual(template.foo.chunks, ((3,),))
    self.assertIsNone(template.bar.chunks)

  def test_make_template_lazy_vars_on_dask(self):
    source = xarray.Dataset(
        {
            'foo': ('x', np.ones(3)),
            'bar': ('x', np.ones(3)),
        },
    ).chunk({'x': 2})
    template = xbeam.make_template(source, lazy_vars={'foo'})
    self.assertEqual(template.foo.chunks, ((3,),))  # one chunk
    self.assertIsInstance(template.bar.data, np.ndarray)  # computed

  def test_make_template_from_chunked(self):
    source = xarray.Dataset(
        {
            'foo': ('x', da.ones(3)),
            'bar': ('x', np.ones(3)),
        },
    )
    template = xbeam._src.zarr._make_template_from_chunked(source)
    self.assertEqual(template.foo.chunks, ((3,),))
    self.assertIsNone(template.bar.chunks)

  def test_replace_template_dims_with_coords(self):
    source = xarray.Dataset(
        {'foo': (('x', 'y'), np.zeros((1, 2)))},
        coords={'x': [0], 'y': [10, 20]},
    )
    template = xbeam.make_template(source)
    new_x_coords = pd.date_range('2000-01-01', periods=5)
    new_template = xbeam.replace_template_dims(template, x=new_x_coords)

    self.assertEqual(new_template.sizes, {'x': 5, 'y': 2})
    expected_x_coord = xarray.DataArray(
        new_x_coords, dims='x', coords={'x': new_x_coords}
    )
    xarray.testing.assert_equal(new_template.x, expected_x_coord)
    xarray.testing.assert_equal(new_template.y, source.y)  # Unchanged coord
    self.assertEqual(new_template.foo.shape, (5, 2))
    self.assertIsInstance(new_template.foo.data, da.Array)  # Still lazy

  def test_replace_template_dims_with_size(self):
    source = xarray.Dataset(
        {'foo': (('x', 'y'), np.zeros((1, 2)))},
        coords={'x': [0], 'y': [10, 20]},
    )
    template = xbeam.make_template(source)
    new_template = xbeam.replace_template_dims(template, x=10)

    self.assertEqual(new_template.sizes, {'x': 10, 'y': 2})
    self.assertNotIn(
        'x', new_template.coords
    )  # Coord is dropped when replaced by size
    xarray.testing.assert_equal(new_template.y, source.y)
    self.assertEqual(new_template.foo.shape, (10, 2))
    self.assertIsInstance(new_template.foo.data, da.Array)

  def test_replace_template_dims_multiple(self):
    source = xarray.Dataset(
        {'foo': (('x', 'y'), np.zeros((1, 2)))},
        coords={'x': [0], 'y': [10, 20]},
    )
    template = xbeam.make_template(source)
    new_x_coords = pd.date_range('2000-01-01', periods=5)
    new_template = xbeam.replace_template_dims(template, x=new_x_coords, y=3)

    self.assertEqual(new_template.sizes, {'x': 5, 'y': 3})
    expected_x_coord = xarray.DataArray(
        new_x_coords, dims='x', coords={'x': new_x_coords}
    )
    xarray.testing.assert_equal(new_template.x, expected_x_coord)
    self.assertNotIn('y', new_template.coords)
    self.assertEqual(new_template.foo.shape, (5, 3))
    self.assertIsInstance(new_template.foo.data, da.Array)

  def test_replace_template_dims_multiple_vars(self):
    source = xarray.Dataset(
        {
            'foo': (('x', 'y'), np.zeros((1, 2))),
            'bar': ('x', np.zeros(1)),
            'baz': ('z', np.zeros(3)),  # Unrelated dim
        },
        coords={'x': [0], 'y': [10, 20], 'z': [1, 2, 3]},
    )
    template = xbeam.make_template(source)
    new_template = xbeam.replace_template_dims(template, x=5)

    self.assertEqual(new_template.sizes, {'x': 5, 'y': 2, 'z': 3})
    self.assertNotIn('x', new_template.coords)
    xarray.testing.assert_equal(new_template.y, source.y)
    xarray.testing.assert_equal(new_template.z, source.z)
    self.assertEqual(new_template.foo.shape, (5, 2))
    self.assertEqual(new_template.bar.shape, (5,))
    self.assertEqual(new_template.baz.shape, (3,))  # Unchanged var
    self.assertIsInstance(new_template.foo.data, da.Array)
    self.assertIsInstance(new_template.bar.data, da.Array)
    self.assertIsInstance(new_template.baz.data, da.Array)

  def test_replace_template_dims_multiple_dims_unordered(self):
    source = xarray.Dataset(
        {'foo': (('x', 'y', 'z'), np.zeros((1, 2, 3)))},
        coords={'x': [0], 'y': [10, 20], 'z': [1, 2, 3]},
    )
    template = xbeam.make_template(source)
    new_template = xbeam.replace_template_dims(template, z=4, x=5)

    self.assertEqual(new_template.sizes, {'x': 5, 'y': 2, 'z': 4})
    self.assertEqual(new_template.foo.dims, ('x', 'y', 'z'))

  def test_replace_template_dims_error_on_non_template(self):
    source = xarray.Dataset({'foo': ('x', np.zeros(1))})  # Not a template
    with self.assertRaisesRegex(ValueError, 'is not chunked with Dask'):
      xbeam.replace_template_dims(source, x=5)

  def test_chunks_to_zarr(self):
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
    )
    chunked = dataset.chunk()
    inputs = [
        (xbeam.Key({'x': 0}), dataset),
    ]
    with self.subTest('no template'):
      temp_dir = self.create_tempdir().full_path
      with self.assertWarnsRegex(FutureWarning, 'No template provided'):
        inputs | xbeam.ChunksToZarr(temp_dir, template=None)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
    with self.subTest('with template'):
      temp_dir = self.create_tempdir().full_path
      inputs | xbeam.ChunksToZarr(temp_dir, chunked)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
    with self.subTest('with template and stage_locally=True'):
      temp_dir = self.create_tempdir().full_path
      inputs | xbeam.ChunksToZarr(temp_dir, chunked, stage_locally=True)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
    with self.subTest('with template and needs_setup=False'):
      temp_dir = self.create_tempdir().full_path
      xbeam.setup_zarr(chunked, temp_dir)
      inputs | xbeam.ChunksToZarr(temp_dir, chunked, needs_setup=False)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
    with self.subTest('with zarr_chunks and with template'):
      temp_dir = self.create_tempdir().full_path
      zarr_chunks = {'x': 3}
      inputs | xbeam.ChunksToZarr(temp_dir, chunked, zarr_chunks)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
      self.assertEqual(result.chunks, {'x': (3, 3)})
    with self.subTest('with minus one zarr_chunks'):
      temp_dir = self.create_tempdir().full_path
      zarr_chunks = {'x': -1}
      inputs | xbeam.ChunksToZarr(temp_dir, chunked, zarr_chunks)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
      self.assertEqual(result.chunks, {'x': (6,)})
    with self.subTest('with zarr_chunks and no template'):
      temp_dir = self.create_tempdir().full_path
      zarr_chunks = {'x': 3}
      with self.assertWarnsRegex(FutureWarning, 'No template provided'):
        inputs | xbeam.ChunksToZarr(
            temp_dir, template=None, zarr_chunks=zarr_chunks
        )
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
      self.assertEqual(result.chunks, {'x': (3, 3)})
    with self.subTest('zarr_format=2'):
      temp_dir = self.create_tempdir().full_path
      inputs | xbeam.ChunksToZarr(temp_dir, chunked, zarr_format=2)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
    with self.subTest('zarr_format=3'):
      temp_dir = self.create_tempdir().full_path
      inputs | xbeam.ChunksToZarr(temp_dir, chunked, zarr_format=3)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)

    temp_dir = self.create_tempdir().full_path
    with self.assertRaisesRegex(
        ValueError,
        'template does not have any variables chunked with Dask',
    ):
      xbeam.ChunksToZarr(temp_dir, dataset)

    temp_dir = self.create_tempdir().full_path
    template = chunked.assign_coords(x=np.zeros(6))
    with self.assertRaisesRegex(
        ValueError,
        'template and chunk indexes do not match',
    ):
      inputs | xbeam.ChunksToZarr(temp_dir, template)

    inputs2 = [
        (xbeam.Key({'x': 0}), dataset.expand_dims(z=[1, 2])),
    ]
    temp_dir = self.create_tempdir().full_path
    with self.assertRaisesRegex(
        ValueError,
        'unexpected new indexes found in chunk',
    ):
      inputs2 | xbeam.ChunksToZarr(temp_dir, template)

  def test_chunks_to_zarr_with_encoding(self):
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
    )
    chunked = dataset.chunk()
    inputs = [
        (xbeam.Key({'x': 0}), dataset),
    ]
    temp_dir = self.create_tempdir().full_path
    encoding = {'foo': {'dtype': 'float32'}}
    inputs | xbeam.ChunksToZarr(temp_dir, chunked, encoding=encoding)
    result = xarray.open_zarr(temp_dir, consolidated=True)
    self.assertEqual(dataset['foo'].dtype, 'int64')
    self.assertEqual(result['foo'].dtype, 'float32')

    with self.assertRaisesWithLiteralMatch(
        ValueError, "encoding contains key not present in template: 'bar'"
    ):
      xbeam.ChunksToZarr(
          temp_dir,
          chunked,
          encoding={'bar': {'dtype': 'float32'}},
      )

    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "encoding for 'foo' includes 'chunks' or 'shards', which must be"
        " specified via zarr_chunks or zarr_shards: {'chunks': (1,)}",
    ):
      xbeam.ChunksToZarr(
          temp_dir,
          chunked,
          encoding={'foo': {'chunks': (1,)}},
      )

  def test_chunks_to_zarr_with_chunk_key_encoding(self):
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
    )
    chunked = dataset.chunk()
    inputs = [
        (xbeam.Key({'x': 0}), dataset),
    ]
    temp_dir = self.create_tempdir().full_path
    chunk_key_encoding = chunk_key_encodings.V2ChunkKeyEncoding(separator='/')
    encoding = dict.fromkeys(
        dataset.data_vars,
        {'chunk_key_encoding': chunk_key_encoding.to_dict()},
    )
    inputs | xbeam.ChunksToZarr(
        temp_dir, chunked, encoding=encoding, zarr_format=2
    )
    result = xarray.open_zarr(temp_dir, consolidated=True)
    self.assertEqual(dataset, result)
    result_zarr = zarr.open(temp_dir)
    self.assertTrue(
        all(
            result_zarr.metadata.consolidated_metadata.metadata[
                var
            ].dimension_separator
            == '/'
            for var in dataset.data_vars
        )
    )

  def test_chunks_to_zarr_with_sharding(self):
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
    )
    template = xbeam.make_template(dataset)
    inputs = [
        (xbeam.Key({'x': 0}), dataset.isel(x=slice(0, 3))),
        (xbeam.Key({'x': 3}), dataset.isel(x=slice(3, 6))),
    ]
    temp_dir = self.create_tempdir().full_path
    inputs | xbeam.ChunksToZarr(
        temp_dir,
        template=template,
        zarr_chunks={'x': 1},
        zarr_shards={'x': 3},
        zarr_format=3,
    )
    result = xarray.open_zarr(temp_dir, consolidated=True)
    xarray.testing.assert_identical(dataset, result)
    result_zarr = zarr.open(temp_dir)
    self.assertEqual(result_zarr['foo'].chunks, (1,))
    self.assertEqual(result_zarr['foo'].shards, (3,))

  def test_chunks_to_zarr_with_sharding_minus_one(self):
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
    )
    template = xbeam.make_template(dataset)
    inputs = [
        (xbeam.Key({'x': 0}), dataset),
    ]
    temp_dir = self.create_tempdir().full_path
    inputs | xbeam.ChunksToZarr(
        temp_dir,
        template=template,
        zarr_chunks={'x': 2},
        zarr_shards={'x': -1},
        zarr_format=3,
    )
    result = xarray.open_zarr(temp_dir, consolidated=True)
    xarray.testing.assert_identical(dataset, result)
    result_zarr = zarr.open(temp_dir)
    self.assertEqual(result_zarr['foo'].chunks, (2,))
    self.assertEqual(result_zarr['foo'].shards, (6,))

  def test_chunks_to_zarr_with_partially_specified_sharding(self):
    dataset = xarray.Dataset(
        {'foo': (('x', 'y'), np.arange(6).reshape(2, 3))},
    )
    template = xbeam.make_template(dataset)
    inputs = [
        (xbeam.Key({'x': 0, 'y': 0}), dataset),
    ]
    temp_dir = self.create_tempdir().full_path
    inputs | xbeam.ChunksToZarr(
        temp_dir,
        template=template,
        zarr_chunks={'x': 1, 'y': 1},
        zarr_shards={'x': 2},
        zarr_format=3,
    )
    result = xarray.open_zarr(temp_dir, consolidated=True)
    xarray.testing.assert_identical(dataset, result)
    result_zarr = zarr.open(temp_dir)
    self.assertEqual(result_zarr['foo'].chunks, (1, 1))
    self.assertEqual(result_zarr['foo'].shards, (2, 1))

  def test_chunks_to_zarr_with_invalid_shards(self):
    dataset = xarray.Dataset(
        {'foo': (('x', 'y'), np.arange(6).reshape(2, 3))},
    )
    template = xbeam.make_template(dataset)
    temp_dir = self.create_tempdir().full_path
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'shard sizes are not all evenly divisible by chunk sizes: '
        "shards={'x': 1, 'y': 1}, chunks={'x': 2, 'y': 3}",
    ):
      xbeam.ChunksToZarr(
          temp_dir,
          template=template,
          zarr_chunks={'x': 2, 'y': 3},
          zarr_shards={'x': 1, 'y': 1},
          zarr_format=3,
      )

  @parameterized.product(
      use_pathlike=[True, False],
      stage_locally=[True, False, None],
      zarr_format=[2, 3, None],
  )
  def test_setup_zarr(self, use_pathlike, stage_locally, zarr_format):
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
    )
    template = xbeam.make_template(dataset)
    temp_dir = self.create_tempdir().full_path
    if use_pathlike:
      temp_dir = pathlib.Path(temp_dir)
    xbeam.setup_zarr(
        template,
        temp_dir,
        zarr_chunks={'x': 3},
        stage_locally=stage_locally,
        zarr_format=zarr_format,
    )
    # Verify we can open it with Xarray and it has the right structure.
    ds = xarray.open_zarr(temp_dir)
    self.assertEqual(ds.sizes, template.sizes)
    self.assertEqual(ds.chunks, {'x': (3, 3)})
    xarray.testing.assert_equal(ds.coords['x'], template.coords['x'])

  def test_chunks_to_zarr_append(self):
    zarr_chunks = {'t': 1, 'x': 5}

    # ds is the full dataset we want to write to zarr.

    # Warning: Do not chunk this ds. If you do, caching will make tests
    # pass, so long as you simply modify the template (without even calling
    # ChunksToZarr).
    ds = xarray.Dataset(
        {'foo': (('t', 'x'), np.arange(3 * 5).reshape(3, 5))},
        coords={
            't': np.arange(100, 103),
            'x': np.arange(5),
        },
    )

    # Write the first two chunks.
    two_chunk_template = xbeam.make_template(ds.isel(t=slice(2)))
    first_two_chunks = [
        (xbeam.Key({'t': 0}), ds.isel(t=[0])),
        (xbeam.Key({'t': 1}), ds.isel(t=[1])),
    ]
    path = self.create_tempdir().full_path
    first_two_chunks | xbeam.ChunksToZarr(
        path, template=two_chunk_template, zarr_chunks=zarr_chunks
    )
    two_chunk_result = xarray.open_zarr(path, consolidated=True)
    xarray.testing.assert_identical(ds.isel(t=slice(2)), two_chunk_result)

    # Now append the last chunk.

    # First modify the metadata
    # Append the new data (t=[2]) to the existing metadata.
    # This results in t/.zarray that has chunk:2, equal to the number of times
    # in the first write.
    xbeam.make_template(ds.isel(t=[2])).chunk(zarr_chunks).to_zarr(
        # Caling make_template is not necessary, but let's test it since
        # this is the anticipated workflow.
        path,
        mode='a',
        append_dim='t',
        compute=False,
    )
    xbeam_opened_result, chunks = xbeam.open_zarr(path)
    self.assertEqual(zarr_chunks, chunks)

    # Second, write the last chunk only.
    last_chunk = [
        (xbeam.Key({'t': 2}), ds.isel(t=[2])),
    ]

    last_chunk | xbeam.ChunksToZarr(
        path,
        template=xbeam.make_template(xbeam_opened_result),
        zarr_chunks=zarr_chunks,
        needs_setup=False,
    )

    final_result, final_chunks = xbeam.open_zarr(path, consolidated=True)
    xarray.testing.assert_identical(ds, final_result)
    self.assertEqual(zarr_chunks, final_chunks)

  def test_multiple_vars_chunks_to_zarr(self):
    dataset = xarray.Dataset(
        {
            'foo': ('x', np.arange(0, 60, 10)),
            'bar': ('x', -np.arange(6)),
        },
        coords={'x': np.arange(6)},
    )
    chunked = dataset.chunk()
    inputs = [
        (xbeam.Key({'x': 0}, {'foo'}), dataset[['foo']]),
        (xbeam.Key({'x': 0}, {'bar'}), dataset[['bar']]),
    ]
    with self.subTest('no template'):
      temp_dir = self.create_tempdir().full_path
      with self.assertWarnsRegex(FutureWarning, 'No template provided'):
        inputs | xbeam.ChunksToZarr(temp_dir, template=None)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
    with self.subTest('with template'):
      temp_dir = self.create_tempdir().full_path
      inputs | xbeam.ChunksToZarr(temp_dir, chunked)
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)

  @parameterized.named_parameters(
      {
          'testcase_name': 'combined_coords',
          'coords': {'bar': (('x', 'y'), -np.arange(6).reshape(3, 2))},
      },
      {
          'testcase_name': 'separate_coords',
          'coords': {'x': np.arange(3), 'y': np.arange(2)},
      },
  )
  def test_2d_chunks_to_zarr(self, coords):
    dataset = xarray.Dataset(
        {'foo': (('x', 'y'), np.arange(0, 60, 10).reshape(3, 2))},
        coords=coords,
    )
    with self.subTest('partial key'):
      inputs = [(xbeam.Key({'x': 0}), dataset)]
      temp_dir = self.create_tempdir().full_path
      inputs | xbeam.ChunksToZarr(
          temp_dir, template=xbeam.make_template(dataset)
      )
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
    with self.subTest('split along partial key'):
      inputs = [(xbeam.Key({'x': 0}), dataset)]
      temp_dir = self.create_tempdir().full_path
      inputs | xbeam.SplitChunks({'x': 1}) | xbeam.ChunksToZarr(
          temp_dir, template=dataset.chunk({'x': 1})
      )
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)
    with self.subTest('full key'):
      inputs = [(xbeam.Key({'x': 0, 'y': 0}), dataset)]
      temp_dir = self.create_tempdir().full_path
      inputs | xbeam.ChunksToZarr(
          temp_dir, template=xbeam.make_template(dataset)
      )
      result = xarray.open_zarr(temp_dir, consolidated=True)
      xarray.testing.assert_identical(dataset, result)

  def test_write_chunk_not_all_dims(self):

    temp_dir = self.create_tempdir().full_path

    # Dataset used to infer the template and chunk, crucially
    # "non_chunked_dim" only exists in non-chunked variables.
    full_dataset = xarray.Dataset({
        'chunked_var': xarray.DataArray(np.arange(10), dims=('chunked_dim',)),
        'non_chunked_var': xarray.DataArray(
            np.arange(5), dims=('non_chunked_dim',)
        ),
    })

    # In this case, only one of the two variables is actually chunked, and we
    # want the other to be written to Zarr at the time of writing the template.
    template = xbeam.make_template(full_dataset, ['chunked_var'])
    zarr_chunks = {'chunked_dim': 1}
    # The "non_chunked_var" will get written at this stage.
    xbeam.setup_zarr(template, temp_dir, zarr_chunks)

    # Smoke test of writing the chunk.
    key = xbeam.Key(offsets={'chunked_dim': 0})
    chunk = full_dataset.isel(chunked_dim=[0])
    xbeam.validate_zarr_chunk(key, chunk, template, zarr_chunks)

    # The "non_chunked_var" (and "_dim") will be dropped before writing.
    xbeam.write_chunk_to_zarr(key, chunk, temp_dir, template)

  def test_chunks_to_zarr_dask_chunks(self):
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
    )
    chunked = dataset.chunk()
    inputs = [
        (xbeam.Key({'x': 0}), dataset.chunk(3)),
    ]
    temp_dir = self.create_tempdir().full_path
    inputs | xbeam.ChunksToZarr(temp_dir, chunked)
    result = xarray.open_zarr(temp_dir)
    xarray.testing.assert_identical(dataset, result)

  def test_dataset_to_zarr_simple(self):
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
        attrs={'meta': 'data'},
    )
    chunked = dataset.chunk({'x': 3})
    temp_dir = self.create_tempdir().full_path
    test_util.EagerPipeline() | xbeam.DatasetToZarr(chunked, temp_dir)
    actual = xarray.open_zarr(temp_dir, consolidated=True)
    xarray.testing.assert_identical(actual, dataset)

  def test_dataset_to_zarr_unchunked(self):
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
    )
    temp_dir = self.create_tempdir().full_path
    with self.assertRaisesRegex(
        ValueError, 'dataset must be chunked or chunks must be provided'
    ):
      test_util.EagerPipeline() | xbeam.DatasetToZarr(dataset, temp_dir)

  def test_validate_zarr_chunk_accepts_partial_key(self):
    dataset = xarray.Dataset(
        {'foo': (('x', 'y'), np.zeros((3, 2)))},
        coords={'x': np.arange(3), 'y': np.arange(2)},
    )
    # Should not raise an exception:
    xbeam.validate_zarr_chunk(
        key=xbeam.Key({'x': 0}),
        chunk=dataset,
        template=xbeam.make_template(dataset),
        zarr_chunks=None,
    )

  def test_to_zarr_wrong_multiple_error(self):
    ds = xarray.Dataset({'foo': ('x', np.arange(6))})
    inputs = [
        (xbeam.Key({'x': 3}), ds.tail(3)),
    ]
    temp_dir = self.create_tempdir().full_path
    with self.assertRaisesRegex(
        ValueError,
        (
            "chunk offset 3 along dimension 'x' is not a multiple of zarr "
            "chunks {'x': 4}"
        ),
    ):
      inputs | xbeam.ChunksToZarr(
          temp_dir, template=ds.chunk(4), zarr_chunks={'x': 4}
      )

  def test_to_zarr_needs_consolidation_error(self):
    ds = xarray.Dataset({'foo': ('x', np.arange(6))})
    inputs = [
        (xbeam.Key({'x': 0}), ds.head(3)),
        (xbeam.Key({'x': 3}), ds.tail(3)),
    ]
    temp_dir = self.create_tempdir().full_path
    with self.assertRaisesRegex(
        ValueError, 'chunk is smaller than zarr chunks'
    ):
      inputs | xbeam.ChunksToZarr(
          temp_dir, template=xbeam.make_template(ds), zarr_chunks={'x': 6}
      )
    with self.assertRaisesRegex(
        ValueError, 'chunk is smaller than zarr chunks'
    ):
      inputs | xbeam.ChunksToZarr(temp_dir, template=xbeam.make_template(ds))
    with self.assertRaisesRegex(
        ValueError, 'chunk is smaller than zarr shards'
    ):
      inputs | xbeam.ChunksToZarr(
          temp_dir,
          template=xbeam.make_template(ds),
          zarr_chunks={'x': 3},
          zarr_shards={'x': 6},
          zarr_format=3,
      )

  def test_to_zarr_fixed_template(self):
    dataset = xarray.Dataset({'foo': ('x', np.arange(6))})
    template = dataset.chunk({'x': 3})
    inputs = [
        (xbeam.Key({'x': 0}), dataset.head(3)),
        (xbeam.Key({'x': 3}), dataset.tail(3)),
    ]
    temp_dir = self.create_tempdir().full_path
    chunks_to_zarr = xbeam.ChunksToZarr(temp_dir, template)
    self.assertEqual(chunks_to_zarr.template.chunks, {'x': (6,)})
    self.assertEqual(chunks_to_zarr.zarr_chunks, {'x': 3})
    inputs | chunks_to_zarr
    actual = xarray.open_zarr(temp_dir, consolidated=True)
    xarray.testing.assert_identical(actual, dataset)

  def test_zarr_from_dask_chunks(self):
    dataset = xarray.Dataset({'foo': ('x', np.arange(6))})

    chunks = xbeam._src.zarr._zarr_from_dask_chunks(dataset)
    self.assertEqual(chunks, {})

    chunks = xbeam._src.zarr._zarr_from_dask_chunks(dataset.chunk())
    self.assertEqual(chunks, {'x': 6})

    chunks = xbeam._src.zarr._zarr_from_dask_chunks(dataset.head(0).chunk())
    self.assertEqual(chunks, {'x': 0})

    chunks = xbeam._src.zarr._zarr_from_dask_chunks(dataset.chunk(3))
    self.assertEqual(chunks, {'x': 3})

    chunks = xbeam._src.zarr._zarr_from_dask_chunks(dataset.chunk(4))
    self.assertEqual(chunks, {'x': 4})

    with self.assertRaisesRegex(
        ValueError,
        re.escape(
            "Zarr cannot handle inconsistent chunk sizes along dimension 'x': "
            '(2, 4)'
        ),
    ):
      xbeam._src.zarr._zarr_from_dask_chunks(dataset.chunk({'x': (2, 4)}))

    with self.assertRaisesRegex(
        ValueError,
        re.escape(
            "Zarr cannot handle inconsistent chunk sizes along dimension 'x': "
            '(3, 2, 1)'
        ),
    ):
      xbeam._src.zarr._zarr_from_dask_chunks(dataset.chunk({'x': (3, 2, 1)}))

  def test_chunks_to_zarr_docs_demo(self):
    # verify that the ChunksToChunk demo from our docs works
    data = np.random.RandomState(0).randn(2920 // 100, 25, 53)
    ds = xarray.Dataset({'temperature': (('time', 'lat', 'lon'), data)})
    chunks = {'time': 1000 // 100, 'lat': 25, 'lon': 53}
    temp_dir = self.create_tempdir().full_path
    (
        test_util.EagerPipeline()
        | xbeam.DatasetToChunks(ds, chunks)
        | xbeam.ChunksToZarr(
            temp_dir, template=xbeam.make_template(ds), zarr_chunks=chunks
        )
    )
    result = xarray.open_zarr(temp_dir)
    xarray.testing.assert_identical(result, ds)

  def test_chunks_to_zarr_scalar_variable(self):
    dataset = xarray.Dataset({'foo': da.zeros(())})
    temp_dir = self.create_tempdir().full_path
    [(xbeam.Key({}), dataset.compute())] | xbeam.ChunksToZarr(
        temp_dir, template=dataset
    )
    actual = xarray.open_zarr(temp_dir, consolidated=True)
    xarray.testing.assert_identical(actual, dataset)

  def test_chunks_to_zarr_sharded_with_scalar_var_and_stage_locally_false(self):
    """Writes a sharded store with a scalar variable and stage_locally=False."""
    dataset = xarray.Dataset(
        {
            'foo': ('x', np.arange(12)),
            'scalar': ((), np.int64(42)),
        },
        coords={'x': np.arange(12)},
    )
    template = xbeam.make_template(dataset)
    inputs = [
        (xbeam.Key({'x': 0}, {'foo'}), dataset[['foo']].isel(x=slice(0, 6))),
        (xbeam.Key({'x': 6}, {'foo'}), dataset[['foo']].isel(x=slice(6, 12))),
        (xbeam.Key({}, {'scalar'}), dataset[['scalar']]),
    ]
    temp_dir = self.create_tempdir().full_path
    inputs | xbeam.ChunksToZarr(
        temp_dir,
        template=template,
        zarr_chunks={'x': 2},
        zarr_shards={'x': 6},
        zarr_format=3,
        stage_locally=False,
    )
    opened, shards = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(dataset, opened)
    self.assertEqual(shards, {'x': 6})
    self.assertEqual(opened['foo'].encoding['chunks'], (2,))
    self.assertEqual(opened['foo'].encoding['shards'], (6,))
    self.assertIsNone(opened['scalar'].encoding.get('shards'))

  def test_chunks_to_zarr_sharded_lazy_template(self):
    """Writes a sharded Zarr v3 store when the template is a lazy PCollection."""
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(10))},
        coords={'x': np.arange(10)},
    )
    template = xbeam.make_template(dataset)
    inputs = [
        (xbeam.Key({'x': 0}), dataset.isel(x=slice(0, 6))),
        (xbeam.Key({'x': 6}), dataset.isel(x=slice(6, 10))),
    ]
    temp_dir = self.create_tempdir().full_path
    with beam.Pipeline('DirectRunner') as pipeline:
      lazy_template = beam.pvalue.AsSingleton(
          pipeline | 'CreateTemplate' >> beam.Create([template])
      )
      (
          pipeline
          | 'CreateInputs' >> beam.Create(inputs)
          | xbeam.ChunksToZarr(
              temp_dir,
              template=lazy_template,
              zarr_chunks={'x': 2},
              zarr_shards={'x': 6},
          )
      )
    opened, shards = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(dataset, opened)
    self.assertEqual(shards, {'x': 6})
    self.assertEqual(opened['foo'].encoding['chunks'], (2,))
    self.assertEqual(opened['foo'].encoding['shards'], (6,))

  def test_chunks_to_zarr_sharded_partial_end_shard_non_multiple_of_chunk(self):
    """Writes a trailing partial shard whose length is not a multiple of inner chunks."""
    # lat=721 with shard=405 produces a valid trailing partial shard of length
    # 721 - 405 = 316, which is not divisible by inner chunk size 45.
    dataset = xarray.Dataset(
        {'foo': ('lat', np.arange(721, dtype=np.float32))},
        coords={'lat': np.linspace(-90.0, 90.0, 721)},
    )
    template = xbeam.make_template(dataset)
    inputs = [
        (xbeam.Key({'lat': 0}), dataset.isel(lat=slice(0, 405))),
        (xbeam.Key({'lat': 405}), dataset.isel(lat=slice(405, 721))),
    ]
    self.assertEqual(inputs[1][1].sizes['lat'], 316)
    temp_dir = self.create_tempdir().full_path
    inputs | xbeam.ChunksToZarr(
        temp_dir,
        template=template,
        zarr_chunks={'lat': 45},
        zarr_shards={'lat': 405},
    )
    opened, shards = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(dataset, opened)
    self.assertEqual(shards, {'lat': 405})
    result_zarr = zarr.open(temp_dir)
    self.assertEqual(result_zarr['foo'].chunks, (45,))
    self.assertEqual(result_zarr['foo'].shards, (405,))

    re_read = test_util.EagerPipeline() | xbeam.DatasetToChunks(opened, shards)
    self.assertIdenticalChunks(inputs, re_read)

  def test_chunks_to_zarr_with_sharding_zarr_format_errors_and_default(self):
    """zarr_shards defaults to Zarr v3 and rejects zarr_format=2."""
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(10))},
        coords={'x': np.arange(10)},
    )
    template = xbeam.make_template(dataset)
    inputs = [
        (xbeam.Key({'x': 0}), dataset.isel(x=slice(0, 6))),
        (xbeam.Key({'x': 6}), dataset.isel(x=slice(6, 10))),
    ]
    temp_dir = self.create_tempdir().full_path
    inputs | xbeam.ChunksToZarr(
        temp_dir,
        template=template,
        zarr_chunks={'x': 2},
        zarr_shards={'x': 6},
    )
    opened, chunks = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(dataset, opened)
    self.assertEqual(chunks, {'x': 6})

    temp_dir_v2 = self.create_tempdir().full_path
    with self.assertRaisesRegex(
        ValueError, 'zarr_shards is only supported with zarr_format=3'
    ):
      xbeam.ChunksToZarr(
          temp_dir_v2,
          template=template,
          zarr_chunks={'x': 2},
          zarr_shards={'x': 6},
          zarr_format=2,
      )

  def test_chunks_to_zarr_eager_zarr_format_validation(self):
    """ChunksToZarr validates zarr_format=3 eagerly even without setup or template."""
    ds = xarray.Dataset({'foo': ('x', np.arange(12))})
    temp_dir = self.create_tempdir().full_path
    with self.assertRaisesRegex(
        ValueError, 'zarr_shards is only supported with zarr_format=3'
    ):
      xbeam.ChunksToZarr(
          temp_dir,
          template=xbeam.make_template(ds),
          zarr_chunks={'x': 2},
          zarr_shards={'x': 6},
          zarr_format=2,
          needs_setup=False,
      )
    with self.assertRaisesRegex(
        ValueError, 'zarr_shards is only supported with zarr_format=3'
    ):
      xbeam.ChunksToZarr(
          temp_dir,
          template=None,
          zarr_chunks={'x': 2},
          zarr_shards={'x': 6},
          zarr_format=2,
      )
    with self.assertRaisesRegex(
        ValueError, 'zarr_shards is only supported with zarr_format=3'
    ):
      xbeam.setup_zarr(
          xbeam.make_template(ds),
          temp_dir,
          zarr_chunks={'x': 2},
          zarr_shards={'x': 6},
          zarr_format=2,
      )

  @parameterized.parameters(
      dict(zarr_format=3),
      dict(zarr_format=2),
  )
  def test_chunks_to_zarr_sharded_to_unsharded(self, zarr_format):
    """Converting a sharded Zarr v3 store to unsharded v3 or v2 succeeds."""
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(12, dtype=np.float32))},
        coords={'x': np.arange(12)},
    )
    src_dir = self.create_tempdir('src').full_path
    dataset.to_zarr(
        src_dir,
        zarr_format=3,
        encoding={'foo': {'chunks': (2,), 'shards': (6,)}},
    )
    opened, shards = xbeam.open_zarr(src_dir, use_zarr_fill_value_as_mask=False)
    self.assertEqual(shards, {'x': 6})

    dst_dir = self.create_tempdir('dst').full_path
    (
        test_util.EagerPipeline()
        | xbeam.DatasetToChunks(opened, {'x': 4})
        | xbeam.ChunksToZarr(
            dst_dir,
            template=xbeam.make_template(opened),
            zarr_chunks={'x': 4},
            zarr_format=zarr_format,
        )
    )
    actual, actual_chunks = xbeam.open_zarr(dst_dir)
    xarray.testing.assert_identical(dataset, actual)
    self.assertEqual(actual_chunks, {'x': 4})
    self.assertIsNone(actual['foo'].encoding.get('shards'))

  @parameterized.parameters(
      dict(zarr_shards={'x': -1}),
      dict(zarr_shards={'x': 10}),
  )
  def test_chunks_to_zarr_sharded_full_dim_round_up(self, zarr_shards):
    """Full-dimension zarr_shards round up to an integer multiple of zarr_chunks."""
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(10))},
        coords={'x': np.arange(10)},
    )
    template = xbeam.make_template(dataset)
    inputs = [(xbeam.Key({'x': 0}), dataset)]
    temp_dir = self.create_tempdir().full_path
    inputs | xbeam.ChunksToZarr(
        temp_dir,
        template=template,
        zarr_chunks={'x': 4},
        zarr_shards=zarr_shards,
    )
    opened, shards = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(dataset, opened)
    self.assertEqual(shards, {'x': 10})
    self.assertEqual(opened['foo'].encoding['chunks'], (4,))
    self.assertEqual(opened['foo'].encoding['shards'], (12,))

  def test_validate_zarr_chunk_partial_shards(self):
    """validate_zarr_chunk validates omitted shard dims via finalized zarr_chunks."""
    dataset = xarray.Dataset(
        {'foo': (('x', 'y'), np.zeros((6, 4)))},
    )
    template = xbeam.make_template(dataset)
    with self.assertRaisesRegex(
        ValueError,
        "chunk offset 1 along dimension 'y' is not a multiple of zarr shards",
    ):
      xbeam.validate_zarr_chunk(
          key=xbeam.Key({'x': 0, 'y': 1}),
          chunk=dataset.isel(x=slice(0, 6), y=slice(1, 3)),
          template=template,
          zarr_chunks={'x': 2, 'y': 2},
          zarr_shards={'x': 6},
      )
    # When both zarr_chunks and zarr_shards omit 'y', 'y' finalizes to full dim
    # size (4), so a partial offset along 'y' must also be rejected.
    with self.assertRaisesRegex(
        ValueError,
        "chunk offset 2 along dimension 'y' is not a multiple of zarr shards",
    ):
      xbeam.validate_zarr_chunk(
          key=xbeam.Key({'x': 0, 'y': 2}),
          chunk=dataset.isel(x=slice(0, 6), y=slice(2, 4)),
          template=template,
          zarr_chunks={'x': 2},
          zarr_shards={'x': 6},
      )

  def test_finalize_setup_zarr_args_rejects_empty_dim_and_non_positive_sizes(
      self,
  ):
    """Rejects zero-length dims and <= 0 chunk/shard sizes while allowing -1."""
    empty_template = xbeam.make_template(
        xarray.Dataset({'foo': ('x', np.arange(0, dtype=np.float32))})
    )
    with self.assertRaisesRegex(ValueError, "zero-length dimension 'x'"):
      xbeam._src.zarr._finalize_setup_zarr_args(
          empty_template, chunks={'x': 1}, shards={'x': 1}
      )
    non_empty = xbeam.make_template(
        xarray.Dataset({'foo': ('x', np.arange(4, dtype=np.float32))})
    )
    for bad_size in (0, -2):
      with self.assertRaisesRegex(ValueError, 'must be positive or -1'):
        xbeam._src.zarr._finalize_setup_zarr_args(
            non_empty, chunks={'x': bad_size}, shards=None
        )
      with self.assertRaisesRegex(ValueError, 'must be positive or -1'):
        xbeam._src.zarr._finalize_setup_zarr_args(
            non_empty, chunks={'x': 2}, shards={'x': bad_size}
        )
    # -1 continues to resolve to the full dimension size.
    _, chunks, shards = xbeam._src.zarr._finalize_setup_zarr_args(
        non_empty, chunks={'x': 2}, shards={'x': -1}
    )
    self.assertEqual(chunks, {'x': 2})
    self.assertEqual(shards, {'x': 4})

  def test_validate_zarr_chunk_partial_shards_none_chunks_and_invalid_sizes(
      self,
  ):
    """Validates partial zarr_shards with zarr_chunks=None and rejects invalid dims/sizes."""
    ds = xarray.Dataset({'foo': (('x', 'y'), np.zeros((12, 8)))})
    template = ds.chunk({'x': 2, 'y': 4})
    with self.assertRaisesRegex(
        ValueError, "chunk offset 2 along dimension 'y' is not a multiple"
    ):
      xbeam.validate_zarr_chunk(
          xbeam.Key({'x': 0, 'y': 2}),
          ds.isel(x=slice(0, 6), y=slice(2, 6)),
          template,
          zarr_chunks=None,
          zarr_shards={'x': 6},
      )
    # -1 resolves to full dimension size and passes for a full-dim chunk.
    xbeam.validate_zarr_chunk(
        xbeam.Key({'x': 0, 'y': 0}),
        ds,
        xbeam.make_template(ds),
        zarr_chunks={'x': 2, 'y': 4},
        zarr_shards={'x': -1, 'y': -1},
    )
    for bad_size in (0, -2):
      with self.assertRaisesRegex(ValueError, 'must be positive or -1'):
        xbeam.validate_zarr_chunk(
            xbeam.Key({'x': 0, 'y': 0}),
            ds,
            xbeam.make_template(ds),
            zarr_chunks={'x': bad_size, 'y': 4},
        )
    empty_ds = xarray.Dataset({'foo': ('x', np.zeros(0))})
    with self.assertRaisesRegex(ValueError, "zero-length dimension 'x'"):
      xbeam.validate_zarr_chunk(
          xbeam.Key({'x': 0}),
          empty_ds,
          xbeam.make_template(empty_ds),
          zarr_chunks={'x': 1},
      )

  def test_dataset_to_zarr_sharded(self):
    """DatasetToZarr forwards zarr_shards and zarr_format to write a sharded store."""
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
        attrs={'meta': 'sharded_data'},
    )
    chunked = dataset.chunk({'x': 6})
    temp_dir = self.create_tempdir().full_path
    test_util.EagerPipeline() | xbeam.DatasetToZarr(
        chunked,
        temp_dir,
        zarr_chunks={'x': 2},
        zarr_shards={'x': 6},
        zarr_format=3,
    )
    actual, shards = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(actual, dataset)
    self.assertEqual(shards, {'x': 6})
    self.assertEqual(actual['foo'].encoding['chunks'], (2,))
    self.assertEqual(actual['foo'].encoding['shards'], (6,))

  def test_dataset_to_zarr_zarr_format_v2(self):
    """DatasetToZarr forwards explicit zarr_format=2 to ChunksToZarr."""
    dataset = xarray.Dataset(
        {'foo': ('x', np.arange(0, 60, 10))},
        coords={'x': np.arange(6)},
    )
    chunked = dataset.chunk({'x': 2})
    temp_dir = self.create_tempdir().full_path
    test_util.EagerPipeline() | xbeam.DatasetToZarr(
        chunked,
        temp_dir,
        zarr_chunks={'x': 2},
        zarr_format=2,
    )
    self.assertEqual(zarr.open(temp_dir).metadata.zarr_format, 2)
    actual, chunks = xbeam.open_zarr(temp_dir)
    xarray.testing.assert_identical(actual, dataset)
    self.assertEqual(chunks, {'x': 2})


if __name__ == '__main__':
  absltest.main()
