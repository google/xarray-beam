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
"""Tests for xbeam_rechunk."""

from absl.testing import absltest
from absl.testing import flagsaver
import xarray
import xarray_beam as xbeam
from xarray_beam._src import test_util

from . import xbeam_rechunk


class Era5RechunkTest(test_util.TestCase):

  def test_chunks_only(self):
    input_path = self.create_tempdir('source').full_path
    output_path = self.create_tempdir('destination').full_path

    input_ds = test_util.dummy_era5_surface_dataset(
        latitudes=100, longitudes=200, times=365
    )
    input_ds.chunk({'time': 31}).to_zarr(input_path)

    with flagsaver.flagsaver(
        input_path=input_path,
        output_path=output_path,
        target_chunks=f'time=-1,...={365*10*20*4}B',
    ):
      xbeam_rechunk.main([])

    output_ds = xarray.open_zarr(output_path)
    # dask.array tries to preserve the aspect ratio of the original array when
    # splitting across dimensions, hence the 2x ratio between latitude and
    # longitude.
    self.assertEqual(
        {k: v[0] for k, v in output_ds.chunks.items()},
        {'latitude': 10, 'longitude': 20, 'time': 365},
    )
    xarray.testing.assert_identical(input_ds, output_ds)

  def test_chunks_and_shards(self):
    input_path = self.create_tempdir('source').full_path
    output_path = self.create_tempdir('destination').full_path

    input_ds = test_util.dummy_era5_surface_dataset(times=365)
    input_ds.chunk({'time': 31}).to_zarr(input_path)

    with flagsaver.flagsaver(
        input_path=input_path,
        output_path=output_path,
        target_chunks='latitude=5,longitude=5,time=-1',
        target_shards='latitude=10,longitude=10,time=-1',
        zarr_format=3,
    ):
      xbeam_rechunk.main([])

    output_ds = xarray.open_zarr(output_path)
    actual_chunks = {k: v.encoding['chunks'] for k, v in output_ds.items()}
    expected_chunks = {k: (365, 5, 5) for k, v in output_ds.items()}
    self.assertEqual(actual_chunks, expected_chunks)
    actual_shards = {k: v.encoding['shards'] for k, v in output_ds.items()}
    expected_shards = {k: (365, 10, 10) for k, v in output_ds.items()}
    self.assertEqual(actual_shards, expected_shards)
    xarray.testing.assert_identical(input_ds, output_ds)

  def test_sharded_input_to_sharded_output(self):
    """Runs the xbeam_rechunk CLI end-to-end from a sharded v3 store to new shards."""
    input_path = self.create_tempdir('source').full_path
    output_path = self.create_tempdir('destination').full_path

    input_ds = test_util.dummy_era5_surface_dataset(
        latitudes=20, longitudes=20, times=60
    )
    encoding = {
        k: {'chunks': (10, 10, 10), 'shards': (30, 20, 20)}
        for k in input_ds.data_vars
    }
    input_ds.to_zarr(input_path, zarr_format=3, encoding=encoding)

    with flagsaver.flagsaver(
        input_path=input_path,
        output_path=output_path,
        target_chunks='latitude=5,longitude=5,time=-1',
        target_shards='latitude=10,longitude=10,time=-1',
        zarr_format=3,
    ):
      xbeam_rechunk.main([])

    output_ds, output_chunks = xbeam.open_zarr(output_path)
    self.assertEqual(
        output_chunks, {'time': 60, 'latitude': 10, 'longitude': 10}
    )
    for v in output_ds.values():
      self.assertEqual(v.encoding['chunks'], (60, 5, 5))
      self.assertEqual(v.encoding['shards'], (60, 10, 10))
    xarray.testing.assert_identical(input_ds, output_ds)


if __name__ == '__main__':
  absltest.main()
