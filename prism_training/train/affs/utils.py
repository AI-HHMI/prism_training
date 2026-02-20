import gunpowder as gp
import zarr
import numpy as np

class ZarrSourceZYX(gp.BatchProvider):
    """
    Custom gunpowder source for zarr arrays stored in XYZ(C) order on disk. 
    This source will take ZYX ROI, pass it to the XYZ(C) on disk and return the correct, transposed version ZYX(C) 
    (the current pipeline expects ZYX order) -- using standard ZarrSource corrupts the voxel_size metadata (as it always uses the last dims as spatial).
    """
    def __init__(self, store, datasets, voxel_size_zyx):
        """
        store:  path to the zarr store
        datasets: dict mapping ArrayKey -> dataset name, e.g. {raw_key: 'img'}
        voxel_size_zyx: voxel size in ZYX order, e.g. (20, 9, 9) for nm/voxel
        """
        self.store = store
        self.datasets = datasets # as {ArrayKey: 'dataset_name'}
        self.voxel_size_zyx = gp.Coordinate(voxel_size_zyx)

    def setup(self):
        """
        Called once when gp.build() 
        Registers the ZYX ROI and voxel_size for each array so downstream nodes see correct ZYX metadata
        """
        self._zf = zarr.open(self.store, 'r')
        for key, ds_name in self.datasets.items():
            arr = self._zf[ds_name]
            xyz_shape = arr.shape[:3] # on-disk shape is (X, Y, Z, C) -- take the first 3 dims
            zyx_shape = tuple(reversed(xyz_shape)) # flip to ZYX
            roi = gp.Roi((0,) * 3, gp.Coordinate(zyx_shape) * self.voxel_size_zyx) # full-volume ROI in world units (nm), starting at origin
            is_img = arr.ndim == 4 # img has channel dim, seg does not!
            # advertise this array to gunpowder with ZYX metadata
            self.provides(key, gp.ArraySpec(
                roi=roi,
                voxel_size=self.voxel_size_zyx,
                interpolatable=is_img,
                dtype=arr.dtype))

    def provide(self, request):
        """
        this is called every time a batch is requested
        Receives a ZYX ROI, reads the correct XYZ region from disk, and returns the data transposed to ZYX
        """
        batch = gp.Batch()
        for key, ds_name in self.datasets.items():
            if key not in request:
                continue
            arr = self._zf[ds_name]
            roi = request[key].roi # ZYX ROI in world units (nm)
            vox = self.voxel_size_zyx
            # convert ZYX world coordinates to ZYX voxel indices
            zyx_off = roi.offset/vox
            zyx_sh  = roi.shape/vox
            # build XYZ slices for indexing the on-disk (X, Y, Z) array
            x_sl = slice(int(zyx_off[2]), int(zyx_off[2] + zyx_sh[2])) # X range on disk
            y_sl = slice(int(zyx_off[1]), int(zyx_off[1] + zyx_sh[1])) # Y range on disk
            z_sl = slice(int(zyx_off[0]), int(zyx_off[0] + zyx_sh[0])) # Z range on disk
            # read from disk in XYZ order -> shape (X', Y', Z', C)
            data = np.asarray(arr[x_sl, y_sl, z_sl])
            if data.ndim == 4:
                data = data[..., 0] # drop the C=1 channel dim
            # transpose (X, Y, Z) -> (Z, Y, X) so the rest of the pipeline is ZYX
            data = np.transpose(data, (2, 1, 0))
            # attach the ZYX spec (with the exact requested ROI) and add to batch
            spec = self.spec[key].copy()
            spec.roi = roi
            batch[key] = gp.Array(data, spec)
        return batch