import numpy as np
import torch
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.base_data_loader import nnUNetDataLoaderBase
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
import numpy as np
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

def distance_weight_numpy(label_np, alpha=0.1, r_d=0.5):
    """
    Computes refined local-imbalance-based weight for a binary label volume.
    
    Parameters:
    - label_np: numpy ndarray, binary label
    
    Returns:
    - weight map as a numpy array (float32)
    """
    if label_np.ndim == 4:
        # from (C, H, W, D) to (H, W, D)
        print("transformed_seg is 4d")
        label_np = label_np[0]
    assert label_np.ndim == 3, f"Expected 3D label, but got shape {label_np.shape}"

    # Step 1: skeletonize
    label_np = (label_np > 0)
    skeleton = skeletonize(label_np)

    # Step 2: calculate distance to centerline
    dist_map = distance_transform_edt(~skeleton)
    dist_map[~label_np] = 0

    m = (1 - 2 * alpha) / (1 - alpha)
    
    # get the max distance
    airway_mask = (label_np == 1)
    d_max = np.max(dist_map[airway_mask]) if np.any(airway_mask) else 1.0
    
    # calculate weights
    weight_map = np.ones_like(dist_map, dtype=np.float32)
    if d_max > 0:
        normalized_dist = (dist_map / d_max) ** r_d
        weight_map[airway_mask] = 1.0 - m * normalized_dist[airway_mask]
    
    weight_map.astype(np.float32)

    if label_np.ndim == 4:
        # add d1 -> (C, H, W, D)
        print("weight is back to 4d")
        weight_map = weight_map[None]
        
    return weight_map


class nnUNetDataLoader3D_GUL(nnUNetDataLoaderBase):
    def generate_train_batch(self):
        selected_keys = self.get_indices()
        # preallocate memory for data and seg
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)
        case_properties = []

        for j, i in enumerate(selected_keys):
            # oversampling foreground will improve stability of model training, especially if many patches are empty
            # (Lung for example)
            force_fg = self.get_do_oversample(j)

            data, seg, properties = self._data.load_case(i)
            
            case_properties.append(properties)

            # If we are doing the cascade then the segmentation from the previous stage will already have been loaded by
            # self._data.load_case(i) (see nnUNetDataset.load_case)
            shape = data.shape[1:]
            dim = len(shape)
            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'])

            # whoever wrote this knew what he was doing (hint: it was me). We first crop the data to the region of the
            # bbox that actually lies within the data. This will result in a smaller array which is then faster to pad.
            # valid_bbox is just the coord that lied within the data cube. It will be padded to match the patch size
            # later
            valid_bbox_lbs = np.clip(bbox_lbs, a_min=0, a_max=None)
            valid_bbox_ubs = np.minimum(shape, bbox_ubs)

            # At this point you might ask yourself why we would treat seg differently from seg_from_previous_stage.
            # Why not just concatenate them here and forget about the if statements? Well that's because segneeds to
            # be padded with -1 constant whereas seg_from_previous_stage needs to be padded with 0s (we could also
            # remove label -1 in the data augmentation but this way it is less error prone)
            this_slice = tuple([slice(0, data.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            data = data[this_slice]

            this_slice = tuple([slice(0, seg.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            seg = seg[this_slice]

            padding = [(-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0)) for i in range(dim)]
            padding = ((0, 0), *padding)
            data_all[j] = np.pad(data, padding, 'constant', constant_values=0)
            seg_all[j] = np.pad(seg, padding, 'constant', constant_values=-1)


        if self.transforms is not None:
            with torch.no_grad():
                with threadpool_limits(limits=1, user_api=None):
                    data_all = torch.from_numpy(data_all).float()
                    seg_all = torch.from_numpy(seg_all).to(torch.int16)
                    images = []
                    segs = []
                    wms = []

                    for b in range(self.batch_size):
                        tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
                        seg_result = tmp['segmentation']

                        weight_list = []
                        for seg in seg_result:
                            seg_np = seg.cpu().numpy().astype(np.uint8)
                            weight_np = distance_weight_numpy(seg_np)
                            weight_tensor = torch.from_numpy(weight_np).float()
                            weight_list.append(weight_tensor)
                        # wm_all = weight_list

                        # for i, item in enumerate(tmp['segmentation']):
                        #     print(f"Element {i}: type = {type(item)}, shape = {item.shape if hasattr(item, 'shape') else 'N/A'}")

                        # transformed_seg = tmp['segmentation'].cpu().numpy().astype(np.uint8)  # Make sure binary for LIB

                        # Compute LIB weight
                        # wm_np = get_local_imbalance_based_weight_numpy(transformed_seg)
                        # wm_tensor = torch.from_numpy(wm_np)

                        images.append(tmp['image'])
                        segs.append(tmp['segmentation'])
                        wms.append(weight_list)

                    data_all = torch.stack(images)
                    if isinstance(segs[0], list):
                        seg_all = [torch.stack([s[i] for s in segs]) for i in range(len(segs[0]))]
                    else:
                        seg_all = torch.stack(segs)

                    if isinstance(wms[0], list):
                        wm_all = [torch.stack([s[i] for s in wms]) for i in range(len(wms[0]))]
                    else:
                        wm_all = torch.stack(wms)

                    del segs, images, wms

            return {'data': data_all, 'target': seg_all, 'wm': wm_all, 'keys': selected_keys}
        
        print("No transforms! no wm!")
        return {'data': data_all, 'target': seg_all, 'keys': selected_keys}


if __name__ == '__main__':
    folder = '/media/fabian/data/nnUNet_preprocessed/Dataset002_Heart/3d_fullres'
    ds = nnUNetDataset(folder, 0)  # this should not load the properties!
    dl = nnUNetDataLoader3D(ds, 5, (16, 16, 16), (16, 16, 16), 0.33, None, None)
    a = next(dl)
