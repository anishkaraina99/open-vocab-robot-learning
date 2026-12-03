import h5py
import numpy as np
from scripts.libero.diagnose_sam_test1 import audit_cache, mask_iou


def test_cache_audit_excludes_incomplete_and_empty_duplicates(tmp_path):
    with h5py.File(tmp_path/'cache.hdf5', 'w') as f:
        g=f.create_group('data/demo_1')
        masks=np.zeros((4,2,4,4),np.uint8)
        masks[0,:,1,1]=1  # Invalid identical nonempty target/destination.
        masks[2,0,1,1]=1; masks[2,1,2,2]=1  # Separate objects.
        masks[3,:,1,1]=1  # Incomplete frame must not count.
        g['masks']=masks;g['masks_complete']=[True,True,True,False]
        assert audit_cache(f)==dict(completed_frames=3, identical_nonempty_masks=1,
            identical_fraction=1/3,missing_target=1,missing_basket=1)
        assert mask_iou(masks[0],masks[2])==[1.,0.]
