# import torch
import onnxruntime as ort

ort.preload_dlls(directory="")

print(ort.get_available_providers())

import os
from concurrent.futures import ThreadPoolExecutor

# import the functions_utils module
from .functions_utils import *

from enum import Enum

from . import nata_utils
from .. import _weights


class SegModel(Enum):
    """Supported segmentation models."""

    NATA_NET_CINE_SAX = 0
    NATA_NET_CINE_2CH = 1
    NATA_NET_CINE_4CH = 2
    NATA_NET_LGE_SAX = 3
    NATA_NET_LGE_2CH = 4
    NATA_NET_LGE_4CH = 5
    NATA_NET_LGE_RAS = 6
    NATA_NET_LGE_SAX_INFARCT = 7


class EdgeDevice(Enum):
    JETSON_NANO = 0
    RASBERRY_PI = 1


# Names shown in the model combo box.
MODEL_DISPLAY_NAMES = {
    model.name: model.name.replace("NATA_NET", "NATA-Net").replace("_", " ")
    for model in SegModel
}

# model -> (sequence, ONNX view, number of classes, myocardium label ids)
# The ONNX file is ``NATA-Net_<sequence>_<view>.onnx`` in ``Resources/onnx``.
NATA_MODELS = {
    SegModel.NATA_NET_CINE_SAX: ("CINE", "SAX", 4, (2,)),
    SegModel.NATA_NET_CINE_2CH: ("CINE", "2CH", 3, (2,)),
    SegModel.NATA_NET_CINE_4CH: ("CINE", "4CH", 6, (2,)),
    SegModel.NATA_NET_LGE_SAX: ("LGE", "SAX_SCAR", 5, (2, 3)),
    SegModel.NATA_NET_LGE_2CH: ("LGE", "2CH", 4, (2, 3)),
    SegModel.NATA_NET_LGE_4CH: ("LGE", "4CH", 5, (2, 3)),
    SegModel.NATA_NET_LGE_RAS: ("LGE", "RAS", 2, ()),
    # EMIDEC-style labels: 1 LV, 2 myocardium, 3 infarction, 4 no-reflow
    SegModel.NATA_NET_LGE_SAX_INFARCT: ("LGE", "SAX_INFARCT", 5, (2, 3, 4)),
}

# cardiac phases preprocessed at the same time; more is hardly faster and uses more memory
PREPROCESS_WORKERS = 8

_session_cache = {}


def _preprocess_all(volumes):
    """Yield `nata_utils.preprocess` of each volume, in order.

    Several volumes are preprocessed in parallel threads (N4 takes most of the
    time), and the caller can run the model on the first ones while the others
    are still being preprocessed. The results do not depend on the threads.
    """
    workers = min(PREPROCESS_WORKERS, os.cpu_count() or 1, len(volumes))
    if workers < 2:
        yield from map(nata_utils.preprocess, volumes)
        return
    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(nata_utils.preprocess, volumes)


def _get_session(model_path, edge_device):
    """Create an ONNX Runtime session, reusing it if it was the last one.

    Only one session is kept alive to limit GPU memory use.
    """
    if edge_device == EdgeDevice.RASBERRY_PI.value:
        providers = ["CPUExecutionProvider"]
    else:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    key = (model_path, tuple(providers))
    if key not in _session_cache:
        _session_cache.clear()
        _session_cache[key] = ort.InferenceSession(
            model_path, providers=providers
        )
    return _session_cache[key]


class SEG_module:
    def __init__(self):
        self.model_name = SegModel.NATA_NET_CINE_SAX.value
        self.myo_only = False
        self.edge_device = EdgeDevice.JETSON_NANO.value

    def weights_available(self):
        """True if the weights of the selected model are already on disk."""
        cmr_type, view, _, _ = NATA_MODELS[SegModel(self.model_name)]
        return _weights.find_weight(f"NATA-Net_{cmr_type}_{view}.onnx") is not None

    def segment(self, volume):
        """NATA-Net segmentation of a (H, W, D) volume."""
        return self.segment_sequence([volume])[0]

    def segment_sequence(self, volumes):
        """NATA-Net segmentation of a list of (H, W, D) volumes (cardiac phases)."""
        if self.model_name not in {m.value for m in SegModel}:
            raise ValueError(f"Model name {self.model_name} not supported")
        model = SegModel(self.model_name)
        cmr_type, view, num_classes, myo_labels = NATA_MODELS[model]

        # first run: downloads and unzips the weights if they are missing
        model_path = _weights.ensure_weight(f"NATA-Net_{cmr_type}_{view}.onnx")
        session = _get_session(model_path, self.edge_device)

        is_infarct = model == SegModel.NATA_NET_LGE_SAX_INFARCT
        results = []
        for data in _preprocess_all(volumes):
            prob = predict_patches_onnx_gpu(
                data["image"], session, num_classes=num_classes, batch_size=4
            )
            # Bilinear resize of the probabilities, then argmax: (n, classes, H, W) -> original shape.
            # All post-processing runs on the restored (original) volume.
            seg = restore_mask(prob, data["restore_info"]).astype(np.uint8)
            if is_infarct:
                seg = nata_utils.postprocess_infarct(seg)
            else:
                # The voxel-count thresholds (small components, small scar)
                # were set on the model grid (256 x 256). The restored volume
                # has more voxels per area, so for the LGE scar they are
                # scaled by that factor: unscaled, a small false scar that the
                # model grid rejects (e.g. at the RV insertion point or the
                # epicardial edge) survives. The CINE models keep theirs.
                is_scar = model == SegModel.NATA_NET_LGE_SAX
                area = (data["restore_info"]["original_dim"] / prob.shape[-1]) ** 2 if is_scar else 1.0
                seg = nata_utils.postprocess_multiclass_volume(
                    seg, min_size=round(200 * area), hole_area=round(100 * area)
                )
                if is_scar:
                    # before the scar clean-up: scar labelled on other organs
                    # (e.g. the kidney) must not count towards the scar ratio
                    seg = nata_utils.keep_heart_components(seg)
                    seg = nata_utils.remove_rv_junction_scar(seg)
                    seg = nata_utils.postprocess_scar_3d(
                        seg,
                        min_ratio=0.03,
                        min_scar_voxels=round(50 * area),
                        min_component_voxels=round(5 * area),
                    )
            seg = seg.astype(np.uint8)
            if self.myo_only and myo_labels:
                seg[np.isin(seg, myo_labels)] = myo_labels[0]
                seg[~np.isin(seg, myo_labels[:1])] = 0
            results.append(seg)
        return results
