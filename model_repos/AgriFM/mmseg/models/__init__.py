# Copyright (c) OpenMMLab. All rights reserved.
#
# The upstream package imports the full MMSeg model zoo here, which pulls in
# optional ops from ``mmcv._ext``. For this project we only need the builder
# registry and the segmentation data preprocessor to run AgriFM inference.
from .builder import (BACKBONES, HEADS, LOSSES, SEGMENTORS, build_backbone,
                      build_head, build_loss, build_segmentor)
from .data_preprocessor import SegDataPreProcessor

__all__ = [
    'BACKBONES', 'HEADS', 'LOSSES', 'SEGMENTORS', 'build_backbone',
    'build_head', 'build_loss', 'build_segmentor', 'SegDataPreProcessor'
]
