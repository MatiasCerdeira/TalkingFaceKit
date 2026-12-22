# Third-party notices

## SMIRK preparation and encoder

`src/talkingfacekit/integrations/smirk.py` adapts the MediaPipe configuration and face crop from
`utils/mediapipe_utils.py` and `demo_video.py`; `_smirk_model.py` adapts the network architecture in
`src/smirk_encoder.py`, all from
https://github.com/georgeretsi/smirk/tree/c7de404c4389f073906a6db1adabf62efcea3f35.
The MIT license is included in `src/talkingfacekit/integrations/SMIRK_LICENSE.txt`.
Backbone initialization disables pretrained ImageNet acquisition and requires a complete SMIRK
state dictionary. The SMIRK checkpoint is obtained separately.

## FLAME2020 geometry and model assets

The NumPy decoder in `integrations/flame.py`, `_flame_model.py` and `_flame_assets.py` implements
the FLAME blend-shape and articulated linear blend skinning model. FLAME reference:
Li et al., "Learning a model of facial shape and expression from 4D scans", SIGGRAPH Asia 2017,
https://doi.org/10.1145/3130800.3130813.

Geometry is numerically compared with the external SMIRK FLAME decoder at the revision above;
the Max Planck FLAME/LBS source files are not included in this package. The internal university
distribution includes the official FLAME2020 generic model under
`src/talkingfacekit/integrations/flame_assets/`. SMIRK eyelid deformation files and the
FLAME landmark embedding are supplied separately. The model terms are available at
https://flame.is.tue.mpg.de/modellicense.html.

## GNM Head v3.0 geometry

`src/talkingfacekit/integrations/gnm.py` reimplements in NumPy the GNM Head blend-shape, pose
corrective and linear blend skinning equations of Google's GNM reference implementation,
https://github.com/google/GNM/tree/981a191ac4ecfca5ccf18fb9ce2dc90671af4c98, licensed under the
Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). No GNM source file is
copied or imported. The model weights (`gnm_head.npz`, Hugging Face `google/gnm-v3`) and the
`head_sparse_68.txt` landmark definition are bundled unchanged under Apache-2.0 in
`src/talkingfacekit/integrations/gnm_assets/`, alongside the license and source attribution. GNM
reference: Ploumpis et al., "GNM Head: A Generative aNthropometric Model of the human head",
2026, https://arxiv.org/abs/2607.23687.

## SyncNet-v2

`src/talkingfacekit/integrations/_syncnet_model.py` adapts the network architecture in
https://github.com/joonson/syncnet_python/blob/master/SyncNetModel.py.
Face cropping and feature-distance scoring in the SyncNet adapter follow the same repository.
Model weights are not distributed with TalkingFaceKit. Official checkpoint:
https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model.

Copyright (c) 2016-present Joon Son Chung.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
