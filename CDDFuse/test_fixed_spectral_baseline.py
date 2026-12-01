# -*- coding: utf-8 -*-
"""Training-free fixed band-split spectral baseline on the official CDDFuse host.

Both bands use fixed 0.5/0.5 amplitude and phase averaging. The baseline has no
learned plug-in parameters and is not optimized on the training set.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'FourierFuse'))
from fourier_plugin import BandSplitFuse, count_params
from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction
from utils.Evaluator import Evaluator
from utils.img_read_save import img_save, image_read_cv2
import warnings
import logging
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.CRITICAL)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
CUTOFF = float(os.environ.get("FIXED_CUTOFF", "0.125"))

for dataset_name in (sys.argv[1].split(',') if len(sys.argv) > 1 else ["MSRS", "TNO", "RoadScene"]):
    print("\n" * 2 + "=" * 80)
    print("The test result of " + dataset_name + ' (CDDFuse + fixed-mean spectral baseline):')
    test_folder = os.path.join('test_img', dataset_name)
    test_out_folder = os.path.join('test_result_fixed_mean_c' + str(CUTOFF), dataset_name)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Encoder = nn.DataParallel(Restormer_Encoder()).to(device)
    Decoder = nn.DataParallel(Restormer_Decoder()).to(device)
    BaseFuseLayer = nn.DataParallel(BaseFeatureExtraction(dim=64, num_heads=8)).to(device)
    DetailFuseLayer = nn.DataParallel(DetailFeatureExtraction(num_layers=1)).to(device)
    Plugin = nn.DataParallel(BandSplitFuse(dim=64, cutoff=CUTOFF, mode='fixed_mean')).to(device)
    Plugin_D = nn.DataParallel(BandSplitFuse(dim=64, cutoff=CUTOFF, mode='fixed_mean')).to(device)

    checkpoint = torch.load(r'models/CDDFuse_IVF.pth', map_location=device)
    key_enc = 'CDDF_Encoder' if 'CDDF_Encoder' in checkpoint else 'DIDF_Encoder'
    key_dec = 'CDDF_Decoder' if 'CDDF_Decoder' in checkpoint else 'DIDF_Decoder'
    Encoder.load_state_dict(checkpoint[key_enc])
    Decoder.load_state_dict(checkpoint[key_dec])
    BaseFuseLayer.load_state_dict(checkpoint['BaseFuseLayer'])
    DetailFuseLayer.load_state_dict(checkpoint['DetailFuseLayer'])
    for m in [Encoder, Decoder, BaseFuseLayer, DetailFuseLayer, Plugin, Plugin_D]:
        m.eval()

    image_names = sorted(os.listdir(os.path.join(test_folder, "ir")))
    with torch.no_grad():
        for img_name in image_names:
            data_IR = image_read_cv2(os.path.join(test_folder, "ir", img_name), mode='GRAY')[np.newaxis, np.newaxis, ...] / 255.0
            data_VIS = image_read_cv2(os.path.join(test_folder, "vi", img_name), mode='GRAY')[np.newaxis, np.newaxis, ...] / 255.0
            data_VIS = torch.FloatTensor(data_VIS).to(device)
            data_IR = torch.FloatTensor(data_IR).to(device)
            feature_V_B, feature_V_D, _ = Encoder(data_VIS)
            feature_I_B, feature_I_D, _ = Encoder(data_IR)
            feature_F_B = BaseFuseLayer(Plugin(feature_I_B, feature_V_B))
            feature_F_D = DetailFuseLayer(Plugin_D(feature_I_D, feature_V_D))
            data_Fuse, _ = Decoder(data_VIS, feature_F_B, feature_F_D)
            data_min, data_max = torch.min(data_Fuse), torch.max(data_Fuse)
            data_Fuse = (data_Fuse - data_min) / (data_max - data_min).clamp_min(1e-8)
            fi = np.squeeze((data_Fuse * 255).cpu().numpy())
            img_save(fi, img_name.split(sep='.')[0], test_out_folder)

    metric_result = np.zeros(8)
    for img_name in image_names:
        ir = image_read_cv2(os.path.join(test_folder, "ir", img_name), 'GRAY')
        vi = image_read_cv2(os.path.join(test_folder, "vi", img_name), 'GRAY')
        fi = image_read_cv2(os.path.join(test_out_folder, img_name.split('.')[0] + ".png"), 'GRAY')
        metric_result += np.array([Evaluator.EN(fi), Evaluator.SD(fi),
                                   Evaluator.SF(fi), Evaluator.MI(fi, ir, vi),
                                   Evaluator.SCD(fi, ir, vi), Evaluator.VIFF(fi, ir, vi),
                                   Evaluator.Qabf(fi, ir, vi), Evaluator.SSIM(fi, ir, vi)])
    metric_result /= len(image_names)
    print("\t\t EN\t SD\t SF\t MI\tSCD\tVIF\tQabf\tSSIM")
    print("FixedSpectral\t" + "\t".join(str(np.round(v, 2)) for v in metric_result))
    print("=" * 80)

print(f"\nlearned plug-in parameters per insertion: {count_params(Plugin)}")
