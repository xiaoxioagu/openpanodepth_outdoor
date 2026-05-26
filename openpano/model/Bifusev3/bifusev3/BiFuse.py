import torch
import torch.nn as nn
import torchvision.models as models
import math

from .BaseModule import BaseModule
from .utils import equi2pers
from .utils import pers2equi


def pair(t):
	return t if isinstance(t, tuple) else (t, t)

def weights_init(m):
    # Initialize filters with Gaussian random weights
    if isinstance(m, nn.Conv2d):
        n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
        m.weight.data.normal_(0, math.sqrt(2. / n))
        if m.bias is not None:
            m.bias.data.zero_()
    elif isinstance(m, nn.ConvTranspose2d):
        n = m.kernel_size[0] * m.kernel_size[1] * m.in_channels
        m.weight.data.normal_(0, math.sqrt(2. / n))
        if m.bias is not None:
            m.bias.data.zero_()
    elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1)
        m.bias.data.zero_()

class ResNet(nn.Module):
	def __init__(self, layers, in_channels=3, pretrained=True):
		assert layers in [18, 34, 50, 101, 152]
		super().__init__()
		pretrained_model = models.resnet34(pretrained = True)
		if in_channels == 3:
			self.conv1 = pretrained_model._modules['conv1']
			self.bn1 = pretrained_model._modules['bn1']
		else:
			self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
			self.bn1 = nn.BatchNorm2d(64)
			weights_init(self.conv1)
			weights_init(self.bn1)

		self.relu = pretrained_model._modules['relu']
		self.maxpool = pretrained_model._modules['maxpool']
		self.layer1 = pretrained_model._modules['layer1']
		self.layer2 = pretrained_model._modules['layer2']
		self.layer3 = pretrained_model._modules['layer3']
		self.layer4 = pretrained_model._modules['layer4']

		# clear memory
		del pretrained_model

	def forward(self, x):
		# resnet
		x = self.conv1(x)
		x = self.bn1(x)
		x0 = self.relu(x)
		x = self.maxpool(x0)
		x1 = self.layer1(x)
		x2 = self.layer2(x1)
		x3 = self.layer3(x2)
		x4 = self.layer4(x3)

		out = {
			'l0': x0,
			'l1': x1,
			'l2': x2,
			'l3': x3,
			'l4': x4
		}

		return out

	def preforward(self, x):
		x = self.conv1(x)
		x = self.bn1(x)
		x0 = self.relu(x)
		x = self.maxpool(x0)

		return x


class FusionModule(nn.Module):
	def __init__(self, num_channels, fov, nrows, name):
		self.fov = fov
		self.nrows = nrows
		self.name = name
		super().__init__()
		self.conv_equi_cat = nn.Sequential(
			nn.Conv2d(num_channels * 2, num_channels, kernel_size=1),
			nn.BatchNorm2d(num_channels),
			nn.ReLU(),
		)
		self.conv_patch_cat = nn.Sequential(
			nn.Conv2d(num_channels * 2, num_channels, kernel_size=1),
			nn.BatchNorm2d(num_channels),
			nn.ReLU(),
		)
		self.conv_cat = nn.Sequential(
			nn.Conv2d(num_channels * 2, num_channels, kernel_size=1),
			nn.BatchNorm2d(num_channels),
			nn.ReLU(),
		)

	def forward(self, equi, patch):
		f_equi = equi
		bs, channels, erp_h, erp_w= f_equi.shape
		patch = patch.reshape(bs, patch.shape[0]//bs, channels, patch.shape[2], patch.shape[3])
		patch = patch.permute(0 ,2, 3, 4, 1)
		f_patch = pers2equi(patch, self.fov, self.nrows, erp_h//2, erp_h, erp_w, self.name)
		f_cat = torch.cat([f_equi, f_patch], dim=1)
		f_equi = f_equi + self.conv_equi_cat(f_cat)
		f_patch = f_patch + self.conv_patch_cat(f_cat)
		f_fusion = self.conv_cat(f_cat)

		f_patch_new,_,_,_ = equi2pers(f_patch, self.fov, self.nrows, erp_h//2)

		return f_equi, f_patch_new, f_fusion

class ResUNet(nn.Module):
	def __init__(self, layers, nbins, min_val, max_val, nrows, npatches_dict, patch_size, fov):
		self.num_classes = nbins
		self.min_val = min_val
		self.max_val = max_val
		self.nrows = nrows
		self.npatches = npatches_dict[nrows]
		self.patch_size = patch_size
		self.fov = fov
		super().__init__()
		num_channels = 512 if layers <= 34 else 2048
		self.resnet_equi = ResNet(layers, in_channels=3, pretrained=True)
		self.resnet_patch = ResNet(layers, in_channels=3, pretrained=True)
		# self.ce = CETransform(CE_equi_h)

		self.f1 = FusionModule(num_channels // 8,self.fov, self.nrows, 'f1')
		self.f2 = FusionModule(num_channels // 4,self.fov, self.nrows, 'f2')
		self.f3 = FusionModule(num_channels // 2,self.fov, self.nrows, 'f3')
		self.f4 = FusionModule(num_channels // 1,self.fov, self.nrows, 'f4')

		planes = [num_channels, num_channels // 2, num_channels // 4, num_channels // 8]

		def create_conv(in_ch, out_ch, kernel_size):
			return nn.Sequential(
				nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=(kernel_size - 1) // 2),
				nn.BatchNorm2d(out_ch),
				nn.ReLU()
			)

		self.deconv4 = nn.Sequential(
			create_conv(planes[0], planes[1] * 4, kernel_size=3),
			nn.PixelShuffle(2)
		)
		self.deconv3 = nn.Sequential(
			create_conv(planes[0], planes[2] * 4, kernel_size=3),
			nn.PixelShuffle(2)
		)
		self.deconv2 = nn.Sequential(
			create_conv(planes[1], planes[3] * 4, kernel_size=3),
			nn.PixelShuffle(2)
		)
		self.deconv1 = nn.Sequential(
			create_conv(planes[2], planes[3] // 2 * 4, kernel_size=3),
			nn.PixelShuffle(2),
			nn.Conv2d(planes[3] // 2, 1, kernel_size=1),
			nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
		)

	def forward(self, x):
		bs, _, erp_h, erp_w = x.shape
		device = x.device
		patch_h, patch_w = pair(self.patch_size)

		patch, _, _, _= equi2pers(x, self.fov, self.nrows, patch_size=self.patch_size)

		f_equi = self.resnet_equi.preforward(x)
		f_patch = self.resnet_patch.preforward(patch)

		f_equi_l1 = self.resnet_equi.layer1(f_equi)
		f_patch_l1 = self.resnet_patch.layer1(f_patch)
		f_equi_l1, f_patch_l1, fusion_1 = self.f1(f_equi_l1, f_patch_l1)

		f_equi_l2 = self.resnet_equi.layer2(f_equi_l1)
		f_patch_l2 = self.resnet_patch.layer2(f_patch_l1)
		f_equi_l2, f_patch_l2, fusion_2 = self.f2(f_equi_l2, f_patch_l2)

		f_equi_l3 = self.resnet_equi.layer3(f_equi_l2)
		f_patch_l3 = self.resnet_patch.layer3(f_patch_l2)
		f_equi_l3, f_patch_l3, fusion_3 = self.f3(f_equi_l3, f_patch_l3)

		f_equi_l4 = self.resnet_equi.layer4(f_equi_l3)
		f_patch_l4 = self.resnet_patch.layer4(f_patch_l3)
		f_equi_l4, f_patch_l4, fusion_4 = self.f4(f_equi_l4, f_patch_l4)

		feat = self.deconv4(fusion_4)

		feat = torch.cat([feat, fusion_3], dim=1)
		feat = self.deconv3(feat)

		feat = torch.cat([feat, fusion_2], dim=1)
		feat = self.deconv2(feat)

		feat = torch.cat([feat, fusion_1], dim=1)
		depth = self.deconv1(feat)

		return [depth]

class ResUNet_equi(nn.Module):
	def __init__(self, layers, nbins, min_val, max_val, nrows, npatches_dict, patch_size, fov):
		self.num_classes = nbins
		self.min_val = min_val
		self.max_val = max_val
		self.nrows = nrows
		self.npatches = npatches_dict[nrows]
		self.patch_size = patch_size
		self.fov = fov
		super().__init__()
		num_channels = 512 if layers <= 34 else 2048
		self.resnet_equi = ResNet(layers, in_channels=3, pretrained=True)


		planes = [num_channels, num_channels // 2, num_channels // 4, num_channels // 8]

		def create_conv(in_ch, out_ch, kernel_size):
			return nn.Sequential(
				nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=(kernel_size - 1) // 2),
				nn.BatchNorm2d(out_ch),
				nn.ReLU()
			)

		self.deconv4 = nn.Sequential(
			create_conv(planes[0], planes[1] * 4, kernel_size=3),
			nn.PixelShuffle(2)
		)
		self.deconv3 = nn.Sequential(
			create_conv(planes[1], planes[2] * 4, kernel_size=3),
			nn.PixelShuffle(2)
		)
		self.deconv2 = nn.Sequential(
			create_conv(planes[2], planes[3] * 4, kernel_size=3),
			nn.PixelShuffle(2)
		)
		self.deconv1 = nn.Sequential(
			create_conv(planes[3], planes[3], kernel_size=3),
			nn.PixelShuffle(2),
			nn.Conv2d(planes[3] // 4, 1, kernel_size=1),
			nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
		)

	def forward(self, x):
		bs, _, erp_h, erp_w = x.shape
		device = x.device
		f_equi = self.resnet_equi.preforward(x)
		f_equi_l1 = self.resnet_equi.layer1(f_equi)
		f_equi_l2 = self.resnet_equi.layer2(f_equi_l1)
		f_equi_l3 = self.resnet_equi.layer3(f_equi_l2)
		f_equi_l4 = self.resnet_equi.layer4(f_equi_l3)

		feat = self.deconv4(f_equi_l4)
		feat = self.deconv3(feat)
		feat = self.deconv2(feat)
		depth = self.deconv1(feat)
		return [depth]

class ResUNet_tp(nn.Module):
	def __init__(self, layers, nbins, min_val, max_val, nrows, npatches_dict, patch_size, fov):
		self.num_classes = nbins
		self.min_val = min_val
		self.max_val = max_val
		self.nrows = nrows
		self.npatches = npatches_dict[nrows]
		self.patch_size = patch_size
		self.fov = fov
		super().__init__()
		num_channels = 512 if layers <= 34 else 2048
		self.resnet_patch = ResNet(layers, in_channels=3, pretrained=True)
		# self.ce = CETransform(CE_equi_h)
		planes = [num_channels, num_channels // 2, num_channels // 4, num_channels // 8]

		def create_conv(in_ch, out_ch, kernel_size):
			return nn.Sequential(
				nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=(kernel_size - 1) // 2),
				nn.BatchNorm2d(out_ch),
				nn.ReLU()
			)

		self.deconv4 = nn.Sequential(
			create_conv(planes[0], planes[1] * 4, kernel_size=3),
			nn.PixelShuffle(2)
		)
		self.deconv3 = nn.Sequential(
			create_conv(planes[1], planes[2] * 4, kernel_size=3),
			nn.PixelShuffle(2)
		)
		self.deconv2 = nn.Sequential(
			create_conv(planes[2], planes[3] * 4, kernel_size=3),
			nn.PixelShuffle(2)
		)
		self.deconv1 = nn.Sequential(
			create_conv(planes[3], planes[3], kernel_size=3),
			nn.PixelShuffle(2),
			nn.Conv2d(planes[3] // 4, 1, kernel_size=1),
			nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
		)

	def forward(self, x):
		bs, channels, erp_h, erp_w = x.shape
		device = x.device
		patch_h, patch_w = pair(self.patch_size)

		patch, _, _, _= equi2pers(x, self.fov, self.nrows, patch_size=self.patch_size)

		f_patch = self.resnet_patch.preforward(patch)
		f_patch_l1 = self.resnet_patch.layer1(f_patch)
		f_patch_l2 = self.resnet_patch.layer2(f_patch_l1)
		f_patch_l3 = self.resnet_patch.layer3(f_patch_l2)
		f_patch_l4 = self.resnet_patch.layer4(f_patch_l3)

		feat = self.deconv4(f_patch_l4)
		feat = self.deconv3(feat)
		feat = self.deconv2(feat)
		depth = self.deconv1(feat)

		depth = depth.reshape(bs, depth.shape[0] // bs, 1, depth.shape[2], depth.shape[3])
		depth = depth.permute(0, 2, 3, 4, 1)

		depth = pers2equi(depth, self.fov, self.nrows, erp_h//2, erp_h, erp_w, "tp")

		return [depth]

class SupervisedCombinedModel(BaseModule):
	MEAN = [0.485, 0.456, 0.406]
	STD = [0.229, 0.224, 0.225]

	def __init__(self, model_cfg):
		save_path = model_cfg["save_path"]
		dnet_args = model_cfg["dnet_args"]
		super().__init__(save_path)
		self.dnet = ResUNet(**dnet_args)

	def _normalize(self, img):
		tmp = img.clone()
		tmp[:, 0, ...] -= self.MEAN[0]
		tmp[:, 1, ...] -= self.MEAN[1]
		tmp[:, 2, ...] -= self.MEAN[2]
		tmp[:, 0, ...] /= self.STD[0]
		tmp[:, 1, ...] /= self.STD[1]
		tmp[:, 2, ...] /= self.STD[2]

		return tmp

	def preprocess(self, img):
		img = self._normalize(img)

		return img

	def forward(self, batch):
		batch = self.preprocess(batch)
		depth = self.dnet(batch)

		return depth[0]

class SupervisedCombinedModel_equi(BaseModule):
	MEAN = [0.485, 0.456, 0.406]
	STD = [0.229, 0.224, 0.225]

	def __init__(self, model_cfg):
		save_path = model_cfg["save_path"]
		dnet_args = model_cfg["dnet_args"]
		super().__init__(save_path)
		self.dnet_equi = ResUNet_equi(**dnet_args)

	def _normalize(self, img):
		tmp = img.clone()
		tmp[:, 0, ...] -= self.MEAN[0]
		tmp[:, 1, ...] -= self.MEAN[1]
		tmp[:, 2, ...] -= self.MEAN[2]
		tmp[:, 0, ...] /= self.STD[0]
		tmp[:, 1, ...] /= self.STD[1]
		tmp[:, 2, ...] /= self.STD[2]

		return tmp

	def preprocess(self, img):
		img = self._normalize(img)

		return img

	def forward(self, batch):
		batch = self.preprocess(batch)
		depth = self.dnet_equi(batch)

		return depth[0]

class SupervisedCombinedModel_tp(BaseModule):
	MEAN = [0.485, 0.456, 0.406]
	STD = [0.229, 0.224, 0.225]

	def __init__(self, model_cfg):
		save_path = model_cfg["save_path"]
		dnet_args = model_cfg["dnet_args"]
		super().__init__(save_path)
		self.dnet_tp = ResUNet_tp(**dnet_args)

	def _normalize(self, img):
		tmp = img.clone()
		tmp[:, 0, ...] -= self.MEAN[0]
		tmp[:, 1, ...] -= self.MEAN[1]
		tmp[:, 2, ...] -= self.MEAN[2]
		tmp[:, 0, ...] /= self.STD[0]
		tmp[:, 1, ...] /= self.STD[1]
		tmp[:, 2, ...] /= self.STD[2]

		return tmp

	def preprocess(self, img):
		img = self._normalize(img)

		return img

	def forward(self, batch):
		batch = self.preprocess(batch)
		depth = self.dnet_tp(batch)

		return depth[0]