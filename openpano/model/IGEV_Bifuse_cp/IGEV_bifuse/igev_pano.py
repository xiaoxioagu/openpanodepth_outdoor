import torch
import torch.nn as nn
import torch.nn.functional as F
from .Hohonet_base.hohonet import HoHoNet as Hohonet
from .Bifuse_base.BiFuse import SupervisedCombinedModel as Bifuse
from .utils import *


class IGEVPano(nn.Module):
	def __init__(self, model_cfg):
		super().__init__()
		self.hohonet = Hohonet(model_cfg["hohonet_config"])
		self.bifuse = Bifuse(model_cfg["bifuse_config"])
		self.hidden_dims = model_cfg["hidden_dims"]
		self.iters = model_cfg["iters"]

		context_dims_list = [self.hidden_dims//8, self.hidden_dims//4, self.hidden_dims//2, self.hidden_dims]
		hidden_dims_list = [self.hidden_dims//8, self.hidden_dims//4, self.hidden_dims//2, self.hidden_dims]

		self.cnet = MultiBasicEncoder(input_dim=self.hidden_dims, norm_fn="batch") #512
		self.update_block = BasicMultiUpdateBlock(hidden_dims=self.hidden_dims) #512
		self.context_zqr_convs = nn.ModuleList([nn.Conv2d(in_channels=context_dims_list[i], out_channels=hidden_dims_list[i]*3, kernel_size=3, padding=1) for i in range(4)])

	def forward(self, image):
		low_depth = self.hohonet(image)
		fusion = self.bifuse(image)
		fusion_feat = self.cnet(fusion)
		fusion_feat = [list(conv(i).split(split_size=conv.out_channels//3,dim=1)) for i,conv in zip(fusion,self.context_zqr_convs)]

		# net_list = [torch.tanh(x) for x in fusion]

		disp = low_depth
		output = []
		disp_preds = []
		output.append(low_depth)

		# GRUs iterations to update disparity
		for itr in range(self.iters):
			fusion, delta_disp = self.update_block(fusion, fusion_feat, disp)
			disp = disp + delta_disp
			disp_preds.append(disp)
		output.append(disp_preds)
		output.append(disp)

		return output