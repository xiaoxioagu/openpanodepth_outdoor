import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import math


class ResidualBlock(nn.Module):
	def __init__(self, planes, norm_fn='batch'):
		super(ResidualBlock, self).__init__()

		self.conv1 = nn.Conv2d(planes, planes, kernel_size=3, padding=1)
		self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1)
		self.relu = nn.ReLU(inplace=True)

		num_groups = planes // 8

		if norm_fn == 'group':
			self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)
			self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)

		elif norm_fn == 'batch':
			self.norm1 = nn.BatchNorm2d(planes)
			self.norm2 = nn.BatchNorm2d(planes)

		elif norm_fn == 'instance':
			self.norm1 = nn.InstanceNorm2d(planes)
			self.norm2 = nn.InstanceNorm2d(planes)

		elif norm_fn == 'none':
			self.norm1 = nn.Sequential()
			self.norm2 = nn.Sequential()

	def forward(self, x):
		y = x
		y = self.conv1(y)
		y = self.norm1(y)
		y = self.relu(y)
		y = self.conv2(y)
		y = self.norm2(y)
		y = self.relu(y)

		return self.relu(x + y)

class MultiBasicEncoder(nn.Module):
	def __init__(self, input_dim=128, norm_fn="batch"):
		super(MultiBasicEncoder, self).__init__()

		self.layer1 = self._make_layer(input_dim//8)
		self.layer2 = self._make_layer(input_dim//4)
		self.layer3 = self._make_layer(input_dim//2)
		self.layer4 = self._make_layer(input_dim)

	def _make_layer(self, dim):
		layer1 = ResidualBlock(dim)
		layer2 = ResidualBlock(dim)
		layers = (layer1, layer2)

		return nn.Sequential(*layers)

	def forward(self, x):

		x1 = self.layer1(x[0])
		x2 = self.layer2(x[1])
		x3 = self.layer3(x[2])
		x4 = self.layer4(x[3])

		return (x1, x2, x3, x4)

class BasicMultiUpdateBlock(nn.Module):
	def __init__(self, hidden_dims= 128):
		super().__init__()
		self.encoder = BasicMotionEncoder()
		self.gru04 = ConvGRU(hidden_dims//8, hidden_dims//4)
		self.gru08 = ConvGRU(hidden_dims//4, hidden_dims//2)
		self.gru16 = ConvGRU(hidden_dims//2, hidden_dims)
		self.gru32 = ConvGRU(hidden_dims, hidden_dims)
		self.disp_head = DispHead(hidden_dims//8, hidden_dim=128, output_dim=1)

	def forward(self, net, inp, disp=None):
		net[3] = self.gru32(net[3], *(inp[3]), pool2x(net[2]))
		net[2] = self.gru16(net[2], *(inp[2]), pool2x(net[1]), interp(net[3], net[2]))
		net[1] = self.gru08(net[1], *(inp[1]), pool2x(net[0]), interp(net[2], net[1]))
		motion_features = self.encoder(disp)
		net[0] = self.gru04(net[0], *(inp[0]), motion_features, interp(net[1], net[0]))
		delta_disp = self.disp_head(net[0])

		return net, delta_disp

class BasicMotionEncoder(nn.Module):
	def __init__(self):
		super(BasicMotionEncoder, self).__init__()
		self.convd1 = nn.Conv2d(1, 32, 7, padding=3, stride=2)
		self.convd2 = nn.Conv2d(32, 64, 3, padding=1, stride=2)

	def forward(self, disp):
		disp = F.relu(self.convd1(disp))
		disp = F.relu(self.convd2(disp))

		return disp

class ConvGRU(nn.Module):
	def __init__(self, hidden_dim, input_dim, kernel_size=3):
		super(ConvGRU, self).__init__()
		self.convz = nn.Conv2d(hidden_dim+input_dim, hidden_dim, kernel_size, padding=kernel_size//2)
		self.convr = nn.Conv2d(hidden_dim+input_dim, hidden_dim, kernel_size, padding=kernel_size//2)
		self.convq = nn.Conv2d(hidden_dim+input_dim, hidden_dim, kernel_size, padding=kernel_size//2)

	def forward(self, h, cz, cr, cq, *x_list):
		x = torch.cat(x_list, dim=1)
		hx = torch.cat([h, x], dim=1)
		z = torch.sigmoid(self.convz(hx) + cz)
		r = torch.sigmoid(self.convr(hx) + cr)
		q = torch.tanh(self.convq(torch.cat([r*h, x], dim=1)) + cq)
		h = (1-z) * h + z * q
		return h

class DispHead(nn.Module):
	def __init__(self, input_dim=128, hidden_dim=64, output_dim=1):
		super(DispHead, self).__init__()
		self.conv1 = nn.ConvTranspose2d(input_dim, hidden_dim, 1, padding=0)
		self.conv2 = nn.ConvTranspose2d(hidden_dim, output_dim, 1, padding=0)
		self.relu = nn.ReLU(inplace=True)

	def forward(self, x):
		x = self.conv1(x)
		x = self.relu(x)
		x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
		x = self.conv2(x)
		x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
		return x



def pool2x(x):
	conv = nn.Conv2d(x.shape[1], x.shape[1]*2, 3, padding=1).cuda()
	x = F.relu(conv(x))
	return F.avg_pool2d(x, 3, stride=2, padding=1)

def interp(x, dest):
	unconv = nn.ConvTranspose2d(x.shape[1], dest.shape[1], 3, padding=1).cuda()
	interp_args = {'mode': 'bilinear', 'align_corners': True}
	x = F.interpolate(unconv(x), dest.shape[2:], **interp_args)
	return x